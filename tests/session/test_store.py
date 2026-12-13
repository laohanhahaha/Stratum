"""Tests for append-only tree session store, branching, compaction, and epoch collapses."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.ai.types import (
    AssistantMessage,
    ContentBlock,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.session import CollapsedRef, SessionManager
from stratum.session.run import RunState


def test_restart_while_guard_is_preparing_first_request(tmp_path: Path) -> None:
    path = tmp_path / "first.jsonl"
    store = SessionManager.create(str(tmp_path), path)
    staged = store.stage_prompt(UserMessage("do work"), run=RunState("", "running", {}, 0), protect=True)
    restored = SessionManager.open(path)
    assert restored.run and restored.run.status == "interrupted" and restored.run.run_id == staged.id
    assert restored.leaf_id == staged.id and restored.build_active_messages()[0].text == "do work"
    restored.append_message(_assistant("done"))
    assert not path.with_suffix(".jsonl.pending").exists()
    assert [message.text for message in SessionManager.open(path).build_active_messages()] == ["do work", "done"]


@pytest.mark.parametrize("tail", [b'{"type":"mess', b'{"text":"\xe4\xb8', b""])
def test_navigation_and_incomplete_tail_recover_on_next_append(tmp_path: Path, tail: bytes) -> None:
    path = tmp_path / "saved.jsonl"
    store = SessionManager.create(str(tmp_path), path)
    anchor = store.append_message(UserMessage("question"))
    store.append_message(_assistant("old branch"))
    store.navigate(anchor.id)
    original = path.read_bytes()
    path.write_bytes(original + tail if tail else original.rstrip())
    before = path.read_bytes()
    reopened = SessionManager.open(path)
    assert path.read_bytes() == before and reopened.leaf_id == anchor.id
    reopened.append_message(_assistant("new branch"))
    latest = SessionManager.open(path)
    assert [message.text for message in latest.build_active_messages()] == ["question", "new branch"]
    latest.navigate(None)
    assert SessionManager.open(path).leaf_id is None


def test_corrupt_middle_and_stale_writer_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "saved.jsonl"
    store = SessionManager.create(str(tmp_path), path)
    stale = SessionManager.open(path)
    store.append_message(UserMessage("first"))
    with pytest.raises(ValueError, match="changed on disk"):
        stale.append_message(UserMessage("second"))
    with pytest.raises(FileExistsError):
        SessionManager.create(str(tmp_path), path)
    path.write_bytes(path.read_bytes() + b'{broken\n{"type":"message"}\n')
    with pytest.raises(ValueError, match="Corrupt session record"):
        SessionManager.open(path)


def test_unfinished_parallel_batch_preserves_later_result_and_order(tmp_path: Path) -> None:
    path = tmp_path / "parallel.jsonl"
    store = SessionManager.create(str(tmp_path), path)
    store.append_message(UserMessage("tool batch"))
    store.append_message(AssistantMessage(
        (ToolCallContent("one", "read", {}), ToolCallContent("two", "write", {})),
        "faux", "demo", "faux", stop_reason="tool_use",
    ))
    store.stage_tool_result(ToolResultMessage("two", "write", (TextContent("done"),)))
    restored = SessionManager.open(path)
    assert [call.name for call in restored.unresolved_tools()] == ["read"]
    restored.repair_tool_pairs()
    restored.repair_tool_pairs()
    results = [msg for msg in SessionManager.open(path).build_active_messages() if isinstance(msg, ToolResultMessage)]
    assert [result.tool_call_id for result in results] == ["one", "two"]
    assert results[0].details["outcome_unknown"] and results[1].text == "done"


def _assistant(text: str, *, tool_id: str | None = None) -> AssistantMessage:
    blocks: list[ContentBlock] = [TextContent(text=text)]
    if tool_id is not None:
        blocks.append(ToolCallContent(id=tool_id, name="read", arguments={"path": "a.py"}))
    return AssistantMessage(
        content=tuple(blocks),
        provider="faux",
        model="faux-1",
        api="faux",
        stop_reason="tool_use" if tool_id else "stop",
    )


def test_session_jsonl_roundtrip_and_tree_branching(tmp_path: Path) -> None:
    session_file = tmp_path / "session.jsonl"
    mgr = SessionManager.create(str(tmp_path), session_file)

    e1 = mgr.append_message(UserMessage(content="root question"))
    e2 = mgr.append_message(_assistant("answer A"))
    e3 = mgr.append_message(UserMessage(content="branch A follow-up"))

    # Branch off e1
    mgr.navigate(e1.id)
    e4 = mgr.append_message(_assistant("answer B"))
    e5 = mgr.append_branch_summary(from_id=e3.id, summary="Tried A and decided to switch.")

    assert mgr.find_common_ancestor(e3.id, e5.id) == e1.id
    branch_b = mgr.get_branch(e5.id)
    assert [e.id for e in branch_b] == [e1.id, e4.id, e5.id]

    # Reload from JSONL and verify identical tree
    reloaded = SessionManager.open(session_file)
    assert reloaded.leaf_id == e5.id
    assert len(reloaded.entries) == 5
    tree = reloaded.get_tree()
    assert len(tree) == 1
    assert len(tree[0].children) == 2
    assert {child.entry.id for child in tree[0].children} == {e2.id, e4.id}

    active = reloaded.build_active_messages()
    assert len(active) == 3
    assert isinstance(active[2], UserMessage)
    assert "<branch_summary" in active[2].text


def test_compaction_and_epoch_collapse_rebuild() -> None:
    mgr = SessionManager.in_memory()

    mgr.append_message(UserMessage(content="turn 1"))
    mgr.append_message(_assistant("reading", tool_id="tc_1"))
    tr1 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_1",
            tool_name="read",
            content=(TextContent(text="x = 1\n" * 100),),
        )
    )
    u2 = mgr.append_message(UserMessage(content="turn 2"))
    mgr.append_message(_assistant("reading again", tool_id="tc_2"))
    tr2 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_2",
            tool_name="read",
            content=(TextContent(text="x = 2\n" * 100),),
        )
    )

    # Collapse stale read tr1 without mutating raw entry
    mgr.append_epoch_collapse(
        epoch_id=1,
        boundary_entry_id=tr2.id,
        collapsed=[
            CollapsedRef(
                entry_id=tr1.id,
                tool_name="read",
                reason="stale_read",
                original_tokens=200,
                stub_text="[collapsed read a.py#v1]",
            )
        ],
        tokens_saved=185,
    )
    active_after_collapse = mgr.build_active_messages()
    assert isinstance(active_after_collapse[2], ToolResultMessage)
    assert active_after_collapse[2].text == "[collapsed read a.py#v1]"
    # Raw entry remains untouched for audit/replay
    raw_entry = mgr.get_entry(tr1.id)
    assert raw_entry is not None and raw_entry.type == "message"
    assert "x = 1" in raw_entry.message.text

    # Compact keeping from u2 onwards
    mgr.append_compaction(
        summary="## Goal\nUpdate x to 2.",
        first_kept_entry_id=u2.id,
        tokens_before=500,
    )
    mgr.append_message(UserMessage(content="turn 3"))

    active_after_compaction = mgr.build_active_messages()
    assert isinstance(active_after_compaction[0], UserMessage)
    assert "<compaction_summary>" in active_after_compaction[0].text
    assert "session_recall" not in active_after_compaction[0].text
    assert isinstance(active_after_compaction[1], UserMessage)
    assert active_after_compaction[1].text == "turn 2"
    assert isinstance(active_after_compaction[-1], UserMessage)
    assert active_after_compaction[-1].text == "turn 3"

    # Opt-in recall hint is only rendered when requested by capability-aware ContextEngine
    with_recall = mgr.build_active_messages(include_recall_hint=True)
    assert isinstance(with_recall[0], UserMessage)
    assert "session_recall" in with_recall[0].text
