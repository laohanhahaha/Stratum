"""Tests for append-only tree session store, branching, compaction, and epoch collapses."""

from __future__ import annotations

from pathlib import Path

from stratum.ai.types import (
    AssistantMessage,
    ContentBlock,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.session import CollapsedRef, SessionManager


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
    assert isinstance(active_after_compaction[1], UserMessage)
    assert active_after_compaction[1].text == "turn 2"
    assert isinstance(active_after_compaction[-1], UserMessage)
    assert active_after_compaction[-1].text == "turn 3"
