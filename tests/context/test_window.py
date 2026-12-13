from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import AgentSession, AgentToolResult, TraceRecorder
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from stratum.context import (
    CompactionSettings,
    compute_compaction_threshold,
    estimate_branch_context_tokens,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_text_tokens,
    resolve_effective_context_window,
)
from stratum.context.compaction import (
    ContextWindowError,
    input_safety_limit,
    prefetch_threshold,
    recent_budget,
)
from stratum.context.window import ToolOutputBudget, guard_request
from stratum.session import MessageEntry, SessionManager
from stratum.tools.session_recall import SessionRecallTool

MODEL = ModelSpec("faux", "main", "faux", context_window=131_072, max_output_tokens=4096)
SETTINGS = CompactionSettings(guard_window=True, target_ratio=0.35)
LARGE_OUTPUT = "BEGIN\n" + "操作完成\n" * 6000 + "MIDDLE_ONLY\n" + "log\n" * 12000 + "END"


class LargeOutputTool:
    name = "logs"
    description = "Fetch logs"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        return AgentToolResult.text(LARGE_OUTPUT)


def registry_for(provider: FauxProvider) -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return registry


@pytest.mark.parametrize("count", [1, 4])
async def test_tool_limits_keep_paired_previews_and_recallable_originals(tmp_path: Path, count: int) -> None:
    path = tmp_path / "preview.jsonl"
    session = SessionManager.create(str(tmp_path), path)
    calls = tuple(ToolCallContent(str(index), "logs", {}) for index in range(count))
    provider = FauxProvider([
        AssistantMessage(calls, "faux", "main", "faux", stop_reason="tool_use"),
        AssistantMessage((TextContent("done"),), "faux", "main", "faux"),
    ])
    trace = TraceRecorder()
    agent = AgentSession(
        session=session, registry=registry_for(provider), model=MODEL, compaction_settings=SETTINGS,
        tools=[LargeOutputTool(), SessionRecallTool(session)], tool_execution_mode="parallel", trace=trace,
    )
    await agent.prompt("Review the logs").result()
    messages = provider.requests[-1].messages
    previews = [message for message in messages if isinstance(message, ToolResultMessage)]
    assert [message.tool_call_id for message in previews] == [call.id for call in calls]
    assert sum(estimate_message_tokens(message) for message in previews) <= 16_384
    for message in previews:
        assert estimate_text_tokens(message.text) <= 8192
        assert message.text.startswith("BEGIN") and message.text.endswith("END")
        assert "truncated" in message.text and "MIDDLE_ONLY" not in message.text
    assert len([span for span in trace.spans if span.kind == "tool_output_guard"]) == count
    await agent.aclose()
    reopened = SessionManager.open(path)
    plain = AgentSession(model=MODEL, session=reopened, tools=[])
    replayed = [message for message in plain.active_messages if isinstance(message, ToolResultMessage)]
    assert [message.text for message in replayed] == [message.text for message in previews]
    assert all("session_recall" not in message.text for message in replayed)
    entries = [entry for entry in reopened.entries if isinstance(entry, MessageEntry) and entry.tool_preview]
    assert len(entries) == count and all(entry.message.text == LARGE_OUTPUT for entry in entries)
    recalled = await SessionRecallTool(reopened).execute({"entry_id": entries[0].id, "offset": 6002, "limit": 1})
    assert "MIDDLE_ONLY" in recalled.content[0].text
    await plain.aclose()


def test_exhausted_headroom_preserves_a_nonempty_truncation_notice() -> None:
    budget = ToolOutputBudget.for_turn(131_072, 5, 2)
    for call_id in ("first", "second"):
        result = ToolResultMessage(call_id, "logs", (TextContent(LARGE_OUTPUT),))
        assert budget.preview(result) == "[truncated]"
    assert budget.remaining == 0


@pytest.mark.parametrize("window", [32_768, 65_536, 131_072, 200_000, 272_000])
def test_recent_budget_accounts_for_snapshot_growth_and_fixed_context(window: int) -> None:
    settings = replace(SETTINGS, reserve_tokens=window // 8, keep_recent_tokens=window // 4, summary_max_tokens=768)
    soft = prefetch_threshold(window, settings)
    hard = compute_compaction_threshold(window, settings)
    limit = input_safety_limit(window, settings)
    assert 0 < soft < hard < limit < window
    keep = recent_budget(window, settings, fixed_tokens=1200, repo_map_tokens=1000)
    assert 0 < keep < window // 4
    assert keep + 2200 + 1152 + (limit - soft) <= int(window * 0.35)
    assert recent_budget(window, settings, fixed_tokens=window, repo_map_tokens=0) == 0


def test_guard_uses_the_larger_estimate_and_caps_model_output() -> None:
    settings = replace(SETTINGS, max_context_tokens=272_000)
    assert resolve_effective_context_window(MODEL.context_window, settings) == MODEL.context_window
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content="history" * 5000))
    session.append_message(AssistantMessage((TextContent("ok"),), "faux", "main", "faux", usage=Usage(input_tokens=7)))
    assert estimate_branch_context_tokens(session.get_branch()) == 7
    assert estimate_branch_context_tokens(session.get_branch(), guard=True) == estimate_context_tokens(session.build_active_messages())
    limit = input_safety_limit(MODEL.context_window, settings)
    session.append_message(AssistantMessage((), "faux", "main", "faux", usage=Usage(input_tokens=limit)))
    follow_up = UserMessage(content="more")
    session.append_message(follow_up)
    measured = estimate_branch_context_tokens(session.get_branch(), guard=True)
    assert measured == limit + estimate_message_tokens(follow_up)
    request = LLMRequest(model=MODEL, messages=session.build_active_messages(), max_output_tokens=60_000)
    with pytest.raises(ValueError, match="safe limit"):
        guard_request(request, settings, measured=measured)
    guard_request(request, settings, measured=limit)
    assert request.max_output_tokens == MODEL.max_output_tokens


async def test_oversize_user_input_does_not_poison_session() -> None:
    provider = FauxProvider([AssistantMessage((TextContent("ok"),), "faux", "main", "faux")])
    agent = AgentSession(model=MODEL, registry=registry_for(provider), compaction_settings=SETTINGS)
    with pytest.raises(ValueError, match="safe limit"):
        await agent.prompt("x" * (4 * MODEL.context_window)).result()
    assert not provider.requests and not agent.session.entries
    await agent.prompt("continue").result()
    assert len(provider.requests) == 1 and [msg.text for msg in agent.active_messages] == ["continue", "ok"]
    await agent.aclose()


@pytest.mark.parametrize("cause", ["disabled", "summary_overflow", "after_summary"])
async def test_rejected_followup_restores_history_and_summary_spend(tmp_path: Path, cause: str) -> None:
    path = tmp_path / "resident.jsonl"
    session = SessionManager.create(str(tmp_path), path)
    history = session.append_message(UserMessage("a" * 380_000))
    summary_model = replace(MODEL, context_window=32_768) if cause == "summary_overflow" else MODEL
    summary_spend = Usage(input_tokens=95_000, output_tokens=200)
    expected = [summary_spend] if cause == "after_summary" else []
    provider = FauxProvider([
        *(AssistantMessage((TextContent("summary " * 100),), "faux", "main", "faux", usage=usage) for usage in expected),
        AssistantMessage((TextContent("ok"),), "faux", "main", "faux"),
    ])
    agent = AgentSession(
        session=session, system_prompt="test", model=MODEL, summary_model=summary_model,
        registry=registry_for(provider), compaction_settings=replace(SETTINGS, enabled=cause != "disabled"),
    )
    size = 111_960 if cause == "after_summary" else 20_000
    with pytest.raises(ContextWindowError, match=r"window|safe limit"):
        await agent.prompt("DISCARDED_INPUT" + "b" * (4 * size)).result()
    assert len(provider.requests) == len(expected)
    assert "DISCARDED_INPUT" not in path.read_text(encoding="utf-8")
    for store in (session, SessionManager.open(path)):
        assert store.entries == [history] and store.leaf_id == history.id
        assert store.detached_usage == expected
    assert agent.cumulative_usage() == Usage.combine(expected)
    await agent.prompt("continue").result()
    assert [message.text for message in provider.requests[-1].messages] == [history.message.text, "continue"]
    assert SessionManager.open(path).build_active_messages() == agent.active_messages
    await agent.aclose()


async def test_window_error_after_first_request_preserves_the_tool_turn(tmp_path: Path) -> None:
    session = SessionManager.create(str(tmp_path), tmp_path / "run.jsonl")
    provider = FauxProvider([AssistantMessage(
        (ToolCallContent("call-1", "logs", {}),), "faux", "main", "faux", stop_reason="tool_use",
        usage=Usage(input_tokens=input_safety_limit(MODEL.context_window, SETTINGS)),
    )])
    agent = AgentSession(
        model=MODEL, session=session, tools=[LargeOutputTool()], registry=registry_for(provider),
        compaction_settings=replace(SETTINGS, enabled=False),
    )
    with pytest.raises(ContextWindowError):
        await agent.prompt("run").result()
    assert len(provider.requests) == 1
    assert [message.role for message in agent.active_messages] == ["user", "assistant", "tool_result"]
    assert SessionManager.open(tmp_path / "run.jsonl").build_active_messages() == agent.active_messages
    await agent.aclose()


async def test_truncated_split_summary_is_visible_in_entry_and_trace_without_retries() -> None:
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content="Previous task"))
    session.append_message(UserMessage(content="Current task"))
    session.append_message(AssistantMessage((TextContent("In progress"),), "faux", "main", "faux"))
    trace = TraceRecorder()
    provider = FauxProvider([
        AssistantMessage((TextContent("Previous work"),), "faux", "main", "faux"),
        AssistantMessage((TextContent("Partial summary"),), "faux", "main", "faux", stop_reason="length"),
    ])
    agent = AgentSession(session=session, model=MODEL, registry=registry_for(provider), compaction_settings=SETTINGS, trace=trace)
    entry = await agent.compact()
    assert entry and "Partial summary" in entry.summary and len(provider.requests) == 2
    prefix = provider.requests[1]
    assert prefix.max_output_tokens == 2048
    assert "at most 1365 tokens" in prefix.messages[0].text
    span = next(span for span in trace.spans if span.kind == "context_compaction")
    for attributes in (entry.details, span.attributes):
        assert attributes["summary_stop_reasons"] == ["stop", "length"]
        assert attributes["summary_truncated"] is True
    await agent.aclose()
