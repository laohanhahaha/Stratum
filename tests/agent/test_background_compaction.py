from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentSession,
    AgentToolResult,
    BudgetConfig,
    ContextGovernanceHook,
    ContextTurn,
    TraceRecorder,
    async_compaction,
    session_async_compaction,
)
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    FauxProvider,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from stratum.context import CompactionSettings
from stratum.plugins import CapabilityDiscoveryPlugin
from stratum.profiles import AgentProfile, assemble_agent
from stratum.recovery.checkpoint import CheckpointManager
from stratum.session import CompactionEntry, SessionManager

MODEL = ModelSpec("faux", "main", "faux", context_window=1_000_000)
SUMMARY = ModelSpec("faux", "summary", "faux", context_window=1_000_000)
SETTINGS = CompactionSettings(max_context_tokens=272_000, keep_recent_tokens=1)


def reply(text: str, tokens: int = 0) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "faux", "main", "faux", usage=Usage(input_tokens=tokens))


class DelayedSummary(FauxProvider):
    def __init__(self, responses: list[AssistantMessage] | None = None) -> None:
        super().__init__(responses or [AssistantMessage(
            (ToolCallContent("fetch", "read", {"path": "contract.py"}),), "faux", "main", "faux",
            usage=Usage(input_tokens=217_598), stop_reason="tool_use",
        ), reply("done", 75)])
        self.summaries: list[AssistantEventStream] = []
        self.started = asyncio.Event()
        self.cancel: asyncio.Event | None = None

    def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
        if request.model == SUMMARY:
            self.cancel = kwargs.get("cancel_event")
            stream = AssistantEventStream()
            self.summaries.append(stream)
            self.started.set()
            return stream
        return super().stream(request, **kwargs)


class ReadContract:
    name = "read"
    description = "Read the current contract"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    def __init__(self, provider: DelayedSummary) -> None:
        self.provider = provider
        self.ran = asyncio.Event()

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        await self.provider.started.wait()
        self.ran.set()
        return AgentToolResult.text("preserve the v2 migration")


def make_agent(provider: FauxProvider, *, session: SessionManager | None = None, **kwargs: Any) -> AgentSession:
    session = session or SessionManager.in_memory()
    session.append_message(UserMessage(content="Keep v1 backwards compatible"))
    session.append_message(reply("Initial implementation", 204_000))
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return AgentSession(
        model=MODEL, session=session, registry=registry, summary_model=SUMMARY, context_policy=async_compaction,
        compaction_settings=SETTINGS, trace=TraceRecorder(), **kwargs,
    )


async def test_prefetch_overlaps_tool_and_reuses_one_snapshot_at_hard_boundary() -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    agent = make_agent(provider, tools=[tool])
    async with asyncio.timeout(3):
        run = agent.prompt("Implement v2")
        await tool.ran.wait()
        assert len(provider.requests) == 1
        assert provider.requests[0].messages[0].text == "Keep v1 backwards compatible"
        assert agent.session.active_view().compaction is None
        provider.summaries[0].finish(reply("Preserve v1", 321))
        await run.result()
    assert len(provider.summaries) == 1
    assert len(provider.requests) == 2
    messages = provider.requests[-1].messages
    assert "Preserve v1" in messages[0].text
    assert messages[-3].text == "Implement v2"
    assert isinstance(messages[-2], AssistantMessage) and messages[-2].tool_calls[0].id == "fetch"
    assert isinstance(messages[-1], ToolResultMessage) and messages[-1].tool_call_id == "fetch"
    assert "migration" in messages[-1].text
    assert agent.cumulative_usage().total_tokens == 204_000 + 217_598 + 321 + 75
    entry = agent.session.active_view().compaction
    assert isinstance(entry, CompactionEntry) and entry.tokens_before > 217_600
    assert entry.details["prefetch_tokens"] < entry.tokens_before
    assert entry.details["foreground_wait_ms"] >= 0


async def test_background_draft_survives_search_and_retains_newly_used_tool(tmp_path: Path) -> None:
    query = ToolCallContent("find", "search_capabilities", {"query": "read"})
    invoke = ToolCallContent("fetch", "invoke_capability", {"name": "read", "arguments": {}})
    provider = DelayedSummary([
        replace(reply(""), content=(query,), stop_reason="tool_use"), reply("ready"),
        replace(reply("", 217_601), content=(invoke,), stop_reason="tool_use"), reply("done"),
    ])
    tool = ReadContract(provider)
    registry = ProviderRegistry()
    registry.register("faux", provider)
    profile = AgentProfile("test", "test", (CapabilityDiscoveryPlugin([tool]),), context_policy=async_compaction,
                           compaction_settings=SETTINGS, summary_model=SUMMARY)
    agent = assemble_agent(profile, cwd=tmp_path, model=MODEL, registry=registry).session
    await agent.prompt("discover").result()
    agent.session.append_message(reply("work", 204_000))
    async with asyncio.timeout(3):
        run = agent.prompt("continue")
        await tool.ran.wait()
        provider.summaries[0].finish(reply("summary", 150))
        await run.result()
    assert len(provider.summaries) == 1
    assert agent.session.active_view().compaction is not None
    assert agent.context_snapshot().metrics["loaded_tools"] == ["read"]
    assert provider.requests[0].tools == provider.requests[-1].tools
    assert not agent.session.detached_usage


@pytest.mark.parametrize("budget", [BudgetConfig(max_total_tokens=300_000), BudgetConfig(max_cost_usd=1)])
async def test_strict_spend_budget_does_not_speculate(budget: BudgetConfig) -> None:
    provider = FauxProvider([reply("done")])
    agent = make_agent(provider, budget_config=budget)
    await agent.prompt("Finish").result()
    assert [request.model for request in provider.requests] == [MODEL]


async def test_cancel_during_hard_wait_does_not_send_another_request() -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    agent = make_agent(provider, tools=[tool])
    cancel = asyncio.Event()
    async with asyncio.timeout(3):
        run = agent.prompt("Continue", cancel_event=cancel)
        await tool.ran.wait()
        cancel.set()
        await run.result()
    assert provider.cancel is not None and provider.cancel.is_set()
    assert len(provider.requests) == 1
    assert agent.session.active_view().compaction is None


async def test_cancel_and_summary_finish_together_preserve_reported_usage_on_resume(tmp_path: Path) -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    path = tmp_path / "run.jsonl"
    agent = make_agent(provider, tools=[tool], session=SessionManager.create(str(tmp_path), path))
    cancel = asyncio.Event()
    async with asyncio.timeout(3):
        run = agent.prompt("Continue", cancel_event=cancel)
        await tool.ran.wait()
        cancel.set()
        provider.summaries[0].finish(reply("Not committed", 240))
        await run.result()
    assert agent.background_compaction.discarded_usage == [Usage(input_tokens=240)]
    assert agent.cumulative_usage().total_tokens == 204_000 + 217_598 + 240
    resumed = AgentSession(model=MODEL, session=SessionManager.open(path))
    assert resumed.session.leaf_id == agent.session.leaf_id
    assert resumed.active_messages == agent.active_messages
    assert resumed.session.active_view().compaction is None
    assert resumed.cumulative_usage() == agent.cumulative_usage()


@pytest.mark.parametrize("change", ["navigate", "model"])
async def test_stale_result_cannot_commit_during_a_branch_or_model_change(change: str) -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    agent = make_agent(provider, tools=[tool])
    async with asyncio.timeout(3):
        run = agent.prompt("Continue")
        await tool.ran.wait()
        if change == "navigate":
            agent.session.navigate(agent.session.entries[0].id)
        else:
            agent.set_model(ModelSpec("faux", "replacement", "faux"))
        provider.summaries[0].finish(reply("stale summary", 240))
        await run.result()
    assert not any(isinstance(entry, CompactionEntry) for entry in agent.session.entries)
    assert agent.background_compaction.discarded_usage == [Usage(input_tokens=240)]
    assert all("stale summary" not in message.text for message in provider.requests[-1].messages)
    if change == "navigate":
        assert len(provider.requests[-1].messages) == 1


async def test_unfinished_prefetch_is_cancelled_at_end_of_prompt() -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    agent = make_agent(provider, tools=[tool], max_turns=1)
    async with asyncio.timeout(3):
        await agent.prompt("Stop after the first call").result()
    assert provider.cancel is not None and provider.cancel.is_set()
    assert agent.session.active_view().compaction is None
    assert agent.trace is not None
    assert [span.name for span in agent.trace.spans if span.kind == "context_prefetch"] == ["started", "discarded"]


async def test_failed_prefetch_falls_back_once_and_bills_each_reported_call() -> None:
    provider = DelayedSummary()
    tool = ReadContract(provider)
    agent = make_agent(provider, tools=[tool])
    async with asyncio.timeout(3):
        run = agent.prompt("Continue")
        await tool.ran.wait()
        provider.started.clear()
        provider.summaries[0].finish(AssistantMessage(
            (), "faux", "summary", "faux", stop_reason="error", usage=Usage(input_tokens=52),
        ))
        await provider.started.wait()
        provider.started.clear()
        provider.summaries[1].finish(reply("Fresh summary", 333))
        await provider.started.wait()
        provider.summaries[2].finish(reply("Turn prefix", 21))
        await run.result()
    assert len(provider.summaries) == 3
    assert len(provider.requests) == 2
    assert "Fresh summary" in provider.requests[-1].messages[0].text
    assert agent.cumulative_usage().total_tokens == 204_000 + 217_598 + 52 + 333 + 21 + 75


def resident_agent(provider: DelayedSummary, **options: Any) -> AgentSession:
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return AgentSession(
        model=MODEL, registry=registry, summary_model=SUMMARY, trace=TraceRecorder(),
        compaction_settings=replace(SETTINGS, guard_window=True, target_ratio=0.35),
        context_policy=session_async_compaction, **options,
    )


async def wait_for_state(agent: AgentSession, state: str) -> None:
    async with asyncio.timeout(3):
        while agent.background_compaction.state != state:
            await asyncio.sleep(0.001)


async def test_idle_prefetch_survives_followup_and_commits_only_at_a_request_boundary() -> None:
    provider = DelayedSummary([reply("first", 220_000), reply("second", 225_000), reply("third", 100)])
    agent = resident_agent(provider)
    async with asyncio.timeout(3):
        await agent.prompt("Keep v1").result()
        await provider.started.wait()
        await agent.prompt("Add v2").result()
        assert not agent.waiting_for_compaction
        assert len(provider.summaries) == 1
        assert [msg.text for msg in provider.requests[1].messages] == ["Keep v1", "first", "Add v2"]
        provider.summaries[0].finish(reply("Preserve v1", 113))
        await wait_for_state(agent, "ready")
        assert agent.session.active_view().compaction is None
        assert agent.cumulative_usage().total_tokens == 445_113
        await agent.prompt("Check both versions").result()
    messages = provider.requests[-1].messages
    assert "Preserve v1" in messages[0].text
    assert [msg.text for msg in messages[1:]] == ["first", "Add v2", "second", "Check both versions"]
    entry = agent.session.active_view().compaction
    assert entry and entry.details["ready_at_commit"] and entry.details["foreground_wait_ms"] == 0
    assert agent.trace and any(span.attributes.get("idle") for span in agent.trace.spans)
    await agent.aclose()
    assert agent.cumulative_usage().total_tokens == 445_213
    assert not agent.session.detached_usage


async def test_reach_input_limit_waits_for_existing_draft_without_starting_a_duplicate() -> None:
    provider = DelayedSummary([reply("first", 250_175), reply("second", 100)])
    agent = resident_agent(provider)
    async with asyncio.timeout(3):
        await agent.prompt("Original task").result()
        await provider.started.wait()
        run = agent.prompt("Another task")
        await wait_for_state(agent, "committing")
        assert agent.waiting_for_compaction and len(provider.requests) == 1
        with pytest.raises(RuntimeError, match="Another prompt"):
            agent.prompt("Duplicate request")
        with pytest.raises(RuntimeError, match="prompt"):
            await agent.compact()
        assert provider.cancel is not None and not provider.cancel.is_set()
        provider.summaries[0].finish(reply("First task summary", 20))
        await run.result()
    assert len(provider.summaries) == 1
    assert not agent.waiting_for_compaction
    assert [msg.text for msg in provider.requests[-1].messages[1:]] == ["first", "Another task"]
    entry = agent.session.active_view().compaction
    assert entry and not entry.details["ready_at_commit"] and entry.details["foreground_wait_ms"] > 0
    await agent.aclose()


@pytest.mark.parametrize("change", ["rollback", "return_to_leaf", "model", "settings", "tools", "policy"])
async def test_resident_draft_after_reconfiguration_never_replaces_history(tmp_path: Path, change: str) -> None:
    provider = DelayedSummary([reply("first", 205_000), reply("second", 50)])
    agent = resident_agent(provider, checkpoint_manager=CheckpointManager(tmp_path))
    async with asyncio.timeout(3):
        await agent.prompt("Start").result()
        await provider.started.wait()
        provider.summaries[0].finish(reply("stale draft", 27))
        await wait_for_state(agent, "ready")
        leaf = agent.session.leaf_id
        if change == "rollback":
            agent.rollback(None)
        elif change == "return_to_leaf":
            agent.session.navigate(None)
            agent.session.navigate(leaf)
        elif change == "model":
            agent.set_model(replace(MODEL, model_id="changed"))
        elif change == "settings":
            agent.context_engine.compaction_settings = replace(SETTINGS, enabled=False)
        elif change == "tools":
            agent.register_tool(ReadContract(provider))
        else:
            agent.remove_hook("context_governance")
        await agent.prompt("Next").result()
        assert agent.session.detached_usage == [Usage(input_tokens=27)]
        assert agent.session.active_view().compaction is None
        assert all("stale draft" not in msg.text for msg in provider.requests[-1].messages)
        await agent.aclose()
        await agent.aclose()
    assert agent.session.detached_usage == [Usage(input_tokens=27)]


async def test_idle_draft_close_cancels_work_without_a_new_request() -> None:
    provider = DelayedSummary([reply("finished", 205_000)])
    agent = resident_agent(provider)
    async with asyncio.timeout(3):
        await agent.prompt("Complete task").result()
        await provider.started.wait()
        await agent.aclose()
    assert agent.background_compaction.state == "idle"
    assert provider.cancel and provider.cancel.is_set()
    assert provider.summaries[0].done
    with pytest.raises(RuntimeError, match="closed"):
        agent.prompt("Try again")


@pytest.mark.parametrize("summary_ready", [False, True])
async def test_close_drains_manual_compaction_without_a_late_commit(summary_ready: bool) -> None:
    provider = DelayedSummary()
    agent = make_agent(provider)
    leaf = agent.session.leaf_id
    async with asyncio.timeout(3):
        pending = asyncio.create_task(agent.compact())
        await provider.started.wait()
        assert agent.waiting_for_compaction
        with pytest.raises(RuntimeError, match="manual compaction"):
            agent.prompt("Follow up")
        with pytest.raises(RuntimeError, match="already running"):
            await agent.compact()
        if summary_ready:
            provider.summaries[0].finish(reply("Do not commit", 15))
        await agent.aclose()
        assert provider.cancel is not None and provider.cancel.is_set()
        assert provider.summaries[0].done
        assert await pending is None
        with pytest.raises(RuntimeError, match="closed"):
            await agent.compact()
    assert not agent.waiting_for_compaction
    assert agent.session.leaf_id == leaf and agent.session.active_view().compaction is None
    assert agent.session.detached_usage == ([Usage(input_tokens=15)] if summary_ready else [])


async def test_caller_cancellation_releases_a_manual_compaction_for_retry() -> None:
    provider = DelayedSummary()
    agent = make_agent(provider)
    async with asyncio.timeout(3):
        pending = asyncio.create_task(agent.compact())
        await provider.started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert provider.summaries[0].done and not agent.waiting_for_compaction
        assert agent.session.active_view().compaction is None
        provider.started.clear()
        retry = asyncio.create_task(agent.compact())
        await provider.started.wait()
        provider.summaries[1].finish(reply("Retried summary", 24))
        entry = await retry
    assert entry is not None and entry == agent.session.active_view().compaction
    assert agent.cumulative_usage().total_tokens == 204_024
    await agent.aclose()


async def test_only_the_active_turn_can_compact_during_a_prompt() -> None:
    provider = DelayedSummary([reply("done")])
    agent = make_agent(provider)
    entered = asyncio.Event()
    resume = asyncio.Event()
    cancel = asyncio.Event()

    async def custom_policy(turn: ContextTurn) -> list[LLMMessage] | None:
        entered.set()
        await resume.wait()
        return await asyncio.wait_for(turn.compact(), timeout=2)

    agent.replace_hook(ContextGovernanceHook(custom_policy))
    async with asyncio.timeout(3):
        run = agent.prompt("Next step", cancel_event=cancel)
        await entered.wait()
        for shared_cancel in (None, cancel):
            with pytest.raises(RuntimeError, match="prompt"):
                await agent.compact(cancel_event=shared_cancel)
        assert not provider.summaries
        resume.set()
        await provider.started.wait()
        provider.summaries[0].finish(reply("Keep v1", 16))
        await run.result()
    assert len(provider.summaries) == 1 and provider.cancel is cancel
    assert "Keep v1" in provider.requests[-1].messages[0].text
    assert not agent.waiting_for_compaction
    await agent.aclose()


async def test_session_close_drains_a_stalled_foreground_and_its_provider() -> None:
    entered = asyncio.Event()
    released = asyncio.Event()

    class StalledProvider(DelayedSummary):
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            stream = AssistantEventStream()

            async def stall() -> None:
                try:
                    entered.set()
                    await asyncio.Event().wait()
                finally:
                    released.set()

            stream.start(stall())
            return stream

    agent = resident_agent(StalledProvider())
    async with asyncio.timeout(3):
        run = agent.prompt("Start")
        await entered.wait()
        await agent.aclose()
    assert run.done and released.is_set() and not agent.is_running
    assert agent.background_compaction.state == "idle"


async def test_failed_idle_summary_does_not_delete_history_or_double_count_usage() -> None:
    provider = DelayedSummary([reply("done", 220_000), reply("next", 20)])
    agent = resident_agent(provider)
    async with asyncio.timeout(3):
        await agent.prompt("Start").result()
        await provider.started.wait()
        provider.started.clear()
        provider.summaries[0].finish(reply("  ", 7))
        await wait_for_state(agent, "failed")
        assert agent.session.active_view().compaction is None
        run = agent.prompt("Continue")
        await provider.started.wait()
        provider.summaries[1].finish(reply("Recovered", 19))
        await run.result()
    assert "Recovered" in provider.requests[-1].messages[0].text
    assert agent.session.detached_usage == [Usage(input_tokens=7)]
    assert agent.cumulative_usage().total_tokens == 220_046
    await agent.aclose()
