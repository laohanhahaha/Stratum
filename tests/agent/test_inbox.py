from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import AgentSession, AgentToolResult, BudgetConfig
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.context import CompactionSettings
from stratum.session import SessionManager

MODEL = ModelSpec("faux", "queue", "faux")
DONE = AssistantMessage((TextContent("ok"),), "faux", "queue", "faux")
BATCH = AssistantMessage(
    (ToolCallContent("one", "wait"), ToolCallContent("two", "wait")),
    "faux", "queue", "faux", stop_reason="tool_use",
)


class WaitTool:
    name = "wait"
    description = "Wait for test release"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        self.started.set()
        await asyncio.wait_for(self.release.wait(), 3)
        return AgentToolResult.text("ready")


def build(tmp_path: Path, provider: FauxProvider, tool: WaitTool, **kwargs: Any) -> AgentSession:
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return AgentSession(
        model=MODEL, registry=registry, session=SessionManager.create(str(tmp_path), tmp_path / "session.jsonl"),
        tools=[tool], **kwargs,
    )


@pytest.mark.parametrize("guard", [True, False])
async def test_steering_preserves_run_and_waits_for_all_results(tmp_path: Path, guard: bool) -> None:
    tool = WaitTool()
    provider = FauxProvider([BATCH, DONE])
    agent = build(tmp_path, provider, tool, compaction_settings=CompactionSettings(guard_window=guard))
    stream = agent.prompt("initial")
    await asyncio.wait_for(tool.started.wait(), 3)
    assert agent.session.run
    origin = agent.session.run.run_id
    first, second = agent.steer("constraint"), agent.steer("more")
    assert not first.done() and len(provider.requests) == 1
    with pytest.raises(RuntimeError, match="active"):
        agent.prompt("racing")
    tool.release.set()
    messages = await stream.result()
    assert await first and await second
    assert [message.role for message in messages] == ["user", "assistant", "tool_result", "tool_result", "user", "assistant"]
    assert provider.requests[1].messages[-1].text == "constraint\n\nmore"
    assert agent.session.run.run_id == origin and agent.session.run.status == "completed"
    await agent.aclose()
    assert SessionManager.open(tmp_path / "session.jsonl").build_active_messages() == messages


async def test_steer_while_waiting_for_final_text_and_collect_fifo(tmp_path: Path) -> None:
    provider = FauxProvider([DONE] * 4)
    agent = build(tmp_path, provider, WaitTool())
    stream = agent.prompt("original")
    accepted = agent.steer("correction")
    grouped = [agent.enqueue(text, collect=True) for text in ("A", "B")]
    skipped = agent.enqueue("never")
    skipped.cancel()
    final = agent.enqueue("next")
    assert await accepted
    assert len(await stream.result()) == 4
    assert await grouped[0] == await grouped[1]
    assert (await final)[0].text == "next"
    assert [request.messages[-1].text for request in provider.requests] == ["original", "correction", "A\n\nB", "next"]
    assert not agent.is_running
    await agent.aclose()


async def test_interrupt_redirect_precedes_queued_work(tmp_path: Path) -> None:
    tool = WaitTool()
    provider = FauxProvider([BATCH, DONE, DONE])
    agent = build(tmp_path, provider, tool)
    stream = agent.prompt("original")
    await asyncio.wait_for(tool.started.wait(), 3)
    pending = agent.steer("obsolete")
    later = agent.enqueue("later")
    redirect = agent.enqueue("redirect", interrupt=True)
    tool.release.set()
    results = [msg for msg in await stream.result() if isinstance(msg, ToolResultMessage)]
    assert len(results) == 2 and results[-1].is_error
    assert not await pending
    assert (await redirect)[0].text == "redirect"
    assert (await later)[0].text == "later"
    assert [req.messages[-1].text for req in provider.requests] == ["original", "redirect", "later"]
    await agent.aclose()


async def test_exhausted_run_refuses_followup_and_drops_unconsumed_steering(tmp_path: Path) -> None:
    tool = WaitTool()
    tool.release.set()
    provider = FauxProvider([BATCH])
    agent = build(tmp_path, provider, tool, budget_config=BudgetConfig(max_turns=1))
    stream = agent.prompt("original")
    receipt = agent.steer("correction")
    queued = agent.enqueue("later")
    await stream.result()
    assert not await receipt
    with pytest.raises(RuntimeError, match="Resume"):
        await queued
    assert len(provider.requests) == 1
    assert agent.session.run and agent.session.run.status == "budget_exhausted"
    await agent.aclose()


async def test_host_can_close_its_own_session_with_waiting_prompt(tmp_path: Path) -> None:
    provider = FauxProvider([DONE])
    agent = build(tmp_path, provider, WaitTool())
    async with asyncio.timeout(2), agent.host_operation():
        queued = agent.enqueue("pending")
        await asyncio.sleep(0)
        await agent.aclose()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert not provider.requests


async def test_cancel_before_first_turn_resolves_steering(tmp_path: Path) -> None:
    provider = FauxProvider([DONE])
    agent = build(tmp_path, provider, WaitTool())
    stream = agent.prompt("never")
    receipt = agent.steer("never delivered")
    await stream.aclose()
    assert not await asyncio.wait_for(receipt, 1)
    assert not agent.is_running and not provider.requests
    assert (await agent.prompt("next").result())[0].text == "next"
    await agent.aclose()


async def test_host_operation_defers_queue_and_close_releases_pending(tmp_path: Path) -> None:
    provider = FauxProvider([DONE])
    agent = build(tmp_path, provider, WaitTool())
    async with agent.host_operation():
        with pytest.raises(RuntimeError, match="active"):
            agent.steer("unexpected")
        queued = agent.enqueue("later")
        await asyncio.sleep(0)
        assert not provider.requests
    assert isinstance((await queued)[0], UserMessage)
    never = agent.enqueue("never")
    await agent.aclose()
    with pytest.raises(asyncio.CancelledError):
        await never
    assert len(provider.requests) == 1
