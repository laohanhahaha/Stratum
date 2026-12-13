from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentRoleSpec,
    AgentSession,
    AgentToolResult,
    BudgetConfig,
    JobContext,
    JobManager,
    RoleRegistry,
    SubagentTaskSpec,
    TraceRecorder,
)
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
from stratum.session import SessionManager
from stratum.tools.multi_agent import attach_multi_agent
from stratum.tools.session_recall import SessionRecallTool

MODEL = ModelSpec("faux", "primary", "faux")
DONE = AssistantMessage((TextContent("done"),), "faux", "primary", "faux")


async def test_jobs_limit_cancel_timeout_failure_and_waiter_isolation() -> None:
    manager = JobManager(max_concurrency=1)
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def worker(payload: dict[str, Any], context: JobContext) -> Any:
        calls.append(context.id)
        started.set()
        await release.wait()
        return payload["result"]

    manager.register("worker", worker)
    with pytest.raises(ValueError):
        manager.register("worker", worker)
    with pytest.raises(ValueError):
        await manager.submit("other", {})
    first = await manager.submit("worker", {"result": {"id": 12}})
    await asyncio.wait_for(started.wait(), 2)
    assert await manager.status(first.id) == "running"
    queued = await manager.submit("worker", {})
    assert (await manager.cancel(queued.id)).status == "cancelled"
    waiter = asyncio.create_task(manager.result(first.id))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert calls == [first.id] and await manager.status(first.id) == "running"
    release.set()
    assert await manager.result(first.id) == {"id": 12}
    broken = await manager.submit("worker", {})
    with pytest.raises(RuntimeError, match="KeyError"):
        await manager.result(broken.id)
    release.clear()
    slow = await manager.submit("worker", {}, timeout=0.02)
    assert (await manager.wait(slow.id)).status == "timed_out"
    active = await manager.submit("worker", {})
    await asyncio.sleep(0)
    await manager.aclose()
    assert await manager.status(active.id) == "cancelled"
    assert manager.events.qsize() == 5
    with pytest.raises(RuntimeError, match="closed"):
        await manager.submit("worker", {})


async def test_restart_reconciles_without_reexecuting_or_persisting_payload(tmp_path: Path) -> None:
    path = tmp_path / "jobs.json"
    started = asyncio.Event()

    async def work(payload: dict[str, Any], context: JobContext) -> None:
        started.set()
        await asyncio.Event().wait()

    manager = JobManager(path=path, session_id="own")
    manager.register("work", work)
    job = await manager.submit("work", {"transient": "not-persisted"}, notify_agent=True)
    await asyncio.wait_for(started.wait(), 2)
    saved = path.read_text(encoding="utf-8")
    await manager.aclose()
    assert "not-persisted" not in saved
    path.write_text(saved, encoding="utf-8")
    with pytest.raises(ValueError, match="another session"):
        JobManager(path=path, session_id="other")
    restored = JobManager(path=path, session_id="own")
    assert await restored.status(job.id) == "unknown"
    assert restored.pending_notifications()[0].id == job.id
    restored.reconcile(job.id, succeeded=True, result={"resource_id": "123"})
    assert await JobManager(path=path, session_id="own").result(job.id) == {"resource_id": "123"}
    with pytest.raises(ValueError):
        restored.reconcile(job.id, succeeded=True)


class Gate:
    description = "Pause until explicitly released"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}
    side_effect = "read_only"

    def __init__(self, name: str) -> None:
        self.name = name
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        self.started.set()
        await self.release.wait()
        return AgentToolResult.text("released")


def call(name: str, **args: Any) -> AssistantMessage:
    return AssistantMessage((ToolCallContent(name, name, args),), "faux", "primary", "faux", stop_reason="tool_use")


async def test_background_delegation_overlaps_parent_and_preserves_tool_groups(tmp_path: Path) -> None:
    child, parent, forbidden = Gate("child"), Gate("parent"), Gate("unsafe")
    forbidden.side_effect = "external"
    calls: list[LLMRequest] = []

    def respond(request: LLMRequest, index: int) -> AssistantMessage:
        if request.system_blocks[0].text == "isolated":
            if isinstance(request.messages[-1], UserMessage):
                return call("child")
            return AssistantMessage((TextContent("private result"),), "faux", "primary", "faux", Usage(input_tokens=21))
        calls.append(request)
        if len(calls) == 1:
            return call("delegate_task", execution="background", task="inspect", role="scout")
        if len(calls) == 2:
            return call("parent")
        return DONE

    provider = FauxProvider(handler=respond)
    registry = ProviderRegistry()
    registry.register("faux", provider)
    path = tmp_path / "session.jsonl"
    trace = TraceRecorder()
    agent = AgentSession(model=MODEL, registry=registry, session=SessionManager.create(str(tmp_path), path),
                         tools=[child, parent, forbidden], trace=trace)
    roles = RoleRegistry.from_specs([AgentRoleSpec("scout", "read", "isolated", frozenset({"child", "unsafe", "delegate_task"}))])
    coordinator = attach_multi_agent(agent, role_registry=roles, inject_guidance=False)
    async with asyncio.timeout(4):
        run = agent.prompt("start")
        await child.started.wait()
        await parent.started.wait()
        submitted = calls[1].messages[-1]
        assert isinstance(submitted, ToolResultMessage)
        job_id = submitted.details["job_id"]
        assert await agent.jobs.status(job_id) == "running"
        leaf = agent.session.leaf_id
        child.release.set()
        result = await agent.jobs.result(job_id)
        assert result["summary"] == "private result" and agent.session.leaf_id == leaf
        assert not agent.session.children
        parent.release.set()
        messages = await run.result()
    child_request = next(request for request in provider.requests if request.system_blocks[0].text == "isolated")
    assert [tool.name for tool in child_request.tools] == ["child"]
    assert [message.role for message in messages[-4:]] == ["assistant", "tool_result", "user", "assistant"]
    assert job_id in messages[-2].text and "private result" not in messages[-2].text
    assert calls[0].tools == calls[-1].tools and calls[0].system_blocks == calls[-1].system_blocks
    assert coordinator.totals()["total_tokens"] == 21
    assert agent.cumulative_usage(include_subagents=True).total_tokens == 21
    assert agent.cumulative_usage().total_tokens == 0
    assert any(span.name == "background_job" and span.attributes["job_id"] == job_id for span in trace.spans)
    control = agent.get_tool("background_job")
    assert control
    fetched = await control.execute({"action": "result", "job_id": job_id})
    assert fetched.details["result"] == result
    await agent.aclose()
    reopened = AgentSession(model=MODEL, session=SessionManager.open(path))
    assert await reopened.jobs.result(job_id) == result
    assert not reopened.jobs.pending_notifications()
    assert reopened.cumulative_usage(include_subagents=True).total_tokens == 21
    assert len(attach_multi_agent(reopened, role_registry=roles).records) == 1
    await reopened.aclose()


async def test_jobs_complete_while_idle_and_follow_their_original_branch(tmp_path: Path) -> None:
    registry = ProviderRegistry()
    provider = FauxProvider([DONE, DONE])
    registry.register("faux", provider)
    path = tmp_path / "session.jsonl"
    agent = AgentSession(model=MODEL, session=SessionManager.create(str(tmp_path), path))
    root = agent.session.append_message(UserMessage("root"))
    origin = agent.session.append_message(DONE)

    async def work(payload: dict[str, Any], context: JobContext) -> str:
        return "private payload"

    agent.jobs.register("work", work)
    job = await agent.jobs.submit("work", {}, notify_agent=True)
    agent.session.navigate(root.id)
    assert (await asyncio.wait_for(agent.jobs.events.get(), 2)).id == job.id
    with pytest.raises(KeyError):
        agent.jobs.get(job.id)
    assert not agent.jobs.pending_notifications()
    agent.session.navigate(origin.id)
    await agent.aclose()
    reopened = AgentSession(model=MODEL, registry=registry, session=SessionManager.open(path))
    await reopened.prompt("first").result()
    await reopened.prompt("second").result()
    assert job.id in provider.requests[0].messages[-1].text
    assert provider.requests[1].messages[-1].text == "second"
    assert "private payload" not in path.read_text(encoding="utf-8")
    assert json.dumps(await reopened.jobs.result(job.id)) == '"private payload"'
    await reopened.aclose()


async def test_background_refuses_writes_and_avoids_bypassing_parent_spend_limit() -> None:
    parent = AgentSession(model=MODEL)
    coordinator = attach_multi_agent(parent)
    with pytest.raises(ValueError, match="read-only"):
        await coordinator.submit_background(SubagentTaskSpec("coder", "write"))
    assert not parent.jobs.records()
    limited = AgentSession(model=MODEL, budget_config=BudgetConfig(max_total_tokens=25))
    with pytest.raises(ValueError, match="budget"):
        await attach_multi_agent(limited).submit_background(SubagentTaskSpec("explorer", "read"))
    await parent.aclose()
    await limited.aclose()


async def test_concurrent_children_cancel_independently_and_recover_reported_usage(tmp_path: Path) -> None:
    first, second = Gate("first"), Gate("second")

    def respond(request: LLMRequest, index: int) -> AssistantMessage:
        if isinstance(request.messages[-1], UserMessage):
            name = request.messages[-1].text
            return AssistantMessage((ToolCallContent(name, name),), "faux", "primary", "faux",
                                    usage=Usage(input_tokens=13), stop_reason="tool_use")
        return DONE

    path = tmp_path / "session.jsonl"
    registry = ProviderRegistry()
    registry.register("faux", FauxProvider(handler=respond))
    agent = AgentSession(model=MODEL, session=SessionManager.create(str(tmp_path), path), registry=registry, tools=[first, second])
    roles = RoleRegistry.from_specs([AgentRoleSpec("scout", "read", "isolated", frozenset({"first", "second"}))])
    coordinator = attach_multi_agent(agent, role_registry=roles)
    control = agent.get_tool("background_job")
    assert control
    async with asyncio.timeout(5):
        left = await coordinator.submit_background(SubagentTaskSpec("scout", "first"))
        right = await coordinator.submit_background(SubagentTaskSpec("scout", "second"))
        await asyncio.gather(first.started.wait(), second.started.wait())
        assert left.child and right.child and left.child["run_id"] != right.child["run_id"]
        cancelled = await control.execute({"action": "cancel", "job_id": left.id})
        assert cancelled.details["status"] == "cancelled"
        assert await agent.jobs.status(right.id) == "running"
        interrupted = path.with_suffix(".jobs.json").read_text(encoding="utf-8")
        second.release.set()
        assert (await agent.jobs.result(right.id))["summary"] == "done"
    assert agent.usage_ledger.total().total_tokens == 26
    await agent.aclose()
    path.with_suffix(".jobs.json").write_text(interrupted, encoding="utf-8")
    reopened = AgentSession(model=MODEL, session=SessionManager.open(path))
    assert await reopened.jobs.status(right.id) == "unknown"
    assert reopened.usage_ledger.total().total_tokens == 26
    assert reopened.session.leaf_id is None
    await reopened.aclose()


async def test_sdk_jobs_do_not_initiate_model_work_or_expose_results() -> None:
    agent = AgentSession(model=MODEL)
    attach_multi_agent(agent)

    async def work(payload: dict[str, Any], context: JobContext) -> str:
        return "host only"

    agent.jobs.register("internal", work)
    job = await agent.jobs.submit("internal", {})
    assert await agent.jobs.result(job.id) == "host only"
    assert not agent.jobs.pending_notifications() and not agent.active_messages
    control = agent.get_tool("background_job")
    assert control
    assert (await control.execute({"job_id": job.id, "action": "result"})).is_error
    await agent.aclose()


async def test_background_recall_is_bound_to_child_history() -> None:
    session = SessionManager.in_memory()
    session.append_message(UserMessage("parent-only-marker private-parent-data"))
    provider = FauxProvider([call("session_recall", query="parent-only-marker"), DONE])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=MODEL, session=session, registry=registry, tools=[SessionRecallTool(session)])
    job = await attach_multi_agent(agent).submit_background(SubagentTaskSpec("explorer", "inspect"))
    assert await agent.jobs.status(job.id) == "pending"
    assert (await agent.jobs.wait(job.id)).status == "succeeded"
    result = provider.requests[1].messages[-1]
    assert isinstance(result, ToolResultMessage) and not result.is_error
    assert "private-parent-data" not in result.text and "[assistant]" in result.text
    await agent.aclose()
