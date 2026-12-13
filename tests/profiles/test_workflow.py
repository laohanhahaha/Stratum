from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from stratum.agent import AgentRoleSpec, AgentSession, RoleRegistry, TraceRecorder
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from stratum.cli.main import _workflow_command, build_parser
from stratum.plugins import (
    PlanPlugin,
    SessionRecallPlugin,
    WorkflowPlugin,
    WorkspaceAccessPlugin,
    run_workflow,
)
from stratum.policy import WorkspacePolicyGuard
from stratum.profiles import AgentProfile, assemble_agent
from stratum.session import ExtensionEntry, SessionManager
from stratum.tools import PlanTracker, ReadTool, UpdatePlanTool, WriteTool
from stratum.workflow import WorkflowState, WorkflowTransform

MODEL = ModelSpec("faux", "workflow", "faux")
ROLE = AgentRoleSpec(
    "analyst", "Find evidence", "Read only the relevant document.",
    allowed_tools=frozenset({"read", "write", "propose_workflow", "session_recall"}), default_max_turns=3,
)
TEXT = {"kind": "text", "id": "source", "text": "notes.txt"}
REACT = {
    "kind": "react", "id": "inspect", "task": "Find the release date.", "role": "analyst",
    "depends_on": ["source"], "max_turns": 3,
}
JOIN = {"kind": "join", "id": "report", "depends_on": ["source", "inspect"]}
DRAFT = {"goal": "Prepare release notes", "nodes": [JOIN, REACT, TEXT]}


def answer(text: str) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "faux", "workflow", "faux", usage=Usage(output_tokens=5))


def call(name: str, args: dict[str, Any]) -> AssistantMessage:
    return AssistantMessage(
        (ToolCallContent("tc", name, args),), "faux", "workflow", "faux",
        stop_reason="tool_use", usage=Usage(input_tokens=10),
    )


def build(tmp_path: Path, provider: FauxProvider, *, plan: bool = False, limit: int = 4) -> AgentSession:
    registry = ProviderRegistry()
    registry.register("faux", provider)
    path = tmp_path / "history.jsonl"
    profile = AgentProfile("research", "Prepare a proposal.", plugins=(
        WorkspaceAccessPlugin(WorkspacePolicyGuard(tmp_path, plan_mode=plan)),
        SessionRecallPlugin(),
        WorkflowPlugin(roles=RoleRegistry.from_specs([ROLE]), max_turns=limit),
    ))
    return assemble_agent(
        profile, cwd=tmp_path, registry=registry, model=MODEL, trace=TraceRecorder(),
        session=SessionManager.open(path) if path.exists() else SessionManager.create(str(tmp_path), path),
        extra_tools=[ReadTool(tmp_path), WriteTool(tmp_path)],
    ).session


@pytest.mark.parametrize("nodes", [
    [], [{**TEXT, "id": f"input{index}"} for index in range(65)], [TEXT, TEXT], [JOIN, TEXT],
    [{**JOIN, "depends_on": ["report"]}],
    [JOIN, {**REACT, "depends_on": ["report"]}, TEXT],
    [TEXT, {**REACT, "role": "unregistered"}],
    [TEXT, {**REACT, "max_turns": 4}], [TEXT, {**REACT, "max_turns": True}],
    [TEXT, REACT, {**REACT, "id": "second"}],
    [TEXT, {**REACT, "task": "   "}], [TEXT, {**REACT, "tool": "write"}],
    [TEXT, {**JOIN, "depends_on": ["source", "source"]}],
    [TEXT, {"id": "step", "kind": "transform", "operation": "unknown", "depends_on": ["source"]}],
])
async def test_invalid_draft_is_rejected_before_work(tmp_path: Path, nodes: list[dict[str, Any]]) -> None:
    provider = FauxProvider()
    agent = build(tmp_path, provider)
    tool = agent.get_tool("propose_workflow")
    assert tool
    result = await tool.execute({"goal": "test", "nodes": nodes})
    assert result.is_error and not provider.requests and not agent.session.children
    await agent.aclose()


async def test_proposal_host_approval_and_isolated_react(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("Friday", encoding="utf-8")
    provider = FauxProvider([
        call("propose_workflow", DRAFT), answer("Please review"),
        call("read", {"path": "notes.txt"}), answer("Friday"),
    ])
    agent = build(tmp_path, provider, plan=True)
    await agent.prompt("private parent context").result()
    state = WorkflowState.current(agent.session)
    assert state and state.status == "proposed" and not state.outputs
    assert len(provider.requests) == 2 and not agent.session.children
    assert not agent.get_tool("run_workflow") and not agent.get_tool("update_plan")
    with pytest.raises(ValueError, match="Plan Mode"):
        await run_workflow(agent, state.proposal_id)
    agent.set_plan_mode(False)
    with pytest.raises(ValueError, match="Review"):
        await run_workflow(agent, "stale-id")
    assert len(provider.requests) == 2
    history = agent.active_messages
    result = await run_workflow(agent, state.proposal_id)
    assert result.status == "completed" and result.outputs["report"] == "notes.txt\nFriday"
    assert agent.active_messages == history
    child = provider.requests[2]
    assert [tool.name for tool in child.tools] == ["read"]
    assert len(child.messages) == 1 and isinstance(child.messages[0], UserMessage)
    assert "notes.txt" in child.messages[0].text and "private parent" not in child.messages[0].text
    last = provider.requests[3].messages[-1]
    assert isinstance(last, ToolResultMessage) and "Friday" in last.text
    assert agent.cumulative_usage(include_subagents=True).total_tokens == 30
    assert agent.trace
    nodes = [span for span in agent.trace.spans if span.name == "workflow.node"]
    assert [span.attributes["node"] for span in nodes] == ["source", "inspect", "report"]
    assert any(span.kind == "subagent" and span.parent_span_id == nodes[1].span_id for span in agent.trace.spans)
    await agent.aclose()
    reopened = build(tmp_path, FauxProvider())
    assert (await run_workflow(reopened, state.proposal_id)).outputs == result.outputs
    assert len(reopened.session.children) == 1 and reopened.cumulative_usage(include_subagents=True).total_tokens == 30
    await reopened.switch_branch(state.proposal_id, summarize=False)
    original = WorkflowState.current(reopened.session)
    assert original and not original.outputs
    root = reopened.session.get_branch()[0].id
    await reopened.switch_branch(root, summarize=False)
    assert WorkflowState.current(reopened.session) is None
    await reopened.aclose()


async def test_budget_stops_dependents_and_explicit_retry_keeps_results(tmp_path: Path) -> None:
    draft = {**DRAFT, "nodes": [TEXT, {**REACT, "max_turns": 1}, JOIN]}
    provider = FauxProvider([
        call("propose_workflow", draft), answer("Review"), call("read", {"path": "notes.txt"}),
    ])
    agent = build(tmp_path, provider)
    await agent.prompt("propose").result()
    draft_state = WorkflowState.current(agent.session)
    assert draft_state
    result = await run_workflow(agent, draft_state.proposal_id)
    assert result.status == "budget_exceeded" and result.outputs == {"source": "notes.txt"}
    assert len(provider.requests) == 3
    await agent.aclose()
    retry = FauxProvider([answer("Monday")])
    reopened = build(tmp_path, retry)
    result = await run_workflow(reopened, draft_state.proposal_id)
    assert result.status == "completed" and result.outputs["report"] == "notes.txt\nMonday"
    assert len(retry.requests) == 1
    started = [entry.data["node"] for entry in reopened.session.get_branch()
               if isinstance(entry, ExtensionEntry) and entry.data["status"] == "running"]
    assert started == ["source", "inspect", "inspect", "report"]
    await reopened.aclose()


async def test_cancel_reopen_revalidate_and_detach(tmp_path: Path) -> None:
    provider = FauxProvider([call("propose_workflow", DRAFT), answer("Review")])
    agent = build(tmp_path, provider)
    await agent.prompt("ask").result()
    state = WorkflowState.current(agent.session)
    assert state
    stop = asyncio.Event()
    stop.set()
    result = await run_workflow(agent, state.proposal_id, cancel_event=stop)
    assert result.status == "cancelled" and not result.outputs and not agent.session.children
    await agent.aclose()
    reopened = build(tmp_path, FauxProvider(), limit=2)
    with pytest.raises(ValueError, match="exceeds"):
        await run_workflow(reopened, state.proposal_id)
    reopened.remove_hook("workflow")
    assert not reopened.get_tool("propose_workflow")
    with pytest.raises(ValueError, match="not installed"):
        await run_workflow(reopened, state.proposal_id)
    await reopened.aclose()


async def test_cli_can_inspect_and_run_a_deterministic_draft_without_agents(tmp_path: Path) -> None:
    assert not build_parser().parse_args([]).workflow
    assert build_parser().parse_args(["--workflow"]).workflow
    args = build_parser().parse_args(["--workflow", "--workflow-max-nodes", "120", "--workflow-concurrency", "2"])
    assert args.workflow_max_nodes == 120 and args.workflow_concurrency == 2
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--workflow-concurrency", "0"])
    profile = AgentProfile("example", "Draft", plugins=(WorkflowPlugin(),))
    provider = FauxProvider([call("propose_workflow", {"goal": "Input", "nodes": [TEXT]}), answer("Ready")])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = assemble_agent(profile, cwd=tmp_path, registry=registry, model=MODEL).session
    await agent.prompt("draft").result()
    state = WorkflowState.current(agent.session)
    assert state
    console = MagicMock()
    await _workflow_command(console, agent, "/workflow")
    assert state.proposal_id in str(console.print.call_args_list)
    await _workflow_command(console, agent, f"/workflow run {state.proposal_id}")
    assert "completed" in str(console.print.call_args_list) and len(provider.requests) == 2
    await agent.aclose()


def transform_agent(root: Path, provider: FauxProvider, plugin: WorkflowPlugin) -> AgentSession:
    path = root / "transform.jsonl"
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return assemble_agent(
        AgentProfile("example", "Draft", plugins=(plugin,)), cwd=root, model=MODEL, registry=registry,
        session=SessionManager.open(path) if path.exists() else SessionManager.create(str(root), path),
    ).session


async def test_wide_workflow_bounded_fanout_and_deterministic_join(tmp_path: Path) -> None:
    active, peak = 0, 0
    paired = asyncio.Event()

    async def normalize(inputs: Mapping[str, str], cancel: asyncio.Event) -> str:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 2:
            paired.set()
        await asyncio.wait_for(paired.wait(), 2)
        await asyncio.sleep(0)
        active -= 1
        return next(iter(inputs.values())).upper()

    sources = [{**TEXT, "id": f"in{index}", "text": f"file{index}"} for index in range(13)]
    transforms = [{"id": f"out{index}", "kind": "transform", "operation": "normalize", "depends_on": [source["id"]]}
                  for index, source in enumerate(sources)]
    join = {**JOIN, "depends_on": [node["id"] for node in reversed(transforms)]}
    draft = {"goal": "Uppercase", "nodes": [join, *transforms, *sources]}
    provider = FauxProvider([call("propose_workflow", draft), answer("Ready")])
    plugin = WorkflowPlugin(max_nodes=27, max_concurrency=2, transforms={"normalize": WorkflowTransform("Uppercase", normalize)})
    agent = transform_agent(tmp_path, provider, plugin)
    tool = agent.get_tool("propose_workflow")
    assert tool and tool.parameters["properties"]["nodes"]["maxItems"] == 27
    variants = tool.parameters["properties"]["nodes"]["items"]["anyOf"]
    assert next(item for item in variants if item["title"] == "TransformNode")["properties"]["operation"]["enum"] == ["normalize"]
    await agent.prompt("propose").result()
    draft_state = WorkflowState.current(agent.session)
    assert draft_state and peak == 0
    result = await run_workflow(agent, draft_state.proposal_id)
    assert result.status == "completed" and peak == 2
    assert result.outputs["report"] == "\n".join(f"FILE{index}" for index in reversed(range(13)))
    await agent.aclose()
    restricted = transform_agent(tmp_path, FauxProvider(), WorkflowPlugin())
    with pytest.raises(ValueError, match="Unavailable workflow operation"):
        await run_workflow(restricted, draft_state.proposal_id)
    await restricted.aclose()


async def test_failed_sibling_survives_late_success_and_reopen(tmp_path: Path) -> None:
    attempts: list[str] = []
    failed = asyncio.Event()

    async def check(inputs: Mapping[str, str], cancel: asyncio.Event) -> str:
        key = next(iter(inputs))
        attempts.append(key)
        if key == "source" and not failed.is_set():
            failed.set()
            raise ValueError("try again")
        await asyncio.wait_for(failed.wait(), 2)
        return key

    transform = {"kind": "transform", "operation": "check"}
    draft = {"goal": "check", "nodes": [
        TEXT, {**TEXT, "id": "other"},
        {**transform, "id": "left", "depends_on": ["source"]},
        {**transform, "id": "right", "depends_on": ["other"]},
        {**JOIN, "depends_on": ["left", "right"]},
    ]}
    plugin = WorkflowPlugin(transforms={"check": WorkflowTransform("Check", check)})
    agent = transform_agent(tmp_path, FauxProvider([call("propose_workflow", draft), answer("ok")]), plugin)
    await agent.prompt("propose").result()
    draft_state = WorkflowState.current(agent.session)
    assert draft_state
    result = await run_workflow(agent, draft_state.proposal_id)
    assert result.status == "error" and result.last_node == "left" and result.error == "try again"
    assert result.outputs["right"] == "other" and "report" not in result.outputs
    await agent.aclose()
    reopened = transform_agent(tmp_path, FauxProvider(), plugin)
    restored = WorkflowState.current(reopened.session)
    assert restored and restored.status == "error" and restored.node_status == result.node_status
    result = await run_workflow(reopened, draft_state.proposal_id)
    assert result.status == "completed" and result.outputs["report"] == "source\nother"
    assert attempts.count("other") == 1 and attempts.count("source") == 2
    await reopened.aclose()


@pytest.mark.parametrize("options", [{"max_concurrency": 0}, {"max_nodes": -1}, {"max_nodes": True}])
def test_workflow_limits_reject_invalid_values(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        WorkflowPlugin(**options)


async def test_parallel_react_sessions_share_neither_inputs_nor_traces(tmp_path: Path) -> None:
    barrier = asyncio.Barrier(2)

    async def rendezvous(event: dict[str, Any]) -> None:
        if event["type"] == "subagent_start":
            await asyncio.wait_for(barrier.wait(), 3)

    draft = {"goal": "compare", "nodes": [
        {**REACT, "id": "left", "task": "Read left", "depends_on": []},
        {**REACT, "id": "right", "task": "Read right", "depends_on": []},
        {**JOIN, "depends_on": ["right", "left"]},
    ]}
    plugin = WorkflowPlugin(roles=RoleRegistry.from_specs([ROLE]), max_concurrency=2, event_sink=rendezvous)
    provider = FauxProvider([call("propose_workflow", draft), answer("Ready"), answer("first"), answer("second")])
    agent = transform_agent(tmp_path, provider, plugin)
    agent.trace = TraceRecorder()
    await agent.prompt("private task").result()
    state = WorkflowState.current(agent.session)
    assert state
    result = await run_workflow(agent, state.proposal_id)
    assert result.status == "completed" and len(agent.session.children) == 2
    assert result.outputs["report"] == result.outputs["right"] + "\n" + result.outputs["left"]
    assert agent.cumulative_usage(include_subagents=True).total_tokens == 25
    prompts = [request.messages[0].text for request in provider.requests[2:]]
    assert len(prompts) == 2 and all("private task" not in prompt for prompt in prompts)
    assert all(("Read left" in prompt) != ("Read right" in prompt) for prompt in prompts)
    children = [span for span in agent.trace.spans if span.kind == "subagent"]
    parents = {span.span_id for span in agent.trace.spans if span.attributes.get("kind") == "react"}
    assert len(parents) == 2 and {child.parent_span_id for child in children} == parents
    await agent.aclose()


async def test_planning_is_independent_and_changes_invalidate_approval(tmp_path: Path) -> None:
    tracker = PlanTracker()
    profile = AgentProfile("example", "Plan", plugins=(
        PlanPlugin(tracker), WorkspaceAccessPlugin(WorkspacePolicyGuard(tmp_path, plan_mode=True)),
    ))
    agent = assemble_agent(profile, cwd=tmp_path, model=MODEL).session
    assert [tool.name for tool in agent.tools] == ["update_plan"]
    tool = agent.get_tool("update_plan")
    assert isinstance(tool, UpdatePlanTool)
    step = {"title": "Review", "status": "pending"}
    assert not (await tool.execute({"steps": [step]})).is_error
    agent.set_plan_mode(False)
    assert tracker.approved
    for invalid in ([step] * 13, [{"title": "Missing status"}], [{**step, "title": None}]):
        assert (await tool.execute({"steps": invalid})).is_error
        assert tracker.approved and len(tracker.steps) == 1
    await tool.execute({"steps": [step], "goal": "New objective"})
    assert not tracker.approved
    await agent.aclose()


async def test_running_node_is_exclusive_and_cancel_does_not_advance(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def pause_at_start(event: dict[str, Any]) -> None:
        if event["type"] == "subagent_start":
            started.set()
            await release.wait()

    provider = FauxProvider([call("propose_workflow", DRAFT), answer("Review"), answer("Monday")])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    profile = AgentProfile("example", "Draft", plugins=(
        WorkflowPlugin(roles=RoleRegistry.from_specs([ROLE]), event_sink=pause_at_start),
    ))
    agent = assemble_agent(profile, cwd=tmp_path, registry=registry, model=MODEL).session
    await agent.prompt("draft").result()
    state = WorkflowState.current(agent.session)
    assert state
    active = asyncio.create_task(run_workflow(agent, state.proposal_id))
    await asyncio.wait_for(started.wait(), timeout=3)
    try:
        with pytest.raises(RuntimeError, match="busy"):
            await run_workflow(agent, state.proposal_id)
        with pytest.raises(RuntimeError, match="active"):
            agent.prompt("concurrent")
        with pytest.raises(RuntimeError, match="navigate"):
            await agent.switch_branch(state.proposal_id, summarize=False)
        with pytest.raises(RuntimeError, match="host operation"):
            agent.set_model(MODEL)
        agent.interrupt("user")
    finally:
        release.set()
    stopped = await active
    assert stopped.status == "cancelled" and stopped.outputs == {"source": "notes.txt"}
    assert not agent.is_running and len(provider.requests) == 2
    result = await run_workflow(agent, state.proposal_id)
    assert result.outputs["report"] == "notes.txt\nMonday"
    await agent.aclose()
