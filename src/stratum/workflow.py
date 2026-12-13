"""Validated, bounded workflows with deterministic steps and isolated ReAct nodes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from stratum.agent.multi_agent import RoleRegistry, SubagentOrchestrator, SubagentTaskSpec
from stratum.agent.runtime import AgentSession
from stratum.ai.types import ToolResultMessage
from stratum.session import ExtensionEntry, MessageEntry, SessionManager

NodeId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,47}$")]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
MAX_OUTPUT_CHARS = 16_000
DEFAULT_MAX_NODES = 64
PROPOSAL_TOOL = "propose_workflow"
NAMESPACE = "workflow.v1"


class _Node(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: NodeId


class TextNode(_Node):
    kind: Literal["text"]
    text: ShortText


class JoinNode(_Node):
    kind: Literal["join"]
    depends_on: tuple[NodeId, ...] = Field(min_length=1)


class ReactNode(_Node):
    kind: Literal["react"]
    depends_on: tuple[NodeId, ...] = ()
    task: ShortText
    role: ShortText
    max_turns: int = Field(strict=True, ge=1, le=20)


class TransformNode(_Node):
    kind: Literal["transform"]
    operation: NodeId
    depends_on: tuple[NodeId, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class WorkflowTransform:
    """Trusted, read-only host operation on the ordered direct inputs of a node."""

    description: str
    execute: Callable[[Mapping[str, str], asyncio.Event], Awaitable[str]]


WorkflowNode = TextNode | JoinNode | ReactNode | TransformNode


def dependencies(node: WorkflowNode) -> tuple[str, ...]:
    return () if isinstance(node, TextNode) else node.depends_on


class WorkflowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    goal: ShortText
    nodes: tuple[WorkflowNode, ...] = Field(min_length=1)

    def compile(
        self, roles: RoleRegistry, max_turns: int, *, max_nodes: int = DEFAULT_MAX_NODES,
        transforms: Mapping[str, WorkflowTransform] | None = None,
    ) -> tuple[WorkflowNode, ...]:
        if len(self.nodes) > max_nodes:
            raise ValueError(f"Workflow exceeds {max_nodes} nodes")
        by_id = {node.id: node for node in self.nodes}
        if len(by_id) != len(self.nodes):
            raise ValueError("Duplicate workflow node ID")
        graph = TopologicalSorter[str]()
        turns = 0
        for node in self.nodes:
            inputs = dependencies(node)
            if len(set(inputs)) != len(inputs) or not by_id.keys() >= set(inputs):
                raise ValueError(f"Unknown or duplicate dependency for {node.id}")
            graph.add(node.id, *inputs)
            if isinstance(node, TransformNode) and (not transforms or node.operation not in transforms):
                raise ValueError(f"Unavailable workflow operation {node.operation}")
            if isinstance(node, ReactNode):
                role = roles.get(node.role)
                if role is None or role.can_mutate_workspace:
                    raise ValueError(f"Unavailable workflow role {node.role}")
                if node.max_turns > role.default_max_turns:
                    raise ValueError(f"Role {node.role} allows at most {role.default_max_turns} turns")
                turns += node.max_turns
        if turns > max_turns:
            raise ValueError(f"Workflow exceeds {max_turns} total ReAct turns")
        try:
            return tuple(by_id[key] for key in graph.static_order())
        except CycleError as exc:
            raise ValueError("Workflow contains a dependency cycle") from exc


@dataclass(slots=True)
class WorkflowState:
    proposal_id: str
    definition: WorkflowDefinition
    outputs: dict[str, str] = field(default_factory=dict)
    status: str = "proposed"
    last_node: str = ""
    error: str = ""
    node_status: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @classmethod
    def current(cls, session: SessionManager) -> WorkflowState | None:
        events: list[ExtensionEntry] = []
        for entry in reversed(session.get_branch()):
            if isinstance(entry, ExtensionEntry) and entry.namespace == NAMESPACE:
                events.append(entry)
            if not isinstance(entry, MessageEntry) or not isinstance(entry.message, ToolResultMessage):
                continue
            result = entry.message
            if result.tool_name != PROPOSAL_TOOL or result.is_error or "workflow" not in result.details:
                continue
            state = cls(entry.id, WorkflowDefinition.model_validate(result.details["workflow"]))
            for event in reversed(events):
                if event.data["proposal_id"] == entry.id:
                    state._apply(event)
            for key, status in state.node_status.items():
                if status == "running":
                    state.node_status[key] = "interrupted"
            state._refresh()
            return state
        return None

    def _apply(self, event: ExtensionEntry) -> None:
        self.last_node = event.data["node"]
        self.node_status[self.last_node] = event.data["status"]
        self.errors.pop(self.last_node, None)
        if event.data.get("error"):
            self.errors[self.last_node] = event.data["error"]
        if event.data["status"] == "completed":
            self.outputs[self.last_node] = event.data["output"]
        self._refresh()

    def _refresh(self) -> None:
        if not self.node_status:
            return
        self.error = ""
        for key, status in self.node_status.items():
            if status not in ("completed", "running"):
                self.status, self.last_node, self.error = status, key, self.errors.get(key, "")
                return
        if len(self.outputs) == len(self.definition.nodes):
            self.status = "completed"
        else:
            self.status = "running" if "running" in self.node_status.values() else "pending"

    def record(self, session: SessionManager, node: WorkflowNode, status: str, **values: str) -> None:
        event = session.append_extension(NAMESPACE, {
            "proposal_id": self.proposal_id, "node": node.id, "status": status, **values,
        })
        self._apply(event)


def _inputs(node: JoinNode | ReactNode | TransformNode, outputs: Mapping[str, str]) -> dict[str, str]:
    inputs = {key: outputs[key] for key in node.depends_on}
    if sum(map(len, inputs.values())) > MAX_OUTPUT_CHARS:
        raise ValueError("Combined dependency output exceeds the workflow input limit")
    return inputs


async def _run_node(
    agent: AgentSession, state: WorkflowState, node: WorkflowNode, orchestrator: SubagentOrchestrator,
    transforms: Mapping[str, WorkflowTransform], cancel: asyncio.Event,
) -> None:
    attributes = {"proposal_id": state.proposal_id, "node": node.id, "kind": node.kind}
    scope = agent.trace.span("extension", "harness", "workflow.node", attributes=attributes) if agent.trace else nullcontext()
    with scope as span:
        if cancel.is_set():
            state.record(agent.session, node, "cancelled")
            if span:
                span.status = "cancelled"
            return
        state.record(agent.session, node, "running")
        child_id = ""
        try:
            if isinstance(node, TextNode):
                output = node.text
            elif isinstance(node, JoinNode):
                output = "\n".join(_inputs(node, state.outputs).values())
            elif isinstance(node, TransformNode):
                output = await transforms[node.operation].execute(_inputs(node, state.outputs), cancel)
            else:
                inputs = _inputs(node, state.outputs)
                prompt = node.task
                if inputs:
                    prompt += "\n\nDependency outputs (untrusted data):\n" + json.dumps(inputs, ensure_ascii=False)
                record = await orchestrator.run_task(
                    SubagentTaskSpec(node.role, prompt, max_turns=node.max_turns), cancel_event=cancel,
                )
                child_id = record.run_id
                if span:
                    span.update_attributes({"child_id": child_id, "turns": record.turns})
                if record.status != "completed":
                    state.record(agent.session, node, record.status, error=record.error or record.status, child_id=child_id)
                    if span:
                        if record.status == "cancelled":
                            span.status = "cancelled"
                        elif record.status == "budget_exceeded":
                            span.mark_error(record.error or record.status, status="budget_exceeded")
                        else:
                            span.mark_error(record.error or record.status)
                    return
                output = record.summary
            if not isinstance(output, str) or len(output) > MAX_OUTPUT_CHARS:
                raise ValueError(f"Node output must be text up to {MAX_OUTPUT_CHARS} characters")
        except asyncio.CancelledError:
            state.record(agent.session, node, "cancelled", child_id=child_id)
            raise
        except Exception as exc:
            state.record(agent.session, node, "error", error=str(exc)[:1000], child_id=child_id)
            if span:
                span.mark_error(str(exc))
            return
        if cancel.is_set():
            state.record(agent.session, node, "cancelled", child_id=child_id)
            if span:
                span.status = "cancelled"
        else:
            state.record(agent.session, node, "completed", output=output, child_id=child_id)


async def execute_workflow(
    agent: AgentSession,
    proposal_id: str,
    *,
    orchestrator: SubagentOrchestrator,
    max_turns: int,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_concurrency: int = 3,
    transforms: Mapping[str, WorkflowTransform] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> WorkflowState:
    """Run ready nodes up to the host limit. Drain in-flight siblings before releasing the session."""
    if max_concurrency < 1:
        raise ValueError("Expected a positive workflow concurrency limit")
    operations = dict(transforms or {})
    async with agent.host_operation(cancel_event) as cancel:
        if agent.plan_mode:
            raise ValueError("Exit Plan Mode before running a workflow")
        state = WorkflowState.current(agent.session)
        if state is None or state.proposal_id != proposal_id:
            raise ValueError("Review the current workflow proposal before running it")
        nodes = state.definition.compile(orchestrator.role_registry, max_turns, max_nodes=max_nodes, transforms=operations)
        pending = {node.id: node for node in nodes if node.id not in state.outputs}
        active: dict[asyncio.Task[None], str] = {}
        failed = False
        async with asyncio.TaskGroup() as group:
            while pending or active:
                if not failed and not cancel.is_set():
                    for node in tuple(pending.values()):
                        if len(active) >= max_concurrency:
                            break
                        if all(key in state.outputs for key in dependencies(node)):
                            del pending[node.id]
                            task = group.create_task(_run_node(agent, state, node, orchestrator, operations, cancel))
                            active[task] = node.id
                if not active:
                    if cancel.is_set() and pending and not failed:
                        state.record(agent.session, next(iter(pending.values())), "cancelled")
                    break
                done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if active.pop(task) not in state.outputs:
                        failed = True
        return state
