"""Model-facing drafts and the host-only workflow runner."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from pydantic import TypeAdapter

from stratum.agent.hooks import BaseHarnessHook
from stratum.agent.multi_agent import RoleRegistry, SubagentEventSink, SubagentOrchestrator
from stratum.agent.runtime import AgentSession
from stratum.agent.types import AgentToolResult, is_read_only_tool
from stratum.workflow import (
    DEFAULT_MAX_NODES,
    PROPOSAL_TOOL,
    NodeId,
    WorkflowDefinition,
    WorkflowState,
    WorkflowTransform,
    execute_workflow,
)

from .base import BasePlugin, PluginAssemblyContext


class ProposeWorkflowTool:
    name = PROPOSAL_TOOL
    side_effect = "read_only"

    def __init__(self, plugin: WorkflowPlugin) -> None:
        self.plugin = plugin
        catalog = ", ".join(f"{role.role} (up to {role.default_max_turns} turns)" for role in plugin.roles.specs())
        operations = ", ".join(f"{key}: {spec.description}" for key, spec in plugin.transforms.items())
        self.description = (
            "Submit a workflow draft for host review. This never executes it. Use text for fixed input, "
            "join to concatenate dependencies in listed order, and react for isolated read-only tasks. "
            f"Available roles: {catalog or 'none'}. Total ReAct turn limit: {plugin.max_turns}. "
            f"Transform operations on ordered dependencies: {operations or 'none'}. "
            "After submitting, stop and wait for the user."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        schema = WorkflowDefinition.model_json_schema()
        variants = schema.pop("$defs")
        schema["properties"]["nodes"]["maxItems"] = self.plugin.max_nodes
        for variant in variants.values():
            if "depends_on" in variant["properties"]:
                variant["properties"]["depends_on"]["maxItems"] = self.plugin.max_nodes - 1
        variants["ReactNode"]["properties"]["role"]["enum"] = self.plugin.roles.tool_enum()
        if not self.plugin.roles.names():
            del variants["ReactNode"]
        if self.plugin.transforms:
            variants["TransformNode"]["properties"]["operation"]["enum"] = list(self.plugin.transforms)
        else:
            del variants["TransformNode"]
        schema["properties"]["nodes"]["items"] = {"anyOf": list(variants.values())}
        return schema

    async def execute(
        self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        try:
            definition = WorkflowDefinition.model_validate(args)
            nodes = definition.compile(
                self.plugin.roles, self.plugin.max_turns, max_nodes=self.plugin.max_nodes,
                transforms=self.plugin.transforms,
            )
        except ValueError as exc:
            return AgentToolResult.text(str(exc)[:1200], is_error=True)
        return AgentToolResult.text(
            f"Workflow proposed ({len(nodes)} nodes). Awaiting explicit host execution.",
            details={"workflow": definition.model_dump(mode="json")},
        )


class WorkflowHook(BaseHarnessHook):
    name = "workflow"

    def __init__(self, plugin: WorkflowPlugin) -> None:
        self.plugin = plugin

    def on_setup(self, session: AgentSession) -> None:
        session.register_tool(ProposeWorkflowTool(self.plugin))


class WorkflowPlugin(BasePlugin):
    """Install a proposal tool. ReAct roles and budgets are chosen by the host."""

    name = "workflow"

    def __init__(
        self, *, roles: RoleRegistry | None = None, max_turns: int = 24,
        max_nodes: int = DEFAULT_MAX_NODES, max_concurrency: int = 3,
        transforms: Mapping[str, WorkflowTransform] | None = None,
        event_sink: SubagentEventSink | None = None,
    ) -> None:
        if any(type(value) is not int or value < 1 for value in (max_nodes, max_concurrency, max_turns)):
            raise ValueError("Expected positive integer workflow limits")
        self.max_nodes = max_nodes
        self.max_concurrency = max_concurrency
        self.transforms = MappingProxyType(dict(transforms or {}))
        for operation in self.transforms:
            TypeAdapter(NodeId).validate_python(operation)
        self.roles = (roles or RoleRegistry.empty()).snapshot()
        if any(role.can_mutate_workspace for role in self.roles.specs()):
            raise ValueError("Workflow roles must be read-only")
        self.max_turns = max_turns
        self.event_sink = event_sink

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.add_hook(WorkflowHook(self))


async def run_workflow(
    session: AgentSession, proposal_id: str, *, cancel_event: asyncio.Event | None = None,
) -> WorkflowState:
    hook = session.hooks.get("workflow")
    if not isinstance(hook, WorkflowHook):
        raise ValueError("Workflow capability is not installed")
    context = session.runtime_context()
    tools = tuple(
        tool for tool in context.get_tools()
        if tool.name not in {PROPOSAL_TOOL, "session_recall"} and is_read_only_tool(tool)
    )
    restricted = replace(context, get_tools=lambda: tools)
    plugin = hook.plugin
    orchestrator = SubagentOrchestrator(
        restricted, role_registry=plugin.roles, event_sink=plugin.event_sink, max_concurrency=plugin.max_concurrency,
    )
    return await execute_workflow(
        session, proposal_id, orchestrator=orchestrator, max_turns=plugin.max_turns, cancel_event=cancel_event,
        max_nodes=plugin.max_nodes, max_concurrency=plugin.max_concurrency, transforms=plugin.transforms,
    )
