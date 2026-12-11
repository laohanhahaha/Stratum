"""Delegation tools exposing SubagentOrchestrator to the Coordinator agent."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, ClassVar, cast

from stratum.agent.hooks import BaseHarnessHook
from stratum.agent.multi_agent import (
    RoleRegistry,
    SubagentEventSink,
    SubagentOrchestrator,
    SubagentRole,
    SubagentRunRecord,
    SubagentTaskSpec,
)
from stratum.agent.runtime import AgentSession
from stratum.agent.types import AgentToolResult
from stratum.ai.types import ModelSpec

MULTI_AGENT_COORDINATOR_GUIDANCE = (
    "Multi-Agent Delegation Policy (REQUIRED):\n"
    "1. On turn 1, ALWAYS start by calling `delegate_parallel` with 2 read-only `explorer` subagents "
    "(e.g. one to locate the relevant implementation files/callers, one to inspect related tests/fixtures). "
    "Do NOT manually run grep/glob/read before delegating initial reconnaissance—isolating broad file "
    "exploration in subagents keeps your main prompt cache compact and clean.\n"
    "2. After receiving the explorers' structured findings, read only the exact target files you need to edit, "
    "implement the minimal fix, and run tests to verify.\n"
    "3. For complex multi-file changes, optionally call `delegate_task(role='reviewer')` to audit your diff."
)


def _format_record(rec: SubagentRunRecord) -> str:
    model_part = f" model={rec.model_key}" if rec.model_key else ""
    header = (
        f"[subagent:{rec.role} id={rec.run_id}{model_part} status={rec.status} "
        f"turns={rec.turns} tools={rec.tool_calls} tokens={rec.total_tokens} "
        f"cost=${rec.cost_usd:.5f} time={rec.duration_ms}ms]"
    )
    return f"{header}\n{rec.summary}"


def _parse_task_spec(raw: dict[str, Any], registry: RoleRegistry) -> SubagentTaskSpec:
    role_raw = str(raw.get("role", "")).strip()
    if role_raw not in registry:
        valid = ", ".join(sorted(registry.names()))
        raise ValueError(f"Invalid role '{role_raw}'. Must be one of: {valid}")
    task_raw = str(raw.get("task", "")).strip()
    if not task_raw:
        raise ValueError("'task' must be a non-empty string.")
    focus_raw = raw.get("focus_files")
    focus_files: tuple[str, ...] = ()
    if isinstance(focus_raw, list):
        focus_files = tuple(str(x).strip() for x in focus_raw if str(x).strip())
    max_turns_raw = raw.get("max_turns")
    max_turns = int(max_turns_raw) if isinstance(max_turns_raw, int) else None
    return SubagentTaskSpec(
        role=cast(SubagentRole, role_raw),
        task=task_raw,
        focus_files=focus_files,
        max_turns=max_turns,
    )


class DelegateTaskTool:
    name = "delegate_task"
    description = (
        "Delegate a self-contained subtask to an isolated subagent so exploratory noise does not pollute "
        "your main prompt cache. Roles: 'explorer' (read-only code/doc scout), 'reviewer' (read-only + bash "
        "verification), 'coder' (scoped edits under shared PolicyGuard and CheckpointManager)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "role": {
                "type": "string",
                "enum": ["explorer", "reviewer", "coder"],
                "description": "Subagent role with least-privilege tool allowlist.",
            },
            "task": {
                "type": "string",
                "description": "Clear, self-contained instructions and expected deliverable for the subagent.",
            },
            "focus_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of workspace-relative file paths to focus on.",
            },
            "max_turns": {
                "type": "integer",
                "description": "Optional turn budget cap (1-20).",
            },
        },
        "required": ["role", "task"],
    }

    def __init__(self, orchestrator: SubagentOrchestrator) -> None:
        self.orchestrator = orchestrator

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        try:
            spec = _parse_task_spec(args, self.orchestrator.role_registry)
            rec = await self.orchestrator.run_task(spec, cancel_event=cancel_event)
        except Exception as exc:
            return AgentToolResult.text(f"delegate_task failed: {exc}", is_error=True)

        return AgentToolResult.text(
            _format_record(rec),
            is_error=rec.status == "error",
            details={"run": rec.to_dict()},
        )


class DelegateParallelTool:
    name = "delegate_parallel"
    description = (
        "Fan out 2-4 independent subagent tasks concurrently in isolated contexts (e.g. parallel code "
        "scouting + independent verification). Read-only roles run concurrently; mutating 'coder' tasks "
        "automatically serialize file writes."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {"type": "string", "enum": ["explorer", "reviewer", "coder"]},
                        "task": {"type": "string"},
                        "focus_files": {"type": "array", "items": {"type": "string"}},
                        "max_turns": {"type": "integer"},
                    },
                    "required": ["role", "task"],
                },
                "description": "List of independent subtasks to execute concurrently.",
            }
        },
        "required": ["tasks"],
    }

    def __init__(self, orchestrator: SubagentOrchestrator) -> None:
        self.orchestrator = orchestrator

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        raw_tasks = args.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            return AgentToolResult.text("delegate_parallel requires a non-empty 'tasks' array.", is_error=True)

        try:
            specs = [
                _parse_task_spec(item, self.orchestrator.role_registry)
                for item in raw_tasks
                if isinstance(item, dict)
            ]
            if len(specs) != len(raw_tasks):
                raise ValueError("Every item in 'tasks' must be an object with 'role' and 'task'.")
            records = await self.orchestrator.run_parallel(specs, cancel_event=cancel_event)
        except Exception as exc:
            return AgentToolResult.text(f"delegate_parallel failed: {exc}", is_error=True)

        blocks = [_format_record(r) for r in records]
        total_tok = sum(r.total_tokens for r in records)
        total_cost = sum(r.cost_usd for r in records)
        header = (
            f"Completed {len(records)} parallel subagent task(s) "
            f"(aggregate tokens={total_tok}, cost=${total_cost:.5f}):"
        )
        all_failed = all(r.status == "error" for r in records)
        return AgentToolResult.text(
            header + "\n\n" + "\n\n".join(blocks),
            is_error=all_failed,
            details={"runs": [r.to_dict() for r in records]},
        )


class MultiAgentHook(BaseHarnessHook):
    """Pluggable Subagent-as-Tool hook: attaches delegation tools and static guidance via on_setup."""

    name = "multi_agent"
    priority = 40

    def __init__(
        self,
        *,
        max_concurrency: int = 3,
        event_sink: SubagentEventSink | None = None,
        model_override: ModelSpec | None = None,
        role_models: Mapping[SubagentRole, ModelSpec] | None = None,
        auto_heterogeneous_routing: bool = False,
        role_registry: RoleRegistry | None = None,
        inject_guidance: bool = True,
    ) -> None:
        self.max_concurrency = max_concurrency
        self.event_sink = event_sink
        self.model_override = model_override
        self.role_models = role_models
        self.auto_heterogeneous_routing = auto_heterogeneous_routing
        self.role_registry = role_registry
        self.inject_guidance = inject_guidance
        self.orchestrator: SubagentOrchestrator | None = None

    def on_setup(self, session: AgentSession) -> None:
        orchestrator = SubagentOrchestrator(
            session.runtime_context(),
            max_concurrency=self.max_concurrency,
            event_sink=self.event_sink,
            model_override=self.model_override,
            role_models=self.role_models,
            auto_heterogeneous_routing=self.auto_heterogeneous_routing,
            role_registry=self.role_registry,
        )
        self.orchestrator = orchestrator
        existing = {t.name for t in session.tools}
        for tool in (DelegateTaskTool(orchestrator), DelegateParallelTool(orchestrator)):
            if tool.name not in existing:
                session.tools.append(tool)
        if self.inject_guidance:
            session.append_static_guidance(MULTI_AGENT_COORDINATOR_GUIDANCE)


def attach_multi_agent(
    agent: AgentSession,
    *,
    max_concurrency: int = 3,
    event_sink: SubagentEventSink | None = None,
    model_override: ModelSpec | None = None,
    role_models: Mapping[SubagentRole, ModelSpec] | None = None,
    auto_heterogeneous_routing: bool = False,
    role_registry: RoleRegistry | None = None,
    inject_guidance: bool = True,
) -> SubagentOrchestrator:
    """Attach a pluggable MultiAgentHook and return its SubagentOrchestrator."""
    hook = MultiAgentHook(
        max_concurrency=max_concurrency,
        event_sink=event_sink,
        model_override=model_override,
        role_models=role_models,
        auto_heterogeneous_routing=auto_heterogeneous_routing,
        role_registry=role_registry,
        inject_guidance=inject_guidance,
    )
    agent.add_hook(hook)
    assert hook.orchestrator is not None
    return hook.orchestrator
