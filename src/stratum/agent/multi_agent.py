"""Domain-agnostic Kernel multi-agent orchestration: context-isolated subagents with least-privilege RoleRegistry."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from stratum.ai.pricing import MODEL_CATALOG
from stratum.ai.types import AssistantMessage, ModelSpec, ToolResultMessage
from stratum.context.policies import ContextContributor, SummaryPolicy
from stratum.session.entries import MessageEntry
from stratum.session.store import SessionManager

from .budget import BudgetConfig
from .hooks import HarnessHook
from .jobs import Job, JobContext
from .runtime import AgentSession, RuntimeContext
from .types import (
    AgentTool,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionMode,
    ToolExecutionStartEvent,
    TurnEndEvent,
    is_read_only_tool,
)

SubagentRole = str
SubagentStatus = Literal["completed", "error", "budget_exceeded", "cancelled"]
SubagentEventSink = Callable[[dict[str, Any]], Awaitable[None] | None]
ChildHooksFactory = Callable[["AgentRoleSpec"], Sequence[HarnessHook]]
RoleHooksFactory = Callable[[RuntimeContext, str | None], Sequence[HarnessHook]]
RoleContributorsFactory = Callable[[RuntimeContext], Sequence[ContextContributor]]

DELEGATION_TOOL_NAMES: frozenset[str] = frozenset({"delegate_task", "delegate_parallel", "background_job"})

# Default cost-optimized sibling models for read-only scouting/verification roles
# when heterogeneous routing is enabled (same provider -> no extra API key required).
DEFAULT_SCOUT_MODEL_MAP: dict[str, str] = {
    "anthropic/claude-sonnet-4-5": "anthropic/claude-haiku-4-5",
    "openai/gpt-4.1": "openai/gpt-4.1-mini",
    "openai/gpt-4o": "openai/gpt-4.1-mini",
    "google/gemini-2.5-pro": "google/gemini-2.5-flash",
    "deepseek/deepseek-reasoner": "deepseek/deepseek-chat",
    "deepseek/deepseek-v4-pro": "deepseek/deepseek-flash",
}

_TARGET_ARG_KEYS: tuple[str, ...] = ("path", "node_id", "document_id", "target", "id")


@runtime_checkable
class _SessionBoundTool(Protocol):
    def bind_child_session(self, session: SessionManager) -> AgentTool: ...


def default_scout_model_for(parent_model: ModelSpec) -> ModelSpec:
    """Resolve a cheaper, faster same-provider scout model for read-only subagent roles."""
    target_key = DEFAULT_SCOUT_MODEL_MAP.get(parent_model.key)
    if target_key and target_key in MODEL_CATALOG:
        return MODEL_CATALOG[target_key]
    return parent_model


@dataclass(frozen=True, slots=True)
class AgentRoleSpec:
    """Declarative subagent role contract: prompt, least-privilege tool allowlist, turn cap, and hooks."""

    role: SubagentRole
    description: str
    system_prompt: str
    allowed_tools: frozenset[str] = frozenset()
    default_max_turns: int = 8
    can_mutate_workspace: bool = False
    tool_execution_mode: ToolExecutionMode = "parallel"
    hooks_factory: RoleHooksFactory | None = None
    context_contributors_factory: RoleContributorsFactory | None = None
    summary_policy: SummaryPolicy | None = None


@dataclass(frozen=True, slots=True)
class SubagentTaskSpec:
    role: SubagentRole
    task: str
    focus_files: tuple[str, ...] = ()
    max_turns: int | None = None
    resume_id: str | None = None


@dataclass(frozen=True, slots=True)
class SubagentRunRecord:
    run_id: str
    role: SubagentRole
    task: str
    focus_files: tuple[str, ...]
    status: SubagentStatus
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    total_tokens: int
    cost_usd: float
    duration_ms: int
    summary: str
    error: str | None = None
    model_key: str = ""
    partial_fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "role": self.role,
            "task": self.task,
            "focus_files": list(self.focus_files),
            "status": self.status,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "duration_ms": self.duration_ms,
            "summary": self.summary,
            "error": self.error,
            "model_key": self.model_key,
            "partial_fallback_used": self.partial_fallback_used,
        }


class RoleRegistry:
    """Domain-agnostic registry of subagent role contracts used to drive schemas and child assembly."""

    def __init__(self, specs: Mapping[str, AgentRoleSpec] | None = None) -> None:
        self._specs: dict[str, AgentRoleSpec] = dict(specs) if specs is not None else {}
        self._frozen = False

    @classmethod
    def empty(cls) -> RoleRegistry:
        return cls({})

    @classmethod
    def from_specs(cls, specs: Sequence[AgentRoleSpec]) -> RoleRegistry:
        return cls({spec.role: spec for spec in specs})

    def copy(self) -> RoleRegistry:
        """Return an editable configuration, including when copied from a running session."""
        return RoleRegistry(self._specs)

    def snapshot(self) -> RoleRegistry:
        """Pin the role contracts used by a single orchestrator and its delegation tools."""
        snapshot = self.copy()
        snapshot._frozen = True
        return snapshot

    def _check_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("The active role registry is frozen. Edit a copy and reassemble the agent.")

    def register(self, spec: AgentRoleSpec) -> None:
        self._check_mutable()
        self._specs[spec.role] = spec

    def unregister(self, role: str) -> bool:
        self._check_mutable()
        return self._specs.pop(role, None) is not None

    def get(self, role: str) -> AgentRoleSpec | None:
        return self._specs.get(role)

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def specs(self) -> tuple[AgentRoleSpec, ...]:
        return tuple(self._specs.values())

    def tool_enum(self) -> list[str]:
        return list(self._specs.keys())

    def render_directory(self) -> str:
        if not self._specs:
            return "Available subagent roles: (none registered)"
        lines = ["Available subagent roles:"]
        for spec in self._specs.values():
            mode = "mutating" if spec.can_mutate_workspace else "read-only"
            lines.append(f"- {spec.role} ({mode}): {spec.description}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, role: object) -> bool:
        return isinstance(role, str) and role in self._specs


class SubagentOrchestrator:
    """
    Spawns and coordinates context-isolated subagents via a narrow RuntimeContext facade.

    Key Kernel guarantees:
    1. Context isolation: each subagent runs in an isolated SessionManager so exploratory
       tool noise never pollutes the Coordinator's prompt cache.
    2. Least privilege: tool allowlists are physically enforced per role via RoleRegistry.
    3. Recursion guard: child sessions never receive delegation tools.
    4. Write serialization: read-only roles fan out concurrently up to `max_concurrency`, while
       mutating roles acquire a write lock and receive parent-anchored child hooks.
    5. Foreground children share the caller's cancellation event. Background children use
       the job manager's signal. Both record usage in RuntimeContext.usage_ledger.
    """

    def __init__(
        self,
        parent_or_ctx: AgentSession | RuntimeContext,
        *,
        max_concurrency: int = 3,
        max_parallel_tasks: int = 4,
        max_summary_chars: int = 3_500,
        default_wall_time_sec: float = 180.0,
        event_sink: SubagentEventSink | None = None,
        model_override: ModelSpec | None = None,
        role_models: Mapping[SubagentRole, ModelSpec] | None = None,
        auto_heterogeneous_routing: bool = False,
        role_registry: RoleRegistry | None = None,
        child_hooks_factory: ChildHooksFactory | None = None,
    ) -> None:
        inherited_registry: RoleRegistry | None = None
        if isinstance(parent_or_ctx, RuntimeContext):
            self._ctx = parent_or_ctx
        else:
            self._ctx = parent_or_ctx.runtime_context()
            active = parent_or_ctx.active_role_registry()
            if isinstance(active, RoleRegistry):
                inherited_registry = active
        registry = role_registry if role_registry is not None else inherited_registry
        self._role_registry = (registry if registry is not None else RoleRegistry.empty()).snapshot()
        self.max_concurrency = max(1, max_concurrency)
        self.max_parallel_tasks = max(1, max_parallel_tasks)
        self.max_summary_chars = max(500, max_summary_chars)
        self.default_wall_time_sec = default_wall_time_sec
        self.event_sink = event_sink
        self.model_override = model_override
        self.role_models: dict[SubagentRole, ModelSpec] = dict(role_models) if role_models else {}
        self.auto_heterogeneous_routing = auto_heterogeneous_routing
        self.child_hooks_factory = child_hooks_factory
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._write_lock = asyncio.Lock()
        self.records: list[SubagentRunRecord] = []
        self._active_children: set[str] = set()
        saved_children = dict(self._ctx.children or {})
        if self._ctx.jobs:
            saved_children.update(self._ctx.jobs.child_records())
        for child in saved_children.values():
            if "record" in child:
                data = dict(child["record"])
                data["focus_files"] = tuple(data["focus_files"])
                self.records.append(SubagentRunRecord(**data))

    @property
    def role_registry(self) -> RoleRegistry:
        return self._role_registry

    def resolve_model_for_role(self, role: SubagentRole) -> ModelSpec:
        """
        Choose the model for a subagent role:
        1. Explicit per-role `role_models[role]`
        2. Global `model_override`
        3. Automatic heterogeneous routing (read-only scout roles -> cheaper fast sibling model)
        4. Parent Coordinator model
        """
        if role in self.role_models:
            return self.role_models[role]
        if self.model_override is not None:
            return self.model_override
        spec = self.role_registry.get(role)
        if self.auto_heterogeneous_routing and spec is not None and not spec.can_mutate_workspace:
            return default_scout_model_for(self._ctx.model)
        return self._ctx.model

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self.event_sink is None:
            return
        res = self.event_sink(payload)
        if inspect.isawaitable(res):
            await res

    def _select_tools(self, spec: AgentRoleSpec) -> list[AgentTool]:
        """Filter parent's tools to the role allowlist and strip all delegation tools (recursion guard)."""
        selected: list[AgentTool] = []
        for tool in self._ctx.get_tools():
            if tool.name in DELEGATION_TOOL_NAMES:
                continue
            if tool.name in spec.allowed_tools:
                selected.append(tool)
        return selected

    def _build_child_prompt(self, task_spec: SubagentTaskSpec) -> str:
        if not task_spec.focus_files:
            return task_spec.task
        targets_text = "\n".join(f"- {p}" for p in task_spec.focus_files)
        return f"{task_spec.task}\n\nFocus targets:\n{targets_text}"

    def _truncate_summary(self, text: str) -> str:
        cleaned = text.strip()
        if len(cleaned) <= self.max_summary_chars:
            return cleaned
        return cleaned[: self.max_summary_chars] + "\n...[truncated by SubagentOrchestrator to protect parent context]"

    def _extract_partial_findings(
        self,
        child_session: SessionManager,
        *,
        status: SubagentStatus,
        error_msg: str | None,
    ) -> str:
        """
        Graceful failure fallback: when a subagent hits budget_exceeded/error/cancelled before
        emitting a final summary, harvest concrete target identifiers and tool findings from its
        session so the Coordinator does not lose exploratory work.
        """
        branch = child_session.get_branch()
        inspected_targets: list[str] = []
        tool_highlights: list[str] = []
        seen_targets: set[str] = set()

        for entry in branch:
            if not isinstance(entry, MessageEntry):
                continue
            msg = entry.message
            if isinstance(msg, AssistantMessage):
                for tc in msg.tool_calls:
                    for key in _TARGET_ARG_KEYS:
                        raw_val = tc.arguments.get(key)
                        if isinstance(raw_val, str) and raw_val.strip() and raw_val.strip() not in seen_targets:
                            seen_targets.add(raw_val.strip())
                            inspected_targets.append(raw_val.strip())
                            break
            elif isinstance(msg, ToolResultMessage):
                snippet = " ".join(msg.text.strip().split())
                if snippet:
                    tag = "ERR" if msg.is_error else "OK"
                    tool_highlights.append(f"- [{msg.tool_name}:{tag}] {snippet[:180]}")

        lines = [
            f"[PARTIAL FALLBACK: subagent stopped with status={status}"
            + (f" ({error_msg})" if error_msg else "")
            + "; recovered clues for Coordinator]"
        ]
        if inspected_targets:
            lines.append("Inspected targets: " + ", ".join(inspected_targets[:12]))
        if tool_highlights:
            lines.append("Recent tool findings:")
            lines.extend(tool_highlights[-6:])
        if not inspected_targets and not tool_highlights:
            lines.append(error_msg or "(no tool findings captured before termination)")
        return "\n".join(lines)

    async def submit_background(self, task_spec: SubagentTaskSpec) -> Job:
        jobs = self._ctx.jobs
        if jobs is None:
            raise RuntimeError("Background delegation requires a session job manager")
        if self._ctx.has_spend_limit and self._ctx.has_spend_limit():
            raise ValueError("Use execution=wait when a parent token or cost budget requires synchronous accounting")
        spec = self.role_registry.get(task_spec.role)
        if not spec or spec.can_mutate_workspace or task_spec.resume_id or not task_spec.task.strip():
            raise ValueError("Background delegation requires a new task and a read-only role")
        tools = tuple(tool for tool in self._select_tools(spec) if is_read_only_tool(tool))
        run_id = f"sub_{uuid.uuid4().hex[:8]}"
        anchor = self._ctx.get_leaf_id()
        metadata = {"run_id": run_id, "role": spec.role, "task": task_spec.task, "anchor": anchor}

        async def execute(payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
            def save_child(key: str, **values: Any) -> None:
                jobs.save_child(context.id, {"run_id": key, **values})

            isolated = replace(
                self._ctx, get_leaf_id=lambda: anchor, get_tools=lambda: tools,
                children=None, save_child=save_child, jobs=None,
            )
            record = await self._run_child(run_id, spec, task_spec, context.cancel_event, isolated=isolated)
            return record.to_dict()

        return jobs.start_child(execute, metadata, self.default_wall_time_sec)

    async def run_task(
        self,
        task_spec: SubagentTaskSpec,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> SubagentRunRecord:
        spec = self.role_registry.get(task_spec.role)
        if spec is None:
            valid = ", ".join(self.role_registry.names()) or "(none)"
            raise ValueError(f"Unknown subagent role '{task_spec.role}'. Choose from: {valid}")
        run_id = task_spec.resume_id or f"sub_{uuid.uuid4().hex[:8]}"
        if task_spec.resume_id:
            saved = (self._ctx.children or {}).get(run_id)
            if (
                not saved
                or not re.fullmatch(r"sub_[a-f0-9]{8}", run_id)
                or saved["role"] != spec.role
                or saved["status"] not in ("running", "cancelled", "error")
                or run_id in self._active_children
            ):
                raise ValueError("Unknown, busy or non-resumable child task.")
            if self._ctx.child_directory is None:
                raise ValueError("Child recovery requires a persistent session.")
            if saved.get("anchor") and self._ctx.on_active_branch and not self._ctx.on_active_branch(saved["anchor"]):
                raise ValueError("Cannot resume a child from a different branch.")
        self._active_children.add(run_id)
        try:
            return await self._run_child(run_id, spec, task_spec, cancel_event)
        finally:
            self._active_children.discard(run_id)

    async def _run_child(
        self,
        run_id: str,
        spec: AgentRoleSpec,
        task_spec: SubagentTaskSpec,
        cancel_event: asyncio.Event | None,
        *, isolated: RuntimeContext | None = None,
    ) -> SubagentRunRecord:
        t0 = time.monotonic()

        await self._emit(
            {
                "type": "subagent_start",
                "run_id": run_id,
                "role": spec.role,
                "task": task_spec.task,
                "focus_files": list(task_spec.focus_files),
            }
        )

        # Acquire concurrency semaphore; mutating roles additionally serialize side effects
        async with self._semaphore:
            if spec.can_mutate_workspace:
                async with self._write_lock:
                    record = await self._execute_isolated(run_id, spec, task_spec, t0, cancel_event)
            else:
                record = await self._execute_isolated(run_id, spec, task_spec, t0, cancel_event, isolated=isolated)

        self.records = [existing for existing in self.records if existing.run_id != run_id]
        self.records.append(record)
        await self._emit({"type": "subagent_end", **record.to_dict()})
        return record

    async def run_parallel(
        self,
        tasks: Sequence[SubagentTaskSpec],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[SubagentRunRecord]:
        if not tasks:
            return []
        if len(tasks) > self.max_parallel_tasks:
            raise ValueError(
                f"Requested {len(tasks)} parallel subagents, exceeding max_parallel_tasks={self.max_parallel_tasks}."
            )
        coros = [self.run_task(t, cancel_event=cancel_event) for t in tasks]
        results = await asyncio.gather(*coros)
        return list(results)

    def _build_child_hooks(
        self,
        spec: AgentRoleSpec,
        parent_anchor_id: str | None,
        context: RuntimeContext,
    ) -> list[HarnessHook]:
        """Compose child hooks from explicit orchestrator factory, role spec, and parent session plugins."""
        child_hooks: list[HarnessHook] = []
        seen: set[str] = set()

        def _append_unique(hooks: Sequence[HarnessHook]) -> None:
            for hook in hooks:
                if hook.name not in seen:
                    child_hooks.append(hook)
                    seen.add(hook.name)

        if self.child_hooks_factory is not None:
            _append_unique(self.child_hooks_factory(spec))
        if spec.hooks_factory is not None:
            _append_unique(spec.hooks_factory(context, parent_anchor_id))
        if context.build_child_hooks is not None:
            _append_unique(context.build_child_hooks(spec, parent_anchor_id))
        return child_hooks

    async def _execute_isolated(
        self,
        run_id: str,
        spec: AgentRoleSpec,
        task_spec: SubagentTaskSpec,
        start_monotonic: float,
        cancel_event: asyncio.Event | None,
        *, isolated: RuntimeContext | None = None,
    ) -> SubagentRunRecord:
        context = isolated or self._ctx
        child_model = self.resolve_model_for_role(spec.role)
        if cancel_event is not None and cancel_event.is_set():
            return SubagentRunRecord(
                run_id=run_id,
                role=spec.role,
                task=task_spec.task,
                focus_files=task_spec.focus_files,
                status="cancelled",
                turns=0,
                tool_calls=0,
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                duration_ms=int((time.monotonic() - start_monotonic) * 1000),
                summary="Cancelled before subagent started.",
                model_key=child_model.key,
            )

        max_turns = max(1, min(task_spec.max_turns or spec.default_max_turns, 20))
        directory = self._ctx.child_directory
        if directory:
            path = directory / f"{run_id}.jsonl"
            if directory.resolve() != directory.absolute() or path.is_symlink():
                raise ValueError("Invalid child session path.")
            child_session_mgr = SessionManager.open(path) if task_spec.resume_id else SessionManager.create(str(self._ctx.cwd), path)
            if Path(child_session_mgr.header.cwd).resolve() != self._ctx.cwd.resolve():
                raise ValueError("Child task belongs to another workspace.")
        else:
            child_session_mgr = SessionManager.in_memory(cwd=str(self._ctx.cwd))
        child_tools = self._select_tools(spec) if not isolated else [
            tool.bind_child_session(child_session_mgr) if isinstance(tool, _SessionBoundTool) else tool
            for tool in isolated.get_tools()
        ]
        parent_anchor_id = context.get_leaf_id()
        previous = (context.children or {}).get(run_id, {})
        metadata = {"anchor": previous.get("anchor", parent_anchor_id), "role": spec.role, "task": previous.get("task", task_spec.task)}
        if context.save_child:
            context.save_child(run_id, **metadata, status="running", usage=previous.get("usage"))
        child_hooks = self._build_child_hooks(spec, parent_anchor_id, context)
        child_contributors = (
            tuple(spec.context_contributors_factory(context))
            if spec.context_contributors_factory is not None
            else ()
        )

        trace = self._ctx.trace
        sub_cm = (
            trace.span(
                "subagent",
                "multi_agent",
                spec.role,
                attributes={
                    "run_id": run_id,
                    "role": spec.role,
                    "model": child_model.key,
                    "max_turns": max_turns,
                    "focus_files": list(task_spec.focus_files),
                    "task": task_spec.task[:240],
                },
            )
            if trace is not None
            else nullcontext(None)
        )

        with sub_cm as sub_span:
            child_agent = AgentSession(
                model=child_model,
                session=child_session_mgr,
                tools=child_tools,
                system_prompt=spec.system_prompt,
                registry=self._ctx.registry,
                api_key=self._ctx.api_key,
                cache_retention=self._ctx.cache_retention,
                thinking_level=self._ctx.thinking_level,
                tool_execution_mode=spec.tool_execution_mode,
                max_turns=max_turns,
                budget_config=BudgetConfig(
                    max_turns=max_turns,
                    max_wall_time_sec=self.default_wall_time_sec,
                    max_consecutive_identical_errors=3,
                ),
                retry_config=self._ctx.retry_config,
                fallback_models=self._ctx.fallback_models,
                policy_guard=self._ctx.policy_guard,
                approval_callback=self._ctx.approval_callback,
                checkpoint_manager=None,  # Parent-anchored hooks supplied via child_hooks
                skill_registry=self._ctx.skill_registry,
                summary_policy=spec.summary_policy or self._ctx.summary_policy,
                context_contributors=child_contributors,
                hooks=child_hooks,
                trace=trace,
            )
            if isolated and any(not is_read_only_tool(tool) or tool.name not in spec.allowed_tools
                                or tool.name in DELEGATION_TOOL_NAMES for tool in child_agent.tools):
                await child_agent.aclose()
                raise ValueError("Background child hooks may only install allowed read-only tools")

            turns = 0
            tool_calls = 0
            status: SubagentStatus = "completed"
            error_msg: str | None = None
            last_assistant_text = ""

            try:
                if task_spec.resume_id:
                    stream = child_agent.resume(self._build_child_prompt(task_spec), cancel_event=cancel_event)
                else:
                    stream = child_agent.prompt(self._build_child_prompt(task_spec), cancel_event=cancel_event)
                async for ev in stream:
                    if isinstance(ev, ToolExecutionStartEvent):
                        tool_calls += 1
                        await self._emit(
                            {
                                "type": "subagent_tool",
                                "run_id": run_id,
                                "role": spec.role,
                                "tool_name": ev.tool_call.name,
                                "status": "running",
                            }
                        )
                    elif isinstance(ev, ToolExecutionEndEvent):
                        await self._emit(
                            {
                                "type": "subagent_tool",
                                "run_id": run_id,
                                "role": spec.role,
                                "tool_name": ev.tool_call.name,
                                "status": "error" if ev.result.is_error else "ok",
                            }
                        )
                    elif isinstance(ev, TurnEndEvent):
                        turns += 1
                        if ev.assistant_message.text.strip():
                            last_assistant_text = ev.assistant_message.text.strip()
                        if ev.assistant_message.stop_reason == "aborted":
                            status = "cancelled"
                        elif ev.assistant_message.stop_reason == "error":
                            status = "error"
                            error_msg = ev.assistant_message.error_message
                    elif isinstance(ev, BudgetExceededEvent):
                        status = "budget_exceeded"
                        error_msg = f"{ev.reason}: {ev.detail}"
                await stream.result()
            except asyncio.CancelledError:
                await child_agent.aclose()
                usage = child_agent.cumulative_usage()
                self._ctx.usage_ledger.record(f"subagent:{spec.role}", usage, key=run_id)
                if context.save_child:
                    context.save_child(run_id, **metadata, status="cancelled", usage=usage.to_dict())
                raise
            except Exception as exc:
                status = "error"
                error_msg = str(exc)
            finally:
                await child_agent.aclose()

            if cancel_event is not None and cancel_event.is_set() and status == "completed":
                status = "cancelled"

            usage = child_agent.cumulative_usage()
            self._ctx.usage_ledger.record(f"subagent:{spec.role}", usage, key=run_id)
            duration_ms = int((time.monotonic() - start_monotonic) * 1000)
            partial_fallback_used = False
            if status != "completed":
                recovered = self._extract_partial_findings(
                    child_session_mgr,
                    status=status,
                    error_msg=error_msg,
                )
                if last_assistant_text:
                    summary_body = f"{recovered}\nLast assistant note: {last_assistant_text[:400]}"
                else:
                    summary_body = recovered
                partial_fallback_used = True
            elif last_assistant_text:
                summary_body = last_assistant_text
            else:
                summary_body = error_msg or "(subagent produced no text output)"

            if sub_span is not None:
                sub_span.update_attributes(
                    {
                        "status": status,
                        "turns": turns,
                        "tool_calls": tool_calls,
                        "total_tokens": usage.total_tokens,
                        "cost_usd": round(usage.cost.total, 6),
                        "partial_fallback_used": partial_fallback_used,
                    }
                )
                if status == "error":
                    sub_span.mark_error(error_msg or "Subagent failed")
                elif status == "budget_exceeded":
                    sub_span.mark_error(error_msg or "Subagent budget exceeded", status="budget_exceeded")
                elif status == "cancelled":
                    sub_span.status = "cancelled"

        record = SubagentRunRecord(
            run_id=run_id,
            role=spec.role,
            task=task_spec.task,
            focus_files=task_spec.focus_files,
            status=status,
            turns=turns,
            tool_calls=tool_calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost.total,
            duration_ms=duration_ms,
            summary=self._truncate_summary(summary_body),
            error=error_msg,
            model_key=child_model.key,
            partial_fallback_used=partial_fallback_used,
        )
        if context.save_child:
            context.save_child(run_id, **metadata, status=status, record=record.to_dict(), usage=usage.to_dict())
        return record

    def totals(self) -> dict[str, Any]:
        by_role: dict[str, dict[str, Any]] = {}
        for r in self.records:
            bucket = by_role.setdefault(
                r.role,
                {"runs": 0, "tokens": 0, "cost_usd": 0.0, "models": set()},
            )
            bucket["runs"] += 1
            bucket["tokens"] += r.total_tokens
            bucket["cost_usd"] += r.cost_usd
            if r.model_key:
                bucket["models"].add(r.model_key)
        serialized_roles = {
            role: {
                "runs": b["runs"],
                "tokens": b["tokens"],
                "cost_usd": b["cost_usd"],
                "models": sorted(b["models"]),
            }
            for role, b in by_role.items()
        }
        return {
            "runs": len(self.records),
            "total_tokens": sum(r.total_tokens for r in self.records),
            "total_cost_usd": sum(r.cost_usd for r in self.records),
            "total_tool_calls": sum(r.tool_calls for r in self.records),
            "by_role": serialized_roles,
        }
