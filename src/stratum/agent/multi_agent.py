"""Domain-agnostic Kernel multi-agent orchestration: context-isolated subagents with least-privilege RoleRegistry."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from stratum.ai.pricing import MODEL_CATALOG
from stratum.ai.types import AssistantMessage, ModelSpec, TextDeltaEvent, ToolResultMessage
from stratum.context.policies import ContextContributor, SummaryPolicy
from stratum.session.entries import MessageEntry
from stratum.session.store import SessionManager

from .budget import BudgetConfig
from .child_channel import (
    ChannelMessage,
    ChildLifecycleState,
    ParentChildChannel,
    ReportParentTool,
)
from .hooks import HarnessHook
from .jobs import Job, JobContext
from .runtime import AgentSession, RuntimeContext
from .supervisor import ProgressTracker, SupervisedOutcome, SupervisionConfig, TaskSupervisor
from .types import (
    AgentTool,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionMode,
    ToolExecutionStartEvent,
    TurnEndEvent,
    is_read_only_tool,
)

SubagentRole = str
SubagentStatus = Literal[
    "completed", "error", "budget_exceeded", "cancelled", "timed_out", "stalled", "unknown"
]
SubagentEventSink = Callable[[dict[str, Any]], Awaitable[None] | None]
ChildHooksFactory = Callable[["AgentRoleSpec"], Sequence[HarnessHook]]
RoleHooksFactory = Callable[[RuntimeContext, str | None], Sequence[HarnessHook]]
RoleContributorsFactory = Callable[[RuntimeContext], Sequence[ContextContributor]]

DELEGATION_TOOL_NAMES: frozenset[str] = frozenset({"delegate_task", "delegate_parallel", "background_job"})
_FORBIDDEN_CHILD_TOOL_NAMES: frozenset[str] = DELEGATION_TOOL_NAMES | {
    "search_capabilities",
    "invoke_capability",
    "report_parent",
}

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
    outcome_unknown: bool = False
    reconciliation_id: str | None = None
    reconciliation_ids: tuple[str, ...] = ()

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
            "outcome_unknown": self.outcome_unknown,
            "reconciliation_id": self.reconciliation_id,
            "reconciliation_ids": list(self.reconciliation_ids),
        }


@dataclass(frozen=True, slots=True)
class ChildStatusSnapshot:
    """Immutable runtime status snapshot for a persistent or managed child subagent."""

    agent_id: str
    role: SubagentRole
    state: ChildLifecycleState
    task_id: str | None = None
    job_id: str | None = None
    persistent: bool = True
    turns: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    last_heartbeat_at: float = 0.0
    last_progress_at: float = 0.0
    waiting_for_parent: bool = False
    pending_question: str | None = None
    pending_message_id: str | None = None
    error: str | None = None
    last_summary: str = ""
    outcome_unknown: bool = False
    reconciliation_id: str | None = None
    reconciliation_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "state": self.state,
            "task_id": self.task_id,
            "job_id": self.job_id,
            "persistent": self.persistent,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "last_heartbeat_at": self.last_heartbeat_at,
            "last_progress_at": self.last_progress_at,
            "waiting_for_parent": self.waiting_for_parent,
            "pending_question": self.pending_question,
            "pending_message_id": self.pending_message_id,
            "error": self.error,
            "last_summary": self.last_summary,
            "outcome_unknown": self.outcome_unknown,
            "reconciliation_id": self.reconciliation_id,
            "reconciliation_ids": list(self.reconciliation_ids),
        }


@dataclass(slots=True)
class _PersistentChild:
    agent_id: str
    role: SubagentRole
    spec: AgentRoleSpec
    branch_anchor: str | None
    session_mgr: SessionManager
    agent: AgentSession
    report_tool: ReportParentTool
    current_task_id: str | None = None
    current_job_id: str | None = None
    active_task: asyncio.Task[SubagentRunRecord] | None = None
    cancel_event: asyncio.Event | None = None
    last_record: SubagentRunRecord | None = None
    close_when_stopped: bool = False
    task_lock: asyncio.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.task_lock is None:
            self.task_lock = asyncio.Lock()


def _track_tool(
    tracker: ProgressTracker, agent: AgentSession, event: ToolExecutionStartEvent | ToolExecutionEndEvent,
) -> None:
    call = event.tool_call
    if isinstance(event, ToolExecutionStartEvent):
        tracker.progress(f"tool_start:{call.name}")
        tool = agent.get_tool(call.name)
        if tool and not is_read_only_tool(tool):
            tracker.pending_writes[call.id] = f"rec_{call.id}"
        return
    tracker.progress(f"tool_end:{call.name}")
    tracker.pending_writes.pop(call.id, None)
    details = event.result.details
    if details.get("outcome_unknown"):
        tracker.uncertain_writes.append(str(details.get("reconciliation_id") or f"rec_{call.id}"))
    if call.name == "report_parent" and details.get("timed_out"):
        tracker.parent_reply_timed_out = True


def _terminal_status(outcome: SupervisedOutcome, status: SubagentStatus) -> SubagentStatus:
    if outcome.outcome_unknown:
        return "unknown"
    if outcome.state in ("timed_out", "stalled", "cancelled", "unknown"):
        return outcome.state
    return status if outcome.state == "completed" else "error"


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
        auto_wake_on_child_done: bool = False,
        max_auto_wakes: int = 3,
        max_channel_queue: int = 64,
        clock: Callable[[], float] = time.monotonic,
        supervision: SupervisionConfig | None = None,
        default_blocked_timeout_sec: float | None = None,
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
        self.auto_wake_on_child_done = auto_wake_on_child_done
        self.max_auto_wakes = max(0, max_auto_wakes)
        self.supervision = supervision or SupervisionConfig(clock=clock)
        if self.supervision.task_timeout_sec is None:
            self.supervision = replace(self.supervision, task_timeout_sec=default_wall_time_sec)
        self._supervisor = TaskSupervisor(self.supervision, on_reconcile=self._on_reconcile)
        self.default_blocked_timeout_sec = default_blocked_timeout_sec
        self._clock = self.supervision.clock
        self._auto_wake_count = 0
        self._woken_message_ids: set[str] = set()
        self._waking = False
        self._actively_awaited_children: set[str] = set()
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._write_lock = asyncio.Lock()
        self.records: list[SubagentRunRecord] = []
        self._active_children: set[str] = set()
        self._persistent_children: dict[str, _PersistentChild] = {}
        self._parent_session_id = self._ctx.parent_session_id or f"parent_{uuid.uuid4().hex[:8]}"
        channel_path = self._ctx.child_directory / "channel.json" if self._ctx.child_directory else None
        self.channel = ParentChildChannel(
            self._parent_session_id,
            path=channel_path,
            on_branch=self._ctx.on_active_branch or (lambda _anchor: True),
            max_queue_size=max_channel_queue,
            clock=self._clock,
            on_child_message=self._on_child_channel_message,
        )
        saved_children = dict(self._ctx.children or {})
        if self._ctx.jobs:
            saved_children.update(self._ctx.jobs.child_records())
        for child in saved_children.values():
            if "record" in child:
                self._restore_record(child["record"])
        for binding in self.channel.list_bindings(visible_only=False):
            if binding.last_record:
                self._restore_record(binding.last_record)
            elif binding.state == "unknown" and binding.current_task_id:
                # Older channel files only stored the reconciliation ID in result metadata.
                tid = binding.current_task_id
                msg = self.channel.task_result(binding.agent_id, tid)
                rid = (msg.metadata.get("reconciliation_id") if msg else None) or f"rec_{tid}"
                self._supervisor.restore_outcome(SupervisedOutcome(
                    tid, "unknown", error=binding.error, outcome_unknown=True,
                    reconciliation_id=rid, reconciliation_ids=(rid,), partial_output=msg.content if msg else "",
                ))

    def _restore_record(self, saved: Mapping[str, Any]) -> None:
        data = dict(saved)
        data["focus_files"] = tuple(data["focus_files"])
        data["reconciliation_ids"] = tuple(data.get("reconciliation_ids", ()))
        record = SubagentRunRecord(**data)
        self.records.append(record)
        if record.outcome_unknown:
            self._supervisor.restore_outcome(SupervisedOutcome(
                record.run_id, "unknown", error=record.error, outcome_unknown=True,
                reconciliation_id=record.reconciliation_id, reconciliation_ids=record.reconciliation_ids,
                partial_output=record.summary,
            ))

    def _on_reconcile(self, outcome: SupervisedOutcome) -> None:
        tid = outcome.task_id
        success = outcome.state == "completed"
        binding = next((b for b in self.channel.list_bindings(visible_only=False) if b.current_task_id == tid), None)
        if binding and self.channel.get_binding(binding.agent_id) is None:
            raise PermissionError("Cannot reconcile a child on another branch.")
        if self._supervisor.is_draining(tid):
            raise RuntimeError("Cannot reconcile while the worker is still running.")
        saved = (self._ctx.children or {}).get(tid)
        if saved and saved.get("anchor") and self._ctx.on_active_branch and not self._ctx.on_active_branch(saved["anchor"]):
            raise PermissionError("Cannot reconcile a task on another branch.")
        summary = str(outcome.value) if outcome.value is not None else outcome.error or "Verified by parent."
        updated = None
        for idx, record in enumerate(self.records):
            if record.run_id == tid:
                updated = replace(record, status="completed" if success else "error", outcome_unknown=False,
                                  summary=self._truncate_summary(summary), error=outcome.error)
                self.records[idx] = updated
                break
        if binding:
            handle = self._persistent_children.get(binding.agent_id)
            if handle:
                handle.last_record = updated
            self.channel.update_binding(
                binding.agent_id, state="idle" if success else "failed", error=outcome.error,
                clear_error=success, last_record=updated.to_dict() if updated else None,
            )
            self.channel.acknowledge_result(binding.agent_id, tid)
        elif saved and updated and self._ctx.save_child:
            self._ctx.save_child(tid, **{**saved, "status": updated.status, "record": updated.to_dict()})

    @property
    def role_registry(self) -> RoleRegistry:
        return self._role_registry

    @property
    def supervisor(self) -> TaskSupervisor:
        return self._supervisor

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
        """Filter parent's tools to the role allowlist and strip delegation/gateway tools (recursion guard)."""
        selected: list[AgentTool] = []
        for tool in self._ctx.get_tools():
            if tool.name in _FORBIDDEN_CHILD_TOOL_NAMES:
                continue
            if tool.name in spec.allowed_tools:
                selected.append(tool)
        return selected

    def _on_child_channel_message(self, msg: ChannelMessage) -> None:
        """Route child reports to parent steering inbox or opt-in bounded idle wakeup."""
        if self._ctx.trace is not None:
            self._ctx.trace.record_event(
                "extension",
                "multi_agent",
                f"child_message:{msg.kind}",
                attributes={
                    "agent_id": msg.agent_id,
                    "task_id": msg.task_id,
                    "job_id": msg.job_id,
                    "message_id": msg.message_id,
                    "kind": msg.kind,
                },
            )
        if msg.kind not in ("result", "blocked"):
            return
        ids = msg.metadata.get("reconciliation_ids", ())
        verification = f" status=unknown reconciliation_id={','.join(ids)}" if ids else ""
        notice = (
            f"[Subagent {msg.agent_id} {msg.kind} (message_id={msg.message_id}, task_id={msg.task_id}){verification}]: "
            f"{msg.content[:600]}"
        )
        if msg.agent_id not in self._actively_awaited_children and self._ctx.notify_parent is not None:
            receipt = self._ctx.notify_parent(notice)
            if receipt is not None:
                receipt.add_done_callback(
                    lambda fut, mid=msg.message_id: self.channel.acknowledge(mid)
                    if not fut.cancelled() and fut.exception() is None and fut.result()
                    else None
                )
                return

        # Idle parent wakeup is OFF by default; when explicitly enabled, guard with count/budget/dedup.
        if (
            not self.auto_wake_on_child_done
            or self._waking
            or self._auto_wake_count >= self.max_auto_wakes
            or msg.message_id in self._woken_message_ids
            or self._ctx.wake_parent is None
            or (self._ctx.is_parent_idle is not None and not self._ctx.is_parent_idle())
            or (self._ctx.is_budget_exhausted is not None and self._ctx.is_budget_exhausted())
        ):
            return
        self._waking = True
        try:
            self._woken_message_ids.add(msg.message_id)
            wake_future = self._ctx.wake_parent(notice)
            if wake_future is not None:
                self._auto_wake_count += 1
                self.channel.acknowledge(msg.message_id)
        finally:
            self._waking = False

    def _make_child_session_mgr(self, agent_id: str, *, reopen: bool = False) -> SessionManager:
        directory = self._ctx.child_directory
        if directory is not None:
            path = directory / f"{agent_id}.jsonl"
            if directory.resolve() != directory.absolute() or path.is_symlink():
                raise ValueError("Invalid child session path.")
            mgr = SessionManager.open(path) if reopen else SessionManager.create(str(self._ctx.cwd), path)
            if Path(mgr.header.cwd).resolve() != self._ctx.cwd.resolve():
                raise ValueError("Child task belongs to another workspace.")
            return mgr
        if reopen:
            raise ValueError("Reopening a child after restart requires a file-backed session.")
        return SessionManager.in_memory(cwd=str(self._ctx.cwd))

    def _build_persistent_child(
        self,
        agent_id: str,
        spec: AgentRoleSpec,
        *,
        branch_anchor: str | None,
        reopen: bool = False,
        max_turns: int | None = None,
        blocked_timeout_sec: float | None = None,
    ) -> _PersistentChild:
        child_model = self.resolve_model_for_role(spec.role)
        resolved_turns = max(1, min(max_turns or spec.default_max_turns, 20))
        child_session_mgr = self._make_child_session_mgr(agent_id, reopen=reopen)
        child_tools: list[AgentTool] = [
            tool.bind_child_session(child_session_mgr) if isinstance(tool, _SessionBoundTool) else tool
            for tool in self._select_tools(spec)
        ]
        resolved_blocked_timeout = (
            blocked_timeout_sec
            if blocked_timeout_sec is not None
            else (
                self.default_blocked_timeout_sec
                if self.default_blocked_timeout_sec is not None
                else (
                    self.supervision.task_timeout_sec
                    if self.supervision.task_timeout_sec is not None
                    else self.default_wall_time_sec
                )
            )
        )
        report_tool = ReportParentTool(
            self.channel,
            agent_id,
            blocked_timeout_sec=resolved_blocked_timeout,
        )
        child_tools.append(report_tool)
        child_hooks = self._build_child_hooks(spec, branch_anchor, self._ctx)
        child_contributors = (
            tuple(spec.context_contributors_factory(self._ctx))
            if spec.context_contributors_factory is not None
            else ()
        )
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
            max_turns=resolved_turns,
            budget_config=BudgetConfig(
                max_turns=resolved_turns,
                max_wall_time_sec=self.default_wall_time_sec,
                max_consecutive_identical_errors=3,
            ),
            retry_config=self._ctx.retry_config,
            fallback_models=self._ctx.fallback_models,
            policy_guard=self._ctx.policy_guard,
            approval_callback=self._ctx.approval_callback,
            checkpoint_manager=None,
            skill_registry=self._ctx.skill_registry,
            summary_policy=spec.summary_policy or self._ctx.summary_policy,
            context_contributors=child_contributors,
            hooks=child_hooks,
            trace=self._ctx.trace,
            llm_timeout_sec=self.supervision.llm_timeout_sec,
            tool_timeout_sec=self.supervision.tool_timeout_sec,
        )
        return _PersistentChild(
            agent_id=agent_id,
            role=spec.role,
            spec=spec,
            branch_anchor=branch_anchor,
            session_mgr=child_session_mgr,
            agent=child_agent,
            report_tool=report_tool,
        )

    def _snapshot_child(self, agent_id: str) -> ChildStatusSnapshot:
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise KeyError(f"Unknown child agent '{agent_id}' on the active branch.")
        waiting = self.channel.is_waiting_for_parent(agent_id)
        blocked_msg = self.channel.latest_blocked_message(agent_id) if waiting else None
        saved = binding.last_record or {}
        outcome = self._supervisor.get_outcome(binding.current_task_id) if binding.current_task_id else None
        return ChildStatusSnapshot(
            agent_id=binding.agent_id,
            role=binding.role,
            state=binding.state,
            task_id=binding.current_task_id,
            job_id=binding.current_job_id,
            persistent=binding.persistent,
            turns=binding.turns,
            tool_calls=binding.tool_calls,
            total_tokens=binding.total_tokens,
            cost_usd=binding.cost_usd,
            last_heartbeat_at=binding.last_heartbeat_at,
            last_progress_at=binding.last_progress_at,
            waiting_for_parent=waiting,
            pending_question=blocked_msg.content if blocked_msg is not None else None,
            pending_message_id=blocked_msg.message_id if blocked_msg is not None else None,
            error=binding.error,
            last_summary=saved.get("summary", outcome.partial_output if outcome else ""),
            outcome_unknown=binding.state == "unknown",
            reconciliation_id=saved.get("reconciliation_id", outcome.reconciliation_id if outcome else None),
            reconciliation_ids=tuple(saved.get("reconciliation_ids", outcome.reconciliation_ids if outcome else ())),
        )

    def child_status(self, agent_id: str) -> ChildStatusSnapshot:
        snapshot = self._snapshot_child(agent_id)
        if snapshot.task_id and snapshot.last_summary:
            self.channel.acknowledge_result(agent_id, snapshot.task_id)
        return snapshot

    def list_children(self) -> list[ChildStatusSnapshot]:
        return [
            self._snapshot_child(b.agent_id)
            for b in self.channel.list_bindings(visible_only=True)
        ]

    async def spawn_child(
        self,
        role: SubagentRole,
        task: str | None = None,
        *,
        focus_files: Sequence[str] = (),
        max_turns: int | None = None,
        wait: bool = False,
        cancel_event: asyncio.Event | None = None,
        blocked_timeout_sec: float | None = None,
    ) -> ChildStatusSnapshot:
        """Spawn a persistent context-isolated child subagent bound strictly to this parent session."""
        spec = self.role_registry.get(role)
        if spec is None:
            valid = ", ".join(self.role_registry.names()) or "(none)"
            raise ValueError(f"Unknown subagent role '{role}'. Choose from: {valid}")
        agent_id = f"agt_{uuid.uuid4().hex[:8]}"
        branch_anchor = self._ctx.get_leaf_id()
        self.channel.bind_child(
            agent_id,
            role=spec.role,
            branch_anchor=branch_anchor,
            persistent=True,
        )
        handle = self._build_persistent_child(
            agent_id,
            spec,
            branch_anchor=branch_anchor,
            reopen=False,
            max_turns=max_turns,
            blocked_timeout_sec=blocked_timeout_sec,
        )
        self._persistent_children[agent_id] = handle
        if task is None or not task.strip():
            self.channel.update_binding(agent_id, state="idle", progress=True)
            return self._snapshot_child(agent_id)

        task_spec = SubagentTaskSpec(
            role=spec.role,
            task=task.strip(),
            focus_files=tuple(focus_files),
            max_turns=max_turns,
        )
        child_cancel = asyncio.Event()
        handle.cancel_event = child_cancel
        handle.active_task = asyncio.create_task(
            self._execute_persistent_task(handle, task_spec, cancel_event=child_cancel),
            name=f"stratum-child-{agent_id}",
        )
        if wait:
            return await self.wait_child_until_event(agent_id, cancel_event=cancel_event)
        await asyncio.sleep(0)
        return self._snapshot_child(agent_id)

    async def assign_task(
        self,
        agent_id: str,
        task: str,
        *,
        focus_files: Sequence[str] = (),
        max_turns: int | None = None,
        wait: bool = True,
        cancel_event: asyncio.Event | None = None,
        message_id: str | None = None,
    ) -> ChildStatusSnapshot:
        """Assign a follow-up task to an idle persistent child, preserving its isolated conversation context."""
        if not task.strip():
            raise ValueError("Task must be non-empty.")
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise PermissionError(f"Child '{agent_id}' is unknown or not visible on the active branch.")
        if binding.state in ("closed", "unknown"):
            raise RuntimeError(f"Cannot assign task to child '{agent_id}' in state '{binding.state}'.")
        if binding.state not in ("idle", "completed", "cancelled", "failed", "timed_out", "stalled"):
            raise RuntimeError(f"Child '{agent_id}' is busy (state={binding.state!r}); steer or wait first.")

        handle = self._persistent_children.get(agent_id)
        if handle and handle.active_task and not handle.active_task.done():
            raise RuntimeError(f"Child '{agent_id}' is still finishing the previous task.")
        if handle is None:
            spec = self.role_registry.get(binding.role)
            if spec is None:
                raise ValueError(f"Role '{binding.role}' for child '{agent_id}' is no longer registered.")
            handle = self._build_persistent_child(
                agent_id,
                spec,
                branch_anchor=binding.branch_anchor,
                reopen=True,
                max_turns=max_turns,
            )
            self._persistent_children[agent_id] = handle

        task_id = f"tsk_{uuid.uuid4().hex[:8]}"
        directive = self.channel.send_from_parent(
            session_id=self._parent_session_id,
            agent_id=agent_id,
            kind="assign",
            content=task.strip(),
            task_id=task_id,
            message_id=message_id,
        )
        if directive.task_id != task_id:
            return self._snapshot_child(agent_id)  # Duplicate directive, already scheduled.
        self.channel.acknowledge(directive.message_id)
        self.channel.update_binding(agent_id, state="queued", task_id=task_id, clear_error=True)
        task_spec = SubagentTaskSpec(
            role=handle.role,
            task=task.strip(),
            focus_files=tuple(focus_files),
            max_turns=max_turns,
        )
        child_cancel = asyncio.Event()
        handle.cancel_event = child_cancel
        handle.active_task = asyncio.create_task(
            self._execute_persistent_task(
                handle, task_spec, task_id=task_id, cancel_event=child_cancel
            ),
            name=f"stratum-child-{agent_id}-{task_id}",
        )
        if wait:
            return await self.wait_child_until_event(agent_id, cancel_event=cancel_event)
        await asyncio.sleep(0)
        return self._snapshot_child(agent_id)

    async def steer_child(
        self,
        agent_id: str,
        instruction: str,
        *,
        message_id: str | None = None,
    ) -> asyncio.Future[bool]:
        """Append an in-flight steering instruction to an owned running child at its next safe tool-batch boundary."""
        if not instruction.strip():
            raise ValueError("Steering instruction must be non-empty.")
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise PermissionError(f"Child '{agent_id}' is unknown or not visible on the active branch.")
        handle = self._persistent_children.get(agent_id)
        if handle is None or not handle.agent.is_running:
            raise RuntimeError(f"Child '{agent_id}' is not currently running.")
        msg = self.channel.send_from_parent(
            session_id=self._parent_session_id,
            agent_id=agent_id,
            kind="steer",
            content=instruction.strip(),
            message_id=message_id,
        )
        receipt = handle.agent.steer(instruction.strip())
        receipt.add_done_callback(
            lambda fut, mid=msg.message_id: self.channel.acknowledge(mid)
            if not fut.cancelled() and fut.exception() is None and fut.result()
            else None
        )
        return receipt

    def reply_child(
        self,
        agent_id: str,
        reply_text: str,
        *,
        message_id: str | None = None,
    ) -> ChannelMessage:
        """Answer a blocked child awaiting parent input."""
        if not reply_text.strip():
            raise ValueError("Parent reply must be non-empty.")
        return self.channel.send_from_parent(
            session_id=self._parent_session_id,
            agent_id=agent_id,
            kind="reply",
            content=reply_text.strip(),
            message_id=message_id,
        )

    async def wait_child(
        self,
        agent_id: str,
        *,
        timeout: float | None = None,
    ) -> SubagentRunRecord | None:
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise KeyError(f"Unknown child agent '{agent_id}' on the active branch.")
        handle = self._persistent_children.get(agent_id)
        if handle is None:
            self.child_status(agent_id)
            return next((r for r in self.records if r.run_id == binding.current_task_id), None)
        if handle.active_task is not None and not handle.active_task.done():
            async with asyncio.timeout(timeout):
                await asyncio.shield(handle.active_task)
        if handle.last_record:
            self.channel.acknowledge_result(agent_id, handle.last_record.run_id)
        return handle.last_record

    async def wait_child_until_event(
        self,
        agent_id: str,
        *,
        cancel_event: asyncio.Event | None = None,
        timeout: float | None = None,
    ) -> ChildStatusSnapshot:
        """
        Event-driven wait (no polling) until `agent_id` either:
        - completes/terminates its current task, OR
        - pauses in `waiting_parent` requesting a parent reply (avoiding parent-child deadlock), OR
        - is cancelled by `cancel_event` (cancelling the child cleanly).
        """
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise KeyError(f"Unknown child agent '{agent_id}' on the active branch.")
        handle = self._persistent_children.get(agent_id)
        if handle is None or handle.active_task is None or handle.active_task.done():
            return self.child_status(agent_id)

        if cancel_event is not None and cancel_event.is_set():
            return await self.cancel_child(agent_id)
        blocked_ev = self.channel.get_blocked_event(agent_id)
        if blocked_ev.is_set():
            return self.child_status(agent_id)

        self._actively_awaited_children.add(agent_id)
        blocked_waiter = asyncio.create_task(blocked_ev.wait())
        cancel_waiter = (
            asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        )
        wait_set: set[asyncio.Task[Any]] = {handle.active_task, blocked_waiter}
        if cancel_waiter is not None:
            wait_set.add(cancel_waiter)
        try:
            async with asyncio.timeout(timeout):
                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                if cancel_waiter is not None and cancel_waiter in done:
                    return await self.cancel_child(agent_id)
                if handle.active_task in done:
                    # Harvest any unhandled exception safely without leaking warnings.
                    if not handle.active_task.cancelled():
                        handle.active_task.exception()
                    return self.child_status(agent_id)
                # Child entered `waiting_parent`; return immediately so parent model can reply.
                return self.child_status(agent_id)
        except asyncio.CancelledError:
            await self._stop_child(handle)
            raise
        finally:
            self._actively_awaited_children.discard(agent_id)
            for waiter in (blocked_waiter, cancel_waiter):
                if waiter is not None and not waiter.done():
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)

    async def cancel_child(self, agent_id: str) -> ChildStatusSnapshot:
        binding = self.channel.get_binding(agent_id, require_visible=True)
        if binding is None:
            raise KeyError(f"Unknown child agent '{agent_id}' on the active branch.")
        handle = self._persistent_children.get(agent_id)
        if handle is not None:
            await self._stop_child(handle)
        return self.child_status(agent_id)

    async def _stop_child(self, handle: _PersistentChild) -> None:
        if handle.active_task is None or handle.active_task.done():
            return
        # Let the supervisor stop the actual worker and commit its terminal record.
        if handle.cancel_event is not None:
            handle.cancel_event.set()
        handle.agent.interrupt("parent_cancelled")
        await asyncio.shield(handle.active_task)

    async def close_child(self, agent_id: str) -> None:
        binding = self.channel.get_binding(agent_id, require_visible=False)
        if binding is None:
            return
        handle = self._persistent_children.pop(agent_id, None)
        if handle is not None:
            await self._stop_child(handle)
            # A worker that ignored cancellation still owns its stream. Let it close
            # the session on exit instead of blocking shutdown beyond the grace period.
            if handle.agent.is_running:
                handle.close_when_stopped = True
            else:
                await handle.agent.aclose()
        if binding.state != "unknown":
            self.channel.update_binding(agent_id, state="closed")

    async def aclose(self) -> None:
        """Cancel and close all persistent child sessions to reclaim resources cleanly."""
        for agent_id in list(self._persistent_children.keys()):
            await self.close_child(agent_id)

    @asynccontextmanager
    async def _execution_slot(self, spec: AgentRoleSpec, tracker: ProgressTracker) -> AsyncIterator[None]:
        tracker.set_state("waiting_slot")
        write_lock = self._write_lock if spec.can_mutate_workspace else nullcontext()
        async with self._semaphore, write_lock:
            tracker.set_state("running")
            yield

    async def _execute_persistent_task(
        self,
        handle: _PersistentChild,
        task_spec: SubagentTaskSpec,
        *,
        task_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> SubagentRunRecord:
        resolved_task_id = task_id or f"tsk_{uuid.uuid4().hex[:8]}"
        t0 = self._clock()
        handle.current_task_id = resolved_task_id
        self.channel.update_binding(
            handle.agent_id,
            state="waiting_slot",
            task_id=resolved_task_id,
            heartbeat=True,
            clear_error=True,
        )

        child_model = self.resolve_model_for_role(handle.role)
        if task_spec.max_turns is not None:
            bounded = max(1, min(task_spec.max_turns, 20))
            handle.agent.max_turns = bounded
            handle.agent.budget_config = replace(handle.agent.budget_config, max_turns=bounded)
        turns = 0
        tool_calls = 0
        status: SubagentStatus = "completed"
        error_msg: str | None = None
        last_assistant_text = ""

        async def _stream_prompt(
            tracker: ProgressTracker,
            eff_cancel: asyncio.Event | None,
        ) -> None:
            nonlocal turns, tool_calls, status, error_msg, last_assistant_text
            handle.report_tool.set_state_callback(tracker.set_state)
            stream = None
            try:
                stream = handle.agent.prompt(
                    self._build_child_prompt(task_spec), cancel_event=eff_cancel
                )
                async for ev in stream:
                    if isinstance(ev, AssistantStreamForwardEvent):
                        inner = ev.event
                        if isinstance(inner, TextDeltaEvent) and inner.delta:
                            tracker.progress(inner.delta[:120])
                            self.channel.update_binding(handle.agent_id, heartbeat=True, progress=True)
                    elif isinstance(ev, ToolExecutionStartEvent):
                        tool_calls += 1
                        _track_tool(tracker, handle.agent, ev)
                        self.channel.update_binding(
                            handle.agent_id, heartbeat=True, progress=True, tool_calls=tool_calls
                        )
                    elif isinstance(ev, ToolExecutionEndEvent):
                        _track_tool(tracker, handle.agent, ev)
                        self.channel.update_binding(handle.agent_id, heartbeat=True, progress=True)
                    elif isinstance(ev, TurnEndEvent):
                        turns += 1
                        if ev.assistant_message.text.strip():
                            last_assistant_text = ev.assistant_message.text.strip()
                        if ev.assistant_message.stop_reason == "aborted":
                            status = "cancelled"
                        elif ev.assistant_message.stop_reason == "error":
                            status = "error"
                            error_msg = ev.assistant_message.error_message
                        tracker.progress(last_assistant_text[:200] if last_assistant_text else None)
                        self.channel.update_binding(
                            handle.agent_id, heartbeat=True, progress=True, turns=turns
                        )
                    elif isinstance(ev, BudgetExceededEvent):
                        status = "budget_exceeded"
                        error_msg = f"{ev.reason}: {ev.detail}"
                await stream.result()
            except asyncio.CancelledError:
                self.channel.cancel_waiter(handle.agent_id)
                handle.agent.interrupt("supervised_cancel")
                if stream is not None:
                    await stream.aclose()
                raise
            finally:
                handle.report_tool.set_state_callback(None)
                if handle.close_when_stopped:
                    await handle.agent.aclose()

        async def _with_slot(tracker: ProgressTracker, local_cancel: asyncio.Event) -> None:
            async with handle.task_lock, self._execution_slot(handle.spec, tracker):
                self.channel.update_binding(handle.agent_id, state="running", progress=True)
                await _stream_prompt(tracker, local_cancel)

        outcome = await self._supervisor.run(
            _with_slot, task_id=resolved_task_id,
            side_effect="mutating" if handle.spec.can_mutate_workspace else "read_only",
            cancel_event=cancel_event,
        )
        status = _terminal_status(outcome, status)
        error_msg = outcome.error or error_msg
        outcome_unknown = outcome.outcome_unknown
        reconciliation_id = outcome.reconciliation_id

        usage = handle.agent.cumulative_usage()
        self._ctx.usage_ledger.record(f"subagent:{handle.role}", usage, key=handle.agent_id)
        duration_ms = int((self._clock() - t0) * 1000)
        partial_fallback_used = False
        if status != "completed":
            recovered = self._extract_partial_findings(
                handle.session_mgr, status=status, error_msg=error_msg
            )
            summary_body = (
                f"{recovered}\nLast assistant note: {last_assistant_text[:400]}"
                if last_assistant_text
                else recovered
            )
            partial_fallback_used = True
        else:
            summary_body = last_assistant_text or "(subagent produced no text output)"

        record = SubagentRunRecord(
            run_id=resolved_task_id,
            role=handle.role,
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
            outcome_unknown=outcome_unknown,
            reconciliation_id=reconciliation_id,
            reconciliation_ids=outcome.reconciliation_ids,
        )
        handle.last_record = record
        self.records = [r for r in self.records if r.run_id != record.run_id]
        self.records.append(record)

        if status == "completed":
            next_state: ChildLifecycleState = "idle"
        elif status == "cancelled":
            next_state = "cancelled"
        elif status == "timed_out":
            next_state = "timed_out"
        elif status == "stalled":
            next_state = "stalled"
        elif status == "unknown":
            next_state = "unknown"
        else:
            next_state = "failed"
        self.channel.update_binding(
            handle.agent_id,
            state=next_state,
            last_record=record.to_dict(),
            clear_error=error_msg is None,
            progress=True,
            turns=turns,
            tool_calls=tool_calls,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost.total,
            error=error_msg,
        )
        if self.channel.get_binding(handle.agent_id, require_visible=True) is not None:
            self.channel.send_from_child(
                agent_id=handle.agent_id,
                kind="result",
                content=record.summary,
                task_id=resolved_task_id,
                message_id=f"res_{resolved_task_id}",
                metadata={
                    "status": status,
                    "turns": turns,
                    "total_tokens": usage.total_tokens,
                    "outcome_unknown": outcome_unknown,
                    "reconciliation_id": reconciliation_id,
                    "reconciliation_ids": list(outcome.reconciliation_ids),
                },
            )
        return record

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

        # Let the independent supervisor persist its result before the job's backstop expires.
        deadline = self.supervision.task_timeout_sec or self.default_wall_time_sec
        return jobs.start_child(execute, metadata, deadline + self.supervision.cancel_grace_sec + 0.1)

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
                llm_timeout_sec=self.supervision.llm_timeout_sec,
                tool_timeout_sec=self.supervision.tool_timeout_sec,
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

            async def _run_isolated_stream(
                tracker: ProgressTracker,
                eff_cancel: asyncio.Event | None,
            ) -> None:
                nonlocal turns, tool_calls, status, error_msg, last_assistant_text
                stream = None
                try:
                    if task_spec.resume_id:
                        stream = child_agent.resume(
                            self._build_child_prompt(task_spec), cancel_event=eff_cancel
                        )
                    else:
                        stream = child_agent.prompt(
                            self._build_child_prompt(task_spec), cancel_event=eff_cancel
                        )
                    async for ev in stream:
                        if isinstance(ev, AssistantStreamForwardEvent):
                            inner = ev.event
                            if isinstance(inner, TextDeltaEvent) and inner.delta:
                                tracker.progress(inner.delta[:120])
                        elif isinstance(ev, ToolExecutionStartEvent):
                            tool_calls += 1
                            _track_tool(tracker, child_agent, ev)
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
                            _track_tool(tracker, child_agent, ev)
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
                            tracker.progress(last_assistant_text[:200] if last_assistant_text else None)
                        elif isinstance(ev, BudgetExceededEvent):
                            status = "budget_exceeded"
                            error_msg = f"{ev.reason}: {ev.detail}"
                    await stream.result()
                except asyncio.CancelledError:
                    if stream is not None:
                        await stream.aclose()
                    raise

            async def _with_slot(tracker: ProgressTracker, local_cancel: asyncio.Event) -> None:
                try:
                    async with self._execution_slot(spec, tracker):
                        await _run_isolated_stream(tracker, local_cancel)
                finally:
                    await child_agent.aclose()

            cancelled_by_caller = False
            try:
                outcome = await self._supervisor.run(
                    _with_slot, task_id=run_id,
                    side_effect="mutating" if spec.can_mutate_workspace else "read_only",
                    cancel_event=cancel_event,
                )
            except asyncio.CancelledError:
                cancelled_by_caller = True
                outcome = self._supervisor.get_outcome(run_id) or SupervisedOutcome(run_id, "cancelled")
            status = _terminal_status(outcome, status)
            error_msg = outcome.error or error_msg
            outcome_unknown = outcome.outcome_unknown
            reconciliation_id = outcome.reconciliation_id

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
                        "outcome_unknown": outcome_unknown,
                        "reconciliation_id": reconciliation_id,
                    }
                )
                if status in ("error", "timed_out", "stalled", "unknown"):
                    sub_span.mark_error(error_msg or f"Subagent {status}")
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
            outcome_unknown=outcome_unknown,
            reconciliation_id=reconciliation_id,
            reconciliation_ids=outcome.reconciliation_ids,
        )
        if context.save_child:
            context.save_child(run_id, **metadata, status=status, record=record.to_dict(), usage=usage.to_dict())
        if cancelled_by_caller:
            self.records = [r for r in self.records if r.run_id != record.run_id]
            self.records.append(record)
            raise asyncio.CancelledError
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
