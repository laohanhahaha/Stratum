"""Domain-agnostic Kernel AgentSession coordinating SessionManager, ContextEngine, HookPipeline, and AgentLoop."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from weakref import WeakSet

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.stream import EventStream
from stratum.ai.types import (
    AssistantMessage,
    CacheBreakpoint,
    CacheRetention,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    PromptContent,
    SystemBlock,
    TextContent,
    ThinkingLevel,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    input_blocks,
)
from stratum.context.cache_stats import CacheSessionReport
from stratum.context.compaction import (
    CompactionSettings,
    ContextWindowError,
    input_safety_limit,
    resolve_effective_context_window,
)
from stratum.context.engine import ContextDiagnosticsSnapshot, ContextEngine
from stratum.context.policies import BaseContextContributor, ContextContributor, SummaryPolicy
from stratum.context.prefix_builder import PrefixLayoutConfig
from stratum.context.token_counter import estimate_branch_context_tokens, estimate_context_tokens
from stratum.context.window import ToolOutputBudget, guard_request
from stratum.session.branch import summarize_and_navigate
from stratum.session.entries import (
    BranchSummaryEntry,
    CompactionEntry,
    MessageEntry,
)
from stratum.session.store import SessionManager

from .background import BackgroundCompaction
from .budget import BudgetConfig
from .catalog import (
    DEFAULT_RESOURCE_OWNER,
    GuidanceCatalog,
    GuidanceEntry,
    ToolCatalog,
    ToolEntry,
)
from .context_policy import ContextPolicy, compaction_only
from .contracts import (
    ApprovalCallback,
    ApprovalRequest,
    RecoveryCheckResult,
    RecoveryVerifier,
    RollbackProvider,
)
from .hooks import (
    CallbackHook,
    ContextGovernanceHook,
    HarnessHook,
    HookExecutionError,
    HookPipeline,
    PolicyHook,
    UsageLedger,
)
from .inbox import PromptQueue, SteeringInbox
from .jobs import Job, JobManager
from .loop import agent_loop
from .resume import (
    begin_run,
    extend_limit,
    recover_children,
    restore_tracker,
    run_entries,
    saved_limits,
)
from .trace import TraceRecorder
from .types import (
    AfterToolCallHook,
    AfterToolCallResult,
    AgentEvent,
    AgentLoopConfig,
    AgentTool,
    AgentToolResult,
    BeforeToolCallHook,
    BeforeToolCallResult,
    BuildRequestHook,
    PreparedTurn,
    ToolExecutionMode,
    ToolRouter,
    ToolSchema,
    is_read_only_tool,
    tool_to_schema,
)

_PREPARING_TURN: ContextVar[object | None] = ContextVar("stratum_preparing_turn", default=None)

DEFAULT_KERNEL_SYSTEM_PROMPT = (
    "You are stratum, a reliable autonomous agent. "
    "Inspect state with available tools before acting, keep changes minimal and verified, "
    "and explain concrete results concisely."
)


class _SkillCatalogAdapter(BaseContextContributor):
    """Lightweight structural adapter for legacy `AgentSession(skill_registry=...)` callers."""

    name = "skill_catalog"

    def __init__(self, registry: Any) -> None:
        self._registry = registry
        self._frozen = str(registry.render_catalog())

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        del session, query_hints
        if force_refresh:
            self._frozen = str(self._registry.render_catalog())
        return [self._frozen] if self._frozen else []

    def refresh(self, session: SessionManager) -> None:
        del session
        self._frozen = str(self._registry.render_catalog())

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        del session
        return {"skills_discovered": len(self._registry)}


async def _invoke_approval(callback: ApprovalCallback, request: ApprovalRequest) -> bool:
    result = callback(request)
    if inspect.isawaitable(result):
        result = await result
    return bool(result)


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """
    Narrow read-only facade exposed to extensions (e.g. SubagentOrchestrator) so plugins
    never reach directly into AgentSession internals.
    """

    cwd: Path
    model: ModelSpec
    registry: ProviderRegistry
    api_key: str | None
    cache_retention: CacheRetention
    thinking_level: ThinkingLevel
    retry_config: RetryConfig | None
    fallback_models: tuple[ModelSpec, ...]
    get_tools: Callable[[], Sequence[AgentTool]]
    policy_guard: Any | None
    skill_registry: Any | None
    usage_ledger: UsageLedger
    get_leaf_id: Callable[[], str | None]
    capture_checkpoint: Callable[[str, str | None], None]
    child_directory: Path | None = None
    save_child: Callable[..., None] | None = None
    children: dict[str, dict[str, Any]] | None = None
    on_active_branch: Callable[[str], bool] | None = None
    checkpoint_manager: Any | None = None
    trace: TraceRecorder | None = None
    summary_policy: SummaryPolicy | None = None
    approval_callback: ApprovalCallback | None = None
    build_child_hooks: Callable[[Any, str | None], Sequence[HarnessHook]] | None = None
    jobs: JobManager | None = None
    has_spend_limit: Callable[[], bool] | None = None
    parent_session_id: str = ""
    notify_parent: Callable[[str], asyncio.Future[bool] | None] | None = None
    is_parent_idle: Callable[[], bool] | None = None
    wake_parent: Callable[[str], asyncio.Future[list[LLMMessage]] | None] | None = None
    is_budget_exhausted: Callable[[], bool] | None = None


class AgentSession:
    """
    Domain-agnostic Kernel session coordinating SessionManager, ContextEngine,
    HookPipeline, BudgetTracker, recovery lifecycle, and AgentLoop.
    """

    def __init__(
        self,
        *,
        model: ModelSpec,
        session: SessionManager | None = None,
        tools: Sequence[AgentTool] = (),
        tool_router: ToolRouter | None = None,
        system_prompt: str = DEFAULT_KERNEL_SYSTEM_PROMPT,
        registry: ProviderRegistry = DEFAULT_REGISTRY,
        api_key: str | None = None,
        cache_retention: CacheRetention = "short",
        thinking_level: ThinkingLevel = "off",
        tool_execution_mode: ToolExecutionMode = "sequential",
        max_turns: int | None = None,
        budget_config: BudgetConfig | None = None,
        retry_config: RetryConfig | None = None,
        fallback_models: Sequence[ModelSpec] = (),
        policy_guard: Any | None = None,
        approval_callback: ApprovalCallback | None = None,
        checkpoint_manager: Any | None = None,
        recovery_verifiers: Sequence[RecoveryVerifier] = (),
        rollback_provider: RollbackProvider | None = None,
        skill_registry: Any | None = None,
        plan_tracker: Any | None = None,
        context_engine: ContextEngine | None = None,
        context_policy: ContextPolicy | None = compaction_only,
        compaction_settings: CompactionSettings | None = None,
        prefix_config: PrefixLayoutConfig | None = None,
        summary_model: ModelSpec | None = None,
        summary_policy: SummaryPolicy | None = None,
        context_contributors: Sequence[ContextContributor] = (),
        build_request: BuildRequestHook | None = None,
        before_tool_call: BeforeToolCallHook | None = None,
        after_tool_call: AfterToolCallHook | None = None,
        hooks: Sequence[HarnessHook] = (),
        child_hook_builders: Sequence[Callable[[Any, str | None], Sequence[HarnessHook]]] = (),
        usage_ledger: UsageLedger | None = None,
        max_background_jobs: int = 3,
        trace: TraceRecorder | None = None,
        llm_timeout_sec: float | None = None,
        tool_timeout_sec: float | None = None,
    ) -> None:
        self.model = model
        contributors = list(context_contributors)
        if skill_registry is not None and not any(c.name == "skill_catalog" for c in contributors):
            contributors.append(_SkillCatalogAdapter(skill_registry))

        if context_engine is not None:
            self.context_engine = context_engine
            for contributor in contributors:
                if self.context_engine.get_contributor(contributor.name) is None:
                    self.context_engine.add_contributor(contributor)
            if summary_policy is not None:
                self.context_engine.summary_policy = summary_policy
        else:
            self.context_engine = ContextEngine(
                compaction_settings=compaction_settings,
                prefix_config=prefix_config,
                cache_retention=cache_retention,
                summary_model=summary_model,
                summary_policy=summary_policy,
                contributors=contributors,
            )

        self.budget_config = (budget_config or BudgetConfig()).with_default_turn_limit(max_turns)
        self.retry_config = retry_config
        self.fallback_models = tuple(fallback_models)
        self.policy_guard = policy_guard
        self._approval_callback = approval_callback
        self.checkpoint_manager = checkpoint_manager
        self.skill_registry = skill_registry
        self.plan_tracker = plan_tracker
        self.session = session or SessionManager.in_memory()

        self._recovery_verifiers: list[RecoveryVerifier] = []
        for verifier in recovery_verifiers:
            self.register_recovery_verifier(verifier)
        self._rollback_provider: RollbackProvider | None = rollback_provider
        self._child_hook_builders: list[Callable[[Any, str | None], Sequence[HarnessHook]]] = list(child_hook_builders)

        if checkpoint_manager is not None:
            if hasattr(checkpoint_manager, "bind"):
                checkpoint_manager.bind(self.session)
            if hasattr(checkpoint_manager, "inspect_recovery") and not any(
                v.name == getattr(checkpoint_manager, "name", "files") for v in self._recovery_verifiers
            ):
                self.register_recovery_verifier(checkpoint_manager)
            if self._rollback_provider is None and hasattr(checkpoint_manager, "rollback_to"):
                self._rollback_provider = checkpoint_manager

        self._interruption: str | None = None
        self.background_compaction = BackgroundCompaction(self.session)
        self._turn_scope: object | None = None
        self._sync_compaction: asyncio.Task[CompactionEntry | None] | None = None
        self._sync_cancel: asyncio.Event | None = None
        self._closed = False
        self._inbox: SteeringInbox | None = None
        self._queue = PromptQueue(self)
        self._active_cancel: asyncio.Event | None = None
        self._host_task: asyncio.Task[Any] | None = None
        self._host_done = asyncio.Event()
        self._tool_router = tool_router
        self._check_tool_names(tools)
        self._tool_catalog = ToolCatalog(tools, owner=DEFAULT_RESOURCE_OWNER)
        self._active_streams: WeakSet[EventStream[AgentEvent, list[LLMMessage]]] = WeakSet()
        self._base_system_prompt = system_prompt
        self._guidance_catalog = GuidanceCatalog()
        self.static_system_prompt = system_prompt
        self.system_blocks = [
            SystemBlock(
                text=system_prompt,
                cache_breakpoint=CacheBreakpoint(zone="static_prefix", ttl="short"),
            )
        ]
        self.registry = registry
        self.api_key = api_key
        self.cache_retention: CacheRetention = cache_retention
        self.thinking_level: ThinkingLevel = thinking_level
        self.tool_execution_mode: ToolExecutionMode = tool_execution_mode
        self.max_turns = self.budget_config.max_turns
        self.llm_timeout_sec = llm_timeout_sec
        self.tool_timeout_sec = tool_timeout_sec
        self.build_request = build_request
        self.before_tool_call = before_tool_call
        self.after_tool_call = after_tool_call
        self.usage_ledger = usage_ledger or UsageLedger()
        self.jobs = JobManager(
            path=self.session.path.with_suffix(".jobs.json") if self.session.path else None,
            session_id=self.session.header.id, max_concurrency=max_background_jobs,
            anchor=lambda: self.session.leaf_id,
            on_branch=lambda anchor: any(entry.id == anchor for entry in self.session.get_branch()),
            trace=trace, notify=self._notify_job,
        )
        background_children = self.jobs.child_records()
        recover_children(self.session, background_children)
        for child_id, child in {**self.session.children, **background_children}.items():
            if child.get("usage"):
                self.usage_ledger.record(f"subagent:{child['role']}", Usage.from_dict(child["usage"]), key=child_id)
        self.trace = trace

        # Assemble ordered HookPipeline from built-in Kernel mechanisms + caller/plugin hooks
        initial_hooks: list[HarnessHook] = []
        caller_hook_names = {h.name for h in hooks}
        if plan_tracker is not None and hasattr(plan_tracker, "create_hook"):
            adapter = plan_tracker.create_hook()
            if adapter.name not in caller_hook_names:
                initial_hooks.append(adapter)
        if context_policy is not None and "context_governance" not in caller_hook_names:
            initial_hooks.append(ContextGovernanceHook(context_policy))
        if policy_guard is not None and "policy" not in caller_hook_names:
            initial_hooks.append(PolicyHook(policy_guard))
        if (before_tool_call is not None or after_tool_call is not None) and "user_callbacks" not in caller_hook_names:
            initial_hooks.append(
                CallbackHook(
                    before_tool_call=before_tool_call,
                    after_tool_call=after_tool_call,
                )
            )
        if (
            checkpoint_manager is not None
            and hasattr(checkpoint_manager, "create_hook")
            and "checkpoint" not in caller_hook_names
        ):
            initial_hooks.append(checkpoint_manager.create_hook(lambda: self.session.leaf_id))
        initial_hooks.extend(hooks)

        def _on_hook_decision(
            hook_name: str,
            phase: str,
            outcome: str,
            duration_ms: float,
            attrs: dict[str, Any],
        ) -> None:
            if self.trace is None:
                return
            self.trace.record_event(
                "hook_decision",
                "harness",
                hook_name,
                status="error" if outcome == "error" else "blocked" if outcome == "blocked" else "ok",
                duration_ms=duration_ms,
                error=str(attrs["reason"]) if attrs.get("reason") else None,
                attributes={"phase": phase, "outcome": outcome, **attrs},
            )

        self.hooks = HookPipeline(initial_hooks, on_hook_decision=_on_hook_decision)
        self.hooks.run_setup(self)

    @property
    def is_running(self) -> bool:
        return bool(self._queue.pending) or self._operation_active()

    def _operation_active(self) -> bool:
        return self._host_task is not None or any(not stream.done for stream in self._active_streams)

    async def wait_idle(self) -> None:
        """Wait for the active operation, including already queued prompts for external callers."""
        worker = self._queue.worker
        if worker and worker is not asyncio.current_task() and not worker.done():
            await asyncio.shield(worker)
        if self._host_task is not None:
            await self._host_done.wait()
        for stream in tuple(self._active_streams):
            if not stream.done:
                await stream.result()

    def steer(self, text: str) -> asyncio.Future[bool]:
        """Resolve True when the next request accepts this instruction, False if the run ends first."""
        if not text.strip():
            raise ValueError("Expected a non-empty steering instruction")
        if self._closed or not self._inbox or not self._operation_active() or not self._active_cancel or self._active_cancel.is_set():
            raise RuntimeError("Steering requires an active prompt")
        return self._inbox.add(text)

    @staticmethod
    def _job_notice(job: Job) -> str:
        if job.kind == "subagent":
            return f"[Background subagent {job.id} {job.status}. Use background_job to fetch the result if needed.]"
        return f"[Background job {job.id} {job.status}.]"

    def _notify_job(self, job: Job) -> None:
        if not self._closed and self._inbox and self._active_cancel and not self._active_cancel.is_set():
            receipt = self._inbox.add(self._job_notice(job))
            receipt.add_done_callback(lambda accepted: self.jobs.acknowledge([job]) if accepted.result() else None)

    def enqueue(
        self, text: str, *, collect: bool = False, interrupt: bool = False,
    ) -> asyncio.Future[list[LLMMessage]]:
        """Schedule a follow-up. Interrupt redirects the current run with its recovery checks intact."""
        if not text.strip():
            raise ValueError("Expected a non-empty follow-up")
        if self._closed or (self._sync_compaction is not None and not self._inbox):
            raise RuntimeError("Session is closed or compacting manually")
        if interrupt and (not self._inbox or not self._operation_active() or not self._active_cancel or self._active_cancel.is_set()):
            raise RuntimeError("Redirect requires an active prompt")
        return self._queue.submit(text, interrupt=interrupt, collect=collect)

    @asynccontextmanager
    async def host_operation(self, cancel_event: asyncio.Event | None = None) -> AsyncIterator[asyncio.Event]:
        """Reserve a stable session for a host operation between prompts."""
        if self._closed or self.is_running or self._sync_compaction is not None:
            raise RuntimeError("Session is closed or busy")
        if self.session.run and self.session.run.resumable:
            raise ValueError("Resume or abandon the paused prompt first")
        self._host_task = asyncio.current_task()
        self._host_done.clear()
        self._active_cancel = cancel_event or asyncio.Event()
        try:
            await self.background_compaction.close("host_operation")
            yield self._active_cancel
        finally:
            self._active_cancel = None
            self._host_task = None
            self._host_done.set()

    @property
    def waiting_for_compaction(self) -> bool:
        return self._sync_compaction is not None or self.background_compaction.waiting

    async def aclose(self) -> None:
        self._closed = True
        if self._active_cancel is not None:
            self.interrupt("session_closed")
        await self._queue.close()
        if self._host_task is not None and self._host_task is not asyncio.current_task():
            await self._host_done.wait()
        if self._sync_cancel is not None:
            self._sync_cancel.set()
        task = self._sync_compaction
        if task is not None and task is not asyncio.current_task():
            if not task.cancelling():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self.background_compaction.close("session_closed")
        for stream in list(self._active_streams):
            if not stream.done:
                await stream.aclose(grace=0.25)
        if self._inbox:
            self._inbox.close()
        await self.jobs.aclose()
        for hook in self.hooks.all():
            hook_close = getattr(hook, "aclose", None)
            if hook_close is not None:
                res = hook_close()
                if inspect.isawaitable(res):
                    await res
        if self._tool_router is not None:
            closer = getattr(self._tool_router, "aclose", None)
            if closer is not None:
                res = closer()
                if inspect.isawaitable(res):
                    await res

    def interrupt(self, reason: str) -> None:
        if self._active_cancel is not None and not self._active_cancel.is_set():
            self._interruption = reason
            self._active_cancel.set()

    def tool_schemas(self) -> list[ToolSchema]:
        return [tool_to_schema(tool) for tool in self.tools]

    @property
    def tools(self) -> tuple[AgentTool, ...]:
        """Immutable ordered snapshot of tools currently visible to the model and executor."""
        return self._tool_catalog.snapshot()

    @property
    def tool_router(self) -> ToolRouter | None:
        """Read-only accessor for the active deferred capability router, if installed."""
        return self._tool_router

    def _check_capabilities_mutable(self) -> None:
        if self.is_running:
            raise RuntimeError("Change tools or static guidance between prompts, after the active run finishes")

    def get_tool(self, name: str) -> AgentTool | None:
        direct = self._tool_catalog.get(name)
        if direct is None and self._tool_router is not None:
            return self._tool_router.lookup(name)
        return direct

    def _check_tool_names(self, tools: Sequence[AgentTool]) -> None:
        if self._tool_router is not None:
            for tool in tools:
                if self._tool_router.lookup(tool.name.strip()) is not None:
                    raise ValueError(f"Tool '{tool.name}' already registered as a deferred target")

    def tool_owner(self, name: str) -> str | None:
        return self._tool_catalog.owner_of(name)

    def tool_entries(self) -> tuple[ToolEntry, ...]:
        return self._tool_catalog.entries()

    def register_tool(self, tool: AgentTool, *, owner: str | None = None) -> None:
        """Register a new tool; raises ValueError if a tool with the same name already exists."""
        self._check_capabilities_mutable()
        resolved_owner = owner or self.hooks.active_owner or DEFAULT_RESOURCE_OWNER
        self._check_tool_names([tool])
        self._tool_catalog.register(tool, owner=resolved_owner)

    def replace_tool(self, tool: AgentTool, *, owner: str | None = None) -> ToolEntry:
        """Explicitly replace an existing tool so schema and executor change atomically."""
        self._check_capabilities_mutable()
        resolved_owner = owner or self.hooks.active_owner or DEFAULT_RESOURCE_OWNER
        return self._tool_catalog.replace(tool, owner=resolved_owner)

    def remove_tool(self, name: str, *, owner: str | None = None) -> bool:
        """Remove a tool (or release the caller's override, restoring any shadowed tool)."""
        self._check_capabilities_mutable()
        resolved_owner = owner if owner is not None else self.hooks.active_owner
        return self._tool_catalog.remove(name, owner=resolved_owner)

    def replace_tools_for_owner(self, owner: str, tools: Sequence[AgentTool]) -> None:
        """Atomically replace all tools belonging to a specific owner (e.g. 'mcp')."""
        self._check_capabilities_mutable()
        self._check_tool_names(tools)
        self._tool_catalog.replace_owner(owner, tools)

    def guidance_entries(self) -> tuple[GuidanceEntry, ...]:
        return self._guidance_catalog.entries()

    def add_hook(self, hook: HarnessHook) -> None:
        """Register a HarnessHook dynamically and invoke its `on_setup` hook."""
        self.hooks.add(hook)

    def replace_hook(self, hook: HarnessHook) -> None:
        self.hooks.replace(hook)

    def remove_hook(self, name: str) -> bool:
        """Unregister a HarnessHook by name."""
        return self.hooks.remove(name)

    def register_recovery_verifier(self, verifier: RecoveryVerifier) -> None:
        self._recovery_verifiers = [v for v in self._recovery_verifiers if v.name != verifier.name]
        self._recovery_verifiers.append(verifier)

    def remove_recovery_verifier(self, name: str) -> bool:
        before = len(self._recovery_verifiers)
        self._recovery_verifiers = [v for v in self._recovery_verifiers if v.name != name]
        return len(self._recovery_verifiers) < before

    def set_rollback_provider(self, provider: RollbackProvider | None) -> None:
        self._rollback_provider = provider

    def active_role_registry(self) -> Any | None:
        """Return the active subagent RoleRegistry if a multi-agent hook is attached."""
        ma = self.hooks.get("multi_agent")
        orchestrator = getattr(ma, "orchestrator", None) if ma is not None else None
        return getattr(orchestrator, "role_registry", None) if orchestrator is not None else None

    def append_static_guidance(self, text: str, *, owner: str | None = None) -> bool:
        """Return whether the caller added a new Zone A guidance block."""
        self._check_capabilities_mutable()
        resolved_owner = owner or self.hooks.active_owner or DEFAULT_RESOURCE_OWNER
        added = self._guidance_catalog.add(
            text,
            owner=resolved_owner,
            base_prompt=self._base_system_prompt,
        )
        if added:
            self._refresh_guidance()
        return added

    def remove_static_guidance(self, text: str, *, owner: str | None = None) -> bool:
        self._check_capabilities_mutable()
        resolved_owner = owner if owner is not None else self.hooks.active_owner
        removed = self._guidance_catalog.remove(text, owner=resolved_owner)
        if removed:
            self._refresh_guidance()
        return removed

    def remove_static_guidance_for_owner(self, owner: str) -> int:
        """Remove all static Zone A guidance blocks owned by `owner` between prompts."""
        self._check_capabilities_mutable()
        removed = self._guidance_catalog.remove_owner(owner)
        if removed > 0:
            self._refresh_guidance()
        return removed

    def _release_owner_resources(self, owner: str) -> None:
        """Release all tools and static guidance owned by `owner` (called on hook teardown/rollback)."""
        self._tool_catalog.remove_owner(owner)
        if self._guidance_catalog.remove_owner(owner) > 0:
            self._refresh_guidance()

    def _refresh_guidance(self) -> None:
        self.static_system_prompt = self._guidance_catalog.render(self._base_system_prompt)
        self.system_blocks = [
            SystemBlock(
                text=self.static_system_prompt,
                cache_breakpoint=CacheBreakpoint(zone="static_prefix", ttl="short"),
            )
        ]

    def _build_child_hooks_from_session(
        self,
        spec: Any,
        parent_anchor_id: str | None,
    ) -> list[HarnessHook]:
        hooks: list[HarnessHook] = []
        seen: set[str] = set()
        for builder in self._child_hook_builders:
            for hook in builder(spec, parent_anchor_id):
                if hook.name not in seen:
                    hooks.append(hook)
                    seen.add(hook.name)
        if (
            getattr(spec, "can_mutate_workspace", False)
            and self.checkpoint_manager is not None
            and hasattr(self.checkpoint_manager, "create_hook")
            and "checkpoint" not in seen
        ):
            hooks.append(self.checkpoint_manager.create_hook(lambda: parent_anchor_id))
            seen.add("checkpoint")
        return hooks

    def runtime_context(self) -> RuntimeContext:
        """Expose a narrow read-only RuntimeContext facade to extensions/subagents."""

        def _capture_checkpoint(path: str, anchor_entry_id: str | None) -> None:
            if self.checkpoint_manager is not None and hasattr(self.checkpoint_manager, "capture_before_write"):
                self.checkpoint_manager.capture_before_write(path, anchor_entry_id=anchor_entry_id)

        def _notify_parent_steering(text: str) -> asyncio.Future[bool] | None:
            if (
                not self._closed
                and self._inbox is not None
                and self._operation_active()
                and self._active_cancel is not None
                and not self._active_cancel.is_set()
            ):
                return self._inbox.add(text)
            return None

        def _wake_parent(text: str) -> asyncio.Future[list[LLMMessage]] | None:
            if self._closed or self.is_running or self._sync_compaction is not None:
                return None
            if self.session.run and self.session.run.resumable:
                return None
            return self.enqueue(text)

        return RuntimeContext(
            cwd=Path(self.session.header.cwd),
            model=self.model,
            registry=self.registry,
            api_key=self.api_key,
            cache_retention=self.cache_retention,
            thinking_level=self.thinking_level,
            retry_config=self.retry_config,
            fallback_models=self.fallback_models,
            get_tools=lambda: tuple(tool for tool in self.tools if getattr(tool, "schema_kind", "function") == "function"),
            policy_guard=self.policy_guard,
            skill_registry=self.skill_registry,
            usage_ledger=self.usage_ledger,
            get_leaf_id=lambda: self.session.leaf_id,
            capture_checkpoint=_capture_checkpoint,
            child_directory=self.session.path.with_suffix(".children") if self.session.path else None,
            save_child=self.session.save_child,
            children=self.session.children,
            on_active_branch=lambda anchor: any(entry.id == anchor for entry in self.session.get_branch()),
            checkpoint_manager=self.checkpoint_manager,
            trace=self.trace,
            summary_policy=self.context_engine.summary_policy,
            approval_callback=self._approval_callback,
            build_child_hooks=self._build_child_hooks_from_session,
            jobs=self.jobs,
            has_spend_limit=lambda: (
                self.budget_config.max_total_tokens is not None or self.budget_config.max_cost_usd is not None
                or bool(self.session.run and any(self.session.run.limits.get(key) is not None for key in ("max_total_tokens", "max_cost_usd")))
            ),
            parent_session_id=self.session.header.id,
            notify_parent=_notify_parent_steering,
            is_parent_idle=lambda: not self._closed and not self.is_running and self._sync_compaction is None,
            wake_parent=_wake_parent,
            is_budget_exhausted=lambda: bool(self.session.run and self.session.run.status == "budget_exhausted"),
        )

    @property
    def summary_model(self) -> ModelSpec | None:
        return self.context_engine.summary_model

    @property
    def compaction_settings(self) -> CompactionSettings:
        return self.context_engine.compaction_settings

    @property
    def prefix_config(self) -> PrefixLayoutConfig:
        return self.context_engine.prefix_config

    @property
    def inject_repo_map(self) -> bool:
        """Compatibility accessor: True when a 'repo_map' ContextContributor is installed."""
        return self.context_engine.get_contributor("repo_map") is not None

    @property
    def active_messages(self) -> list[LLMMessage]:
        return self.context_engine.build_active_messages(
            self.session,
            available_tools=self._tool_catalog.names(),
        )

    @property
    def plan_mode(self) -> bool:
        return bool(getattr(self.policy_guard, "plan_mode", False)) if self.policy_guard is not None else False

    def set_plan_mode(self, enabled: bool) -> bool:
        """Toggle read-only Plan Mode gate; switching Plan -> Build marks the current plan approved."""
        if self._host_task is not None:
            raise RuntimeError("Cannot change mode during a host operation")
        if self.policy_guard is not None and hasattr(self.policy_guard, "plan_mode"):
            self.policy_guard.plan_mode = enabled
            self.session.save_settings(plan_mode=enabled)
            self.hooks.run_policy_changed(self)
        return self.plan_mode

    def refresh_context(self) -> None:
        """Refresh all installed Zone B ContextContributors."""
        self.context_engine.refresh_contributors(self.session)

    def refresh_repo_map(self) -> str | None:
        """Compatibility helper refreshing the 'repo_map' contributor if installed."""
        contributor = self.context_engine.get_contributor("repo_map")
        if contributor is None:
            return None
        blocks = contributor.zone_b_blocks(self.session, force_refresh=True)
        return blocks[0] if blocks else None

    def set_model(self, model: ModelSpec) -> None:
        if self._host_task is not None:
            raise RuntimeError("Cannot change model during a host operation")
        self.background_compaction.invalidate()
        self.model = model
        self.session.append_model_change(provider=model.provider, model_id=model.model_id)
        self.session.save_settings(model=model.key)

    def _build_default_request(self, messages: list[LLMMessage], cfg: AgentLoopConfig) -> LLMRequest:
        return self.context_engine.build_request(
            self.session,
            model=cfg.model,
            static_system_prompt=self.static_system_prompt,
            messages=messages,
            tools=cfg.tool_schemas(),
            cache_key=cfg.cache_key,
            thinking_level=cfg.thinking_level,
            max_output_tokens=cfg.max_output_tokens,
            temperature=cfg.temperature,
        )

    def should_compact(self) -> bool:
        return self.context_engine.should_compact(
            self.session,
            self.model,
            base_system_blocks=self.system_blocks,
            tools=[tool_to_schema(tool) for tool in self.tools],
        )

    async def compact(
        self,
        custom_instructions: str | None = None,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> CompactionEntry | None:
        """Compact active branch history into a CompactionEntry using active SummaryPolicy & contributors."""
        if self._closed:
            raise RuntimeError("Session closed")
        if self.is_running and (self._turn_scope is None or _PREPARING_TURN.get() is not self._turn_scope):
            raise RuntimeError("Cannot compact manually during an active prompt")
        if self._sync_compaction is not None:
            raise RuntimeError("A compaction is already running")
        cancel = cancel_event or asyncio.Event()
        if cancel.is_set():
            return None

        async def run() -> CompactionEntry | None:
            await self.background_compaction.close("manual_compaction")
            if cancel.is_set():
                return None
            entry = await self.context_engine.compact(
                self.session,
                self.model,
                registry=self.registry,
                api_key=self.api_key,
                base_system_blocks=self.system_blocks,
                tools=self.tool_schemas(),
                custom_instructions=custom_instructions,
                cancel_event=cancel,
            )
            if entry is not None:
                self.record_compaction(entry)
            return entry

        self._sync_cancel = cancel
        self._sync_compaction = asyncio.create_task(run(), name="stratum-foreground-compaction")
        try:
            return await self._sync_compaction
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if self._closed and not (caller and caller.cancelling()):
                return None
            raise
        finally:
            self._sync_compaction = None
            self._sync_cancel = None

    def record_compaction(self, entry: CompactionEntry) -> None:
        if self.trace is not None:
            tokens_after = estimate_context_tokens(
                self.active_messages,
                model=self.model,
                system_blocks=self.context_engine.effective_system_blocks(self.session, self.system_blocks),
                tools=self.tool_schemas(),
            )
            self.trace.record_event(
                "context_compaction",
                "harness",
                "context_compaction",
                attributes={
                    "tokens_before": entry.tokens_before,
                    "tokens_after": tokens_after,
                    "summary_policy": entry.details.get("summary_policy"),
                    "ready_at_commit": entry.details.get("ready_at_commit"),
                    "recent_budget": entry.details.get("recent_budget"),
                    "prefetch_tokens": entry.details.get("prefetch_tokens"),
                    "background_ms": entry.details.get("background_ms"),
                    "foreground_wait_ms": entry.details.get("foreground_wait_ms"),
                    "summary_prompt_tokens": entry.details.get("summary_prompt_tokens", []),
                    "summary_output_tokens": entry.details.get("summary_output_tokens", []),
                    "summary_stop_reasons": entry.details.get("summary_stop_reasons", []),
                    "summary_truncated": entry.details.get("summary_truncated"),
                    "usage": entry.usage.to_dict() if entry.usage else None,
                },
            )

    async def switch_branch(
        self,
        target_id: str,
        *,
        summarize: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> BranchSummaryEntry | None:
        """Navigate to another session tree node, optionally summarizing abandoned work."""
        if self._host_task is not None:
            raise RuntimeError("Cannot navigate during a host operation")
        await self.background_compaction.close("branch_changed")
        entry = await summarize_and_navigate(
            self.session,
            target_id,
            model=self.summary_model or self.model,
            registry=self.registry,
            api_key=self.api_key,
            summarize=summarize,
            cancel_event=cancel_event,
            policy=self.context_engine.summary_policy,
        )
        self.context_engine.refresh_contributors(self.session)
        self.hooks.run_state_restored(self)
        return entry

    def rollback(self, target_entry_id: str | None) -> Any:
        """Delegate conflict-checked state rollback to the registered RollbackProvider."""
        if self._host_task is not None:
            raise RuntimeError("Cannot roll back during a host operation")
        if self._rollback_provider is None:
            raise RuntimeError("Rollback requires a RollbackProvider attached to AgentSession.")
        result = self._rollback_provider.rollback_to(self.session, target_entry_id)
        self.background_compaction.invalidate()
        self.context_engine.refresh_contributors(self.session)
        self.hooks.run_state_restored(self)
        return result

    def cache_report(self) -> CacheSessionReport:
        """Compute prompt-cache hit rate, waste, and miss reasons for the active branch."""
        return self.context_engine.cache_report(self.session)

    def context_snapshot(self) -> ContextDiagnosticsSnapshot:
        """Inspect live context health: token budget, epoch count, prefix fingerprint, and contributor metrics."""
        return self.context_engine.snapshot(
            self.session,
            self.model,
            static_system_prompt=self.static_system_prompt,
            base_system_blocks=self.system_blocks,
            tools=[tool_to_schema(t) for t in self.tools],
        )

    def _run_recovery_verifiers(self, anchors: set[str]) -> list[RecoveryCheckResult]:
        return [verifier.inspect_recovery(self.session, anchors) for verifier in self._recovery_verifiers]

    def recovery_info(self) -> dict[str, Any] | None:
        state = self.session.run
        if not state or not state.resumable:
            return None
        entries = run_entries(self.session, state)
        tracker = restore_tracker(self.session, state, saved_limits(state))
        anchors = {entry.id for entry in entries}
        verifier_results = self._run_recovery_verifiers(anchors)
        checks_by_domain = {res.name: dict(res.checks) for res in verifier_results}
        check_labels = {res.name: res.summary_label for res in verifier_results}
        uncertain_tools = {
            tool_name
            for res in verifier_results
            if res.has_uncertain_state
            for tool_name in res.review_tools
        }
        children = {
            key: {
                "role": child["role"],
                "task": child["task"],
                "status": child["status"],
                "summary": child.get("record", {}).get("summary", child.get("summary", ""))[:600],
            }
            for key, child in self.session.children.items()
            if child["anchor"] in anchors
        }
        for child in children.values():
            if child["status"] == "running":
                child["status"] = "interrupted"
        return {
            "run_id": state.run_id,
            "status": state.status,
            "reason": state.reason,
            "goal": next(entry.message.text for entry in entries if isinstance(entry, MessageEntry)),
            "turns": tracker.turns,
            "tool_calls": tracker.tool_calls,
            "tokens": tracker.total_tokens,
            "cost_usd": tracker.total_cost_usd,
            "elapsed_sec": state.elapsed_sec,
            "limits": state.limits,
            "pending_tools": sorted(
                set(state.review_tools)
                | {call.name for call in self.session.unresolved_tools()}
            ),
            "review_tools": sorted(
                set(state.review_tools)
                | {call.name for call in self.session.unresolved_tools()}
                | uncertain_tools
            ),
            "checks": checks_by_domain,
            "check_labels": check_labels,
            "files": checks_by_domain.get("files", {}),
            "children": children,
        }

    def abandon(self) -> None:
        state = self.session.run
        if self.is_running or not state or not state.resumable:
            raise ValueError("No paused or interrupted task to abandon.")
        self.session.repair_tool_pairs()
        self.session.save_run(replace(state, status="cancelled", reason="user_abandoned"))

    def resume(
        self,
        instruction: str = "",
        *,
        cancel_event: asyncio.Event | None = None,
        new_limit: float | None = None,
    ) -> EventStream[AgentEvent, list[LLMMessage]]:
        info = self.recovery_info()
        if info is None or self.session.run is None:
            raise ValueError("No resumable task on this branch.")
        budget = extend_limit(self.session.run, new_limit) if new_limit is not None else None
        lines = [
            "Continue the interrupted task. Check current state first. Do not repeat completed operations. "
            "Verify unknown outcomes before retrying anything with side effects.",
            f"Original goal: {info['goal'][:2000]}",
            f"Uncertain tools: {info['pending_tools']}",
        ]
        checks = info.get("checks", {})
        labels = info.get("check_labels", {})
        if checks:
            for domain_name, domain_checks in checks.items():
                label = labels.get(domain_name, f"{domain_name} checks")
                lines.append(f"{label}: {domain_checks}")
        else:
            lines.append("State checks: {}")
        if info["children"]:
            lines.append(
                f"Subtasks (use delegate_task with resume_id only for unfinished work): {str(info['children'])[:4000]}"
            )
        if instruction.strip():
            lines.append(f"Updated user instructions: {instruction.strip()}")
        return self.prompt("\n".join(lines), cancel_event=cancel_event, resume_budget=budget)

    def prompt(
        self,
        text: PromptContent,
        *,
        cancel_event: asyncio.Event | None = None,
        resume_budget: BudgetConfig | None = None,
    ) -> EventStream[AgentEvent, list[LLMMessage]]:
        if self._closed:
            raise RuntimeError("Session closed")
        if (self._operation_active() or self._sync_compaction is not None
                or (self._queue.pending and self._queue.worker is not asyncio.current_task())):
            raise RuntimeError("Another prompt or manual compaction is active in this session")
        if self.model.media_fallback == "reject":
            for message in self.active_messages:
                if isinstance(message, (UserMessage, ToolResultMessage)):
                    input_blocks(message, self.model)
        if not isinstance(text, str):
            input_blocks(UserMessage(text), self.model)
        state, tracker = begin_run(self.session, self.budget_config, new_limits=resume_budget)
        if state.run_id and self._recovery_verifiers:
            anchors = {entry.id for entry in run_entries(self.session, state)}
            extra_review: set[str] = set()
            for res in self._run_recovery_verifiers(anchors):
                if res.has_uncertain_state:
                    extra_review.update(res.review_tools)
            if extra_review:
                state = replace(state, review_tools=tuple(sorted({*state.review_tools, *extra_review})))
        self.session.repair_tool_pairs()
        if state.run_id and self.trace:
            self.trace.record_event(
                "recovery",
                "harness",
                "resume",
                attributes={
                    "run_id": state.run_id,
                    "turns": tracker.turns,
                    "review_tools": state.review_tools,
                },
            )
        cancel_event = cancel_event or asyncio.Event()
        self._active_cancel = cancel_event
        self._interruption = None
        history = self.active_messages
        notices = self.jobs.pending_notifications()
        if notices:
            notice = "\n".join(self._job_notice(job) for job in notices) + "\n\n"
            text = notice + text if isinstance(text, str) else (TextContent(notice), *text)
        user_msg = UserMessage(content=text)
        inbox = SteeringInbox()
        output_budget: ToolOutputBudget | None = None
        started = False
        last_stop = ""
        charged = {
            key: Usage.from_dict(child["usage"])
            for key, child in self.session.children.items()
            if child.get("usage")
        }

        def accepted() -> None:
            if notices:
                self.jobs.acknowledge(notices)
                notices.clear()
            inbox.acknowledge(True)

        def _persist(msg: LLMMessage) -> None:
            nonlocal output_budget, last_stop, started
            preview = None
            settings = self.compaction_settings
            if settings.guard_window and isinstance(msg, UserMessage):
                self.context_engine.warm_contributors(self.session, query_hints=[msg.text])
                guard_request(
                    LLMRequest(
                        model=config.model,
                        messages=[msg],
                        tools=config.tool_schemas(),
                        system_blocks=self.context_engine.effective_system_blocks(self.session, config.system_blocks),
                    ),
                    settings,
                )
            if isinstance(msg, UserMessage):
                self.session.stage_prompt(msg, run=self.session.run if started else state, protect=settings.guard_window)
                started = True
                if not settings.guard_window:
                    self.session.finish_pending_prompt()
                    accepted()
                return
            if isinstance(msg, AssistantMessage):
                last_stop = msg.stop_reason
            if isinstance(msg, ToolResultMessage) and output_budget is not None:
                preview = output_budget.preview(msg, config.model)
            if isinstance(msg, ToolResultMessage):
                for key, child in self.session.children.items():
                    if child.get("usage"):
                        usage = Usage.from_dict(child["usage"])
                        previous = charged.get(key, Usage())
                        tracker.total_tokens += max(0, usage.total_tokens - previous.total_tokens)
                        tracker.total_cost_usd += max(0.0, usage.cost.total - previous.cost.total)
                        charged[key] = usage
            entry = self.session.append_message(msg, tool_preview=preview)
            if (isinstance(msg, ToolResultMessage) or (isinstance(msg, AssistantMessage) and msg.tool_calls)) and self.session.run:
                self.session.save_run(replace(self.session.run, elapsed_sec=tracker.elapsed_sec))
            if preview is not None and self.trace is not None and isinstance(msg, ToolResultMessage):
                self.trace.record_event(
                    "tool_output_guard",
                    "harness",
                    msg.tool_name,
                    attributes={
                        "entry_id": entry.id,
                        "original_chars": len(msg.text),
                        "visible_chars": len(preview),
                    },
                )
            if settings.guard_window and isinstance(msg, AssistantMessage) and msg.tool_calls:
                window = resolve_effective_context_window(config.model.context_window, settings)
                if window <= 0:
                    return
                used = estimate_branch_context_tokens(
                    self.session.get_branch(),
                    model=config.model,
                    system_blocks=self.context_engine.effective_system_blocks(self.session, config.system_blocks),
                    tools=config.tool_schemas(),
                    guard=True,
                )
                headroom = input_safety_limit(window, settings) - used
                output_budget = ToolOutputBudget.for_turn(window, headroom, len(msg.tool_calls))

        async def _prepare_turn(
            _messages: list[LLMMessage],
            cfg: AgentLoopConfig,
        ) -> list[LLMMessage] | PreparedTurn:
            budget = cfg.budget
            track_spend = budget is not None and (budget.max_total_tokens is not None or budget.max_cost_usd is not None)
            start = len(self.session.entries) if track_spend else None
            current = self.active_messages
            self._turn_scope = object()
            token = _PREPARING_TURN.set(self._turn_scope)
            try:
                updated = await self.hooks.run_before_turn(self, current, cfg, cancel_event=cancel_event)
            except HookExecutionError as error:
                if isinstance(error.__cause__, ContextWindowError):
                    self.session.finish_pending_prompt(rejected=True)
                    raise error.__cause__ from None
                raise
            finally:
                _PREPARING_TURN.reset(token)
                self._turn_scope = None
            messages = current if updated is None else updated
            if start is None:
                return messages
            summaries = [
                entry.usage
                for entry in self.session.entries[start:]
                if isinstance(entry, (CompactionEntry, BranchSummaryEntry)) and entry.usage is not None
            ]
            return PreparedTurn(messages, Usage.combine(summaries))

        req_builder = self.build_request or self._build_default_request
        measured_input = 0

        async def build_guarded_request(messages: list[LLMMessage], cfg: AgentLoopConfig) -> LLMRequest:
            nonlocal measured_input
            prepared = req_builder(messages, cfg)
            request = await prepared if inspect.isawaitable(prepared) else prepared
            measured_input = 0
            if self.build_request is None and messages == self.active_messages:
                measured_input = estimate_branch_context_tokens(self.session.get_branch(), model=request.model)
            try:
                guard_request(request, self.compaction_settings, measured=measured_input)
            except ContextWindowError:
                self.session.finish_pending_prompt(rejected=True)
                raise
            self.session.finish_pending_prompt()
            accepted()
            self.hooks.run_request_accepted(self)
            return request

        def guard_fallback(request: LLMRequest) -> bool:
            try:
                for message in request.messages:
                    if isinstance(message, (ToolResultMessage, UserMessage)):
                        input_blocks(message, request.model)
                measured = estimate_branch_context_tokens(self.session.get_branch(), model=request.model) if measured_input else 0
                guard_request(request, self.compaction_settings, measured=measured)
            except ValueError:
                return False
            return True

        async def _before_tool(
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
        ) -> BeforeToolCallResult | None:
            tool_obj = self.get_tool(tool_call.name)
            # Kernel Fail-Closed Recovery Invariant:
            # Any non-read-only tool listed in `state.review_tools` MUST pass explicit approval
            # before executing, even if all optional policy plugins have been unloaded.
            if tool_call.name in state.review_tools and not is_read_only_tool(tool_obj):
                if self.policy_guard is not None and hasattr(self.policy_guard, "review_interrupted"):
                    fn = self.policy_guard.review_interrupted
                    sig = inspect.signature(fn)
                    kwargs: dict[str, Any] = {"tool": tool_obj} if "tool" in sig.parameters else {}
                    decision = await fn(tool_call, **kwargs)
                    if decision is not None:
                        return decision
                elif self._approval_callback is not None:
                    reason = "Previous operation interrupted. Verify its effects before approving another call."
                    approved = await _invoke_approval(
                        self._approval_callback,
                        ApprovalRequest(
                            tool_name=tool_call.name,
                            arguments=dict(tool_call.arguments),
                            reason=reason,
                        ),
                    )
                    if not approved:
                        return BeforeToolCallResult.deny(f"User denied tool call: {reason}")
                else:
                    return BeforeToolCallResult.require_approval(
                        "Check the previous interrupted operation before retrying."
                    )
            return await self.hooks.run_before_tool(assistant_msg, tool_call)

        async def _after_tool(
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
            result: AgentToolResult,
        ) -> AfterToolCallResult | None:
            return await self.hooks.run_after_tool(assistant_msg, tool_call, result)

        run_tools = self._tool_catalog.snapshot()
        config = AgentLoopConfig(
            model=self.model,
            system_blocks=list(self.system_blocks),
            tools=run_tools,
            tool_router=self._tool_router,
            registry=self.registry,
            api_key=self.api_key,
            cache_key=self.session.header.id,
            cache_retention=self.cache_retention,
            thinking_level=self.thinking_level,
            tool_execution_mode=self.tool_execution_mode,
            max_turns=tracker.config.max_turns,
            budget=tracker.config,
            budget_tracker=tracker,
            stage_tool_result=self.session.stage_tool_result,
            retry_config=self.retry_config,
            fallback_models=self.fallback_models,
            fallback_guard=guard_fallback,
            build_request=build_guarded_request if self.compaction_settings.guard_window else req_builder,
            prepare_next_turn=_prepare_turn,
            before_tool_call=_before_tool,
            after_tool_call=_after_tool,
            on_message_complete=_persist,
            take_steering=inbox.take,
            has_steering=inbox.waiting,
            llm_timeout_sec=self.llm_timeout_sec,
            tool_timeout_sec=self.tool_timeout_sec,
            trace=self.trace,
        )

        def release_inbox() -> None:
            inbox.close()
            if self._inbox is inbox:
                self._inbox = None
                self._active_cancel = None

        async def finish(completed: bool) -> None:
            release_inbox()
            self.session.finish_pending_prompt()
            current = self.session.run
            if started and current and current.status == "running":
                if tracker.stop_reason:
                    final = replace(current, status="budget_exhausted", reason=tracker.stop_reason)
                elif completed:
                    final = replace(current, status="completed", review_tools=())
                elif self._interruption:
                    final = replace(current, status="interrupted", reason=self._interruption)
                elif cancel_event.is_set() or last_stop == "aborted" or ((task := asyncio.current_task()) and task.cancelling()):
                    final = replace(current, status="paused", reason="cancelled")
                else:
                    final = replace(current, status="interrupted", reason=last_stop or "request_failed")
                self.session.save_run(replace(final, elapsed_sec=tracker.elapsed_sec))
                if self.trace and final.status != "completed":
                    self.trace.record_event(
                        "recovery",
                        "harness",
                        final.status,
                        attributes={
                            "run_id": final.run_id,
                            "reason": final.reason,
                            "elapsed_sec": tracker.elapsed_sec,
                        },
                    )
            await self.background_compaction.finish_prompt(
                self,
                config,
                completed and not self._closed and not cancel_event.is_set(),
            )

        self._inbox = inbox
        stream = agent_loop(
            [user_msg],
            history,
            config,
            cancel_event=cancel_event,
            on_finish=finish,
        )
        stream.add_done_callback(release_inbox)
        self._active_streams.add(stream)
        return stream

    def cumulative_usage(self, *, include_subagents: bool = False) -> Usage:
        """Sum active branch usage and discarded work, optionally including the shared ledger."""
        usages = self.session.detached_usage
        usages.extend(self.background_compaction.pending_usage)
        for entry in self.session.get_branch():
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usages.append(entry.message.usage)
            elif isinstance(entry, (CompactionEntry, BranchSummaryEntry)) and entry.usage is not None:
                usages.append(entry.usage)
        if include_subagents:
            usages.append(self.usage_ledger.total())
        return Usage.combine(usages)
