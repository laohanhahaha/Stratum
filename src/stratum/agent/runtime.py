"""High-level AgentSession coordinating SessionManager, ContextEngine, CodeIntel, and AgentLoop."""

from __future__ import annotations

import asyncio
import platform
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.stream import EventStream
from stratum.ai.types import (
    AssistantMessage,
    CacheBreakpoint,
    CacheRetention,
    CostBreakdown,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    ThinkingLevel,
    ToolCallContent,
    Usage,
    UserMessage,
)
from stratum.codeintel.repo_map import build_repo_map
from stratum.context.cache_stats import CacheSessionReport, analyze_session_cache
from stratum.context.compaction import (
    CompactionSettings,
    compute_compaction_threshold,
    prepare_compaction,
    resolve_effective_context_window,
    run_compaction,
)
from stratum.context.file_tracker import FileVersionTracker
from stratum.context.observation_masker import MaskingPolicy, plan_epoch_collapse
from stratum.context.prefix_builder import (
    PrefixLayoutConfig,
    build_cache_aware_request,
    compute_prefix_fingerprint,
)
from stratum.context.token_counter import estimate_branch_context_tokens
from stratum.recovery.checkpoint import CheckpointManager, RollbackResult
from stratum.session.branch import summarize_and_navigate
from stratum.session.entries import (
    BranchSummaryEntry,
    CompactionEntry,
    EpochCollapseEntry,
    MessageEntry,
)
from stratum.session.store import SessionManager
from stratum.skills.loader import SkillRegistry

from .budget import BudgetConfig
from .hooks import (
    CallbackHook,
    CheckpointHook,
    ContextGovernanceHook,
    HarnessHook,
    HookPipeline,
    PolicyHook,
    UsageLedger,
)
from .loop import agent_loop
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
    ToolExecutionMode,
    tool_to_schema,
)

if TYPE_CHECKING:
    from stratum.policy.guard import WorkspacePolicyGuard
    from stratum.tools.plan import PlanTracker

_OS_HINT = (
    "Host OS is Windows: use cross-platform commands (e.g. 'python -m pytest -q') "
    "and avoid Unix-only shell syntax like '2>/dev/null' or 'tail'."
    if platform.system() == "Windows"
    else f"Host OS is {platform.system()}."
)

DEFAULT_SYSTEM_PROMPT = (
    "You are stratum, a precise coding agent working in a local repository. "
    "Use tools to inspect files before editing, keep changes minimal and verified, "
    f"and explain concrete results concisely. {_OS_HINT}"
)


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
    policy_guard: WorkspacePolicyGuard | None
    skill_registry: SkillRegistry | None
    usage_ledger: UsageLedger
    get_leaf_id: Callable[[], str | None]
    capture_checkpoint: Callable[[str, str | None], None]
    trace: TraceRecorder | None = None


@dataclass(frozen=True, slots=True)
class ContextDiagnosticsSnapshot:
    estimated_tokens: int
    context_window: int
    tracked_files: int
    modified_files: tuple[str, ...]
    stale_read_count: int
    epoch_collapses: int
    compactions: int
    repo_map_injected: bool
    skills_discovered: int
    prefix_fingerprint: str
    compaction_threshold: int = 0


class AgentSession:
    """Persistent coding agent session backed by tree SessionManager and cache-aware ContextEngine."""

    def __init__(
        self,
        *,
        model: ModelSpec,
        session: SessionManager | None = None,
        tools: Sequence[AgentTool] = (),
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        registry: ProviderRegistry = DEFAULT_REGISTRY,
        api_key: str | None = None,
        cache_retention: CacheRetention = "short",
        thinking_level: ThinkingLevel = "off",
        tool_execution_mode: ToolExecutionMode = "sequential",
        max_turns: int = 40,
        budget_config: BudgetConfig | None = None,
        retry_config: RetryConfig | None = None,
        fallback_models: Sequence[ModelSpec] = (),
        policy_guard: WorkspacePolicyGuard | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        skill_registry: SkillRegistry | None = None,
        plan_tracker: PlanTracker | None = None,
        compaction_settings: CompactionSettings | None = None,
        masking_policy: MaskingPolicy | None = None,
        prefix_config: PrefixLayoutConfig | None = None,
        inject_repo_map: bool = False,
        repo_map_max_tokens: int = 1_200,
        summary_model: ModelSpec | None = None,
        build_request: BuildRequestHook | None = None,
        before_tool_call: BeforeToolCallHook | None = None,
        after_tool_call: AfterToolCallHook | None = None,
        hooks: Sequence[HarnessHook] = (),
        usage_ledger: UsageLedger | None = None,
        trace: TraceRecorder | None = None,
    ) -> None:
        self.model = model
        self.summary_model = summary_model
        self.compaction_settings = compaction_settings or CompactionSettings()
        self.masking_policy = masking_policy or MaskingPolicy()
        self.prefix_config = prefix_config or PrefixLayoutConfig(cache_retention=cache_retention)
        self.budget_config = budget_config or BudgetConfig(max_turns=max_turns)
        self.retry_config = retry_config
        self.fallback_models = tuple(fallback_models)
        self.policy_guard = policy_guard
        self.checkpoint_manager = checkpoint_manager
        self.skill_registry = skill_registry
        self.plan_tracker = plan_tracker
        self._frozen_skill_catalog: str = skill_registry.render_catalog() if skill_registry is not None else ""
        self.inject_repo_map = inject_repo_map
        self.repo_map_max_tokens = repo_map_max_tokens
        self.session = session or SessionManager.in_memory()
        self.tools = list(tools)
        self.static_system_prompt = system_prompt
        self.system_blocks = [
            SystemBlock(
                text=system_prompt,
                cache_breakpoint=CacheBreakpoint(zone="static_prefix", ttl="short"),
            )
        ]
        self._frozen_repo_map: str | None = None
        self.registry = registry
        self.api_key = api_key
        self.cache_retention: CacheRetention = cache_retention
        self.thinking_level: ThinkingLevel = thinking_level
        self.tool_execution_mode: ToolExecutionMode = tool_execution_mode
        self.max_turns = max_turns
        self.build_request = build_request
        self.before_tool_call = before_tool_call
        self.after_tool_call = after_tool_call
        self.usage_ledger = usage_ledger or UsageLedger()
        self.trace = trace

        # Assemble ordered HookPipeline from built-in policies + caller hooks
        initial_hooks: list[HarnessHook] = [ContextGovernanceHook()]
        if policy_guard is not None:
            initial_hooks.append(PolicyHook(policy_guard))
        if before_tool_call is not None or after_tool_call is not None:
            initial_hooks.append(
                CallbackHook(
                    before_tool_call=before_tool_call,
                    after_tool_call=after_tool_call,
                )
            )
        if checkpoint_manager is not None:
            initial_hooks.append(CheckpointHook(checkpoint_manager, lambda: self.session.leaf_id))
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
                status="blocked" if outcome == "blocked" else "ok",
                duration_ms=duration_ms,
                error=str(attrs["reason"]) if outcome == "blocked" and attrs.get("reason") else None,
                attributes={"phase": phase, "outcome": outcome, **attrs},
            )

        self.hooks = HookPipeline(initial_hooks, on_hook_decision=_on_hook_decision)
        self.hooks.run_setup(self)

    def add_hook(self, hook: HarnessHook) -> None:
        """Register a HarnessHook dynamically and invoke its `on_setup` hook."""
        self.hooks.add(hook)
        hook.on_setup(self)

    def remove_hook(self, name: str) -> bool:
        """Unregister a HarnessHook by name."""
        return self.hooks.remove(name)

    def append_static_guidance(self, text: str) -> None:
        """Idempotently append static policy/guidance text into Zone A without breaking cache layout."""
        snippet = text.strip()
        if not snippet or snippet in self.static_system_prompt:
            return
        self.static_system_prompt = f"{self.static_system_prompt}\n\n{snippet}"
        self.system_blocks = [
            SystemBlock(
                text=self.static_system_prompt,
                cache_breakpoint=CacheBreakpoint(zone="static_prefix", ttl="short"),
            )
        ]

    def runtime_context(self) -> RuntimeContext:
        """Expose a narrow read-only RuntimeContext facade to extensions/subagents."""

        def _capture_checkpoint(path: str, anchor_entry_id: str | None) -> None:
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.capture_before_write(path, anchor_entry_id=anchor_entry_id)

        return RuntimeContext(
            cwd=Path(self.session.header.cwd),
            model=self.model,
            registry=self.registry,
            api_key=self.api_key,
            cache_retention=self.cache_retention,
            thinking_level=self.thinking_level,
            retry_config=self.retry_config,
            fallback_models=self.fallback_models,
            get_tools=lambda: tuple(self.tools),
            policy_guard=self.policy_guard,
            skill_registry=self.skill_registry,
            usage_ledger=self.usage_ledger,
            get_leaf_id=lambda: self.session.leaf_id,
            capture_checkpoint=_capture_checkpoint,
            trace=self.trace,
        )

    @property
    def active_messages(self) -> list[LLMMessage]:
        return self.session.build_active_messages()

    @property
    def plan_mode(self) -> bool:
        return bool(self.policy_guard.plan_mode) if self.policy_guard is not None else False

    def set_plan_mode(self, enabled: bool) -> bool:
        """Toggle read-only Plan Mode gate; switching Plan -> Build marks the current plan approved."""
        if self.policy_guard is not None:
            self.policy_guard.plan_mode = enabled
        if self.plan_tracker is not None and not enabled and self.plan_tracker.steps:
            self.plan_tracker.approved = True
        return self.plan_mode

    def _ensure_frozen_repo_map(
        self,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        """
        Compute the opening RepoMap once at session startup and keep Zone B byte-stable
        across the session (Prefix Freeze). Updated focus-weighted maps are injected
        programmatically into post-compaction context rather than mutating Zone B.
        """
        if not self.inject_repo_map:
            return []
        if self._frozen_repo_map is None or force_refresh:
            cwd = Path(self.session.header.cwd)
            if cwd.exists():
                branch = self.session.get_branch()
                tracker = FileVersionTracker.from_branch(branch)
                focus = tracker.read_paths()
                hints = list(query_hints)
                if not hints:
                    for entry in branch:
                        if (
                            isinstance(entry, MessageEntry)
                            and isinstance(entry.message, UserMessage)
                            and entry.message.text.strip()
                        ):
                            hints.append(entry.message.text)
                            break
                res = build_repo_map(
                    cwd,
                    max_tokens=self.repo_map_max_tokens,
                    focus_files=focus,
                    query_hints=hints,
                )
                self._frozen_repo_map = res.text
        return [self._frozen_repo_map] if self._frozen_repo_map else []

    def refresh_repo_map(self) -> str | None:
        blocks = self._ensure_frozen_repo_map(force_refresh=True)
        return blocks[0] if blocks else None

    def set_model(self, model: ModelSpec) -> None:
        self.model = model
        self.session.append_model_change(provider=model.provider, model_id=model.model_id)

    def _zone_b_blocks(
        self,
        *,
        force_refresh_repo_map: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        blocks: list[str] = []
        if self._frozen_skill_catalog:
            blocks.append(self._frozen_skill_catalog)
        blocks.extend(
            self._ensure_frozen_repo_map(
                force_refresh=force_refresh_repo_map,
                query_hints=query_hints,
            )
        )
        return blocks

    def _effective_system_blocks(self) -> list[SystemBlock]:
        blocks = list(self.system_blocks)
        for text in self._zone_b_blocks(force_refresh_repo_map=False):
            if text.strip():
                blocks.append(SystemBlock(text=text))
        return blocks

    def _build_default_request(self, messages: list[LLMMessage], cfg: AgentLoopConfig) -> LLMRequest:
        hints = (
            [m.text for m in messages[:2] if isinstance(m, UserMessage) and m.text.strip()]
            if self._frozen_repo_map is None
            else []
        )
        semi_static = self._zone_b_blocks(force_refresh_repo_map=False, query_hints=hints)
        return build_cache_aware_request(
            model=cfg.model,
            static_system_prompt=self.static_system_prompt,
            semi_static_blocks=semi_static,
            messages=messages,
            tools=[tool_to_schema(t) for t in cfg.tools],
            cache_key=cfg.cache_key,
            thinking_level=cfg.thinking_level,
            max_output_tokens=cfg.max_output_tokens,
            temperature=cfg.temperature,
            config=self.prefix_config,
        )

    def maybe_collapse_epoch(self, *, current_time_ms: int | None = None) -> EpochCollapseEntry | None:
        """Apply a cost-break-even, telemetry-aware Epoch observation collapse if justified."""
        branch = self.session.get_branch()
        effective_window = resolve_effective_context_window(
            self.model.context_window,
            self.compaction_settings,
        )
        compaction_threshold = compute_compaction_threshold(
            self.model.context_window,
            self.compaction_settings,
        )
        remaining_turns: int | None = None
        if self.budget_config.max_turns is not None and self.budget_config.max_turns > 0:
            assistant_turns = sum(
                1
                for e in branch
                if isinstance(e, MessageEntry)
                and isinstance(e.message, AssistantMessage)
                and e.message.stop_reason not in ("error", "aborted")
            )
            remaining_turns = max(1, self.budget_config.max_turns - assistant_turns)

        effective_retention: CacheRetention = (
            self.prefix_config.cache_retention if self.prefix_config.cache_aware else "none"
        )
        plan = plan_epoch_collapse(
            branch,
            policy=self.masking_policy,
            current_time_ms=current_time_ms,
            model_cost=self.model.cost,
            context_window=effective_window,
            compaction_threshold=compaction_threshold if compaction_threshold > 0 else None,
            provider=self.model.provider,
            cache_retention=effective_retention,
            remaining_turns=remaining_turns,
        )
        if plan is None:
            return None
        entry = self.session.append_epoch_collapse(
            epoch_id=plan.epoch_id,
            boundary_entry_id=plan.boundary_entry_id,
            collapsed=plan.collapsed,
            tokens_saved=plan.tokens_saved,
        )
        # Keep Zone B strictly frozen so Zone A + Zone B stay 100% cache-warm.
        return entry

    async def compact(
        self,
        custom_instructions: str | None = None,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> CompactionEntry | None:
        """Compact active branch history into a CompactionEntry with optional programmatic RepoMap refresh."""
        branch = self.session.get_branch()
        tool_schemas = [tool_to_schema(t) for t in self.tools]
        effective_sys = self._effective_system_blocks()
        prep = prepare_compaction(
            branch,
            self.compaction_settings,
            system_blocks=effective_sys,
            tools=tool_schemas,
        )
        if prep is None:
            return None
        result = await run_compaction(
            prep,
            model=self.summary_model or self.model,
            registry=self.registry,
            api_key=self.api_key,
            settings=self.compaction_settings,
            custom_instructions=custom_instructions,
            cancel_event=cancel_event,
        )

        details = dict(result.details)
        should_inject_map = (
            self.compaction_settings.inject_repo_map_on_compaction
            if self.compaction_settings.inject_repo_map_on_compaction is not None
            else self.inject_repo_map
        )
        if should_inject_map:
            cwd = Path(self.session.header.cwd)
            if cwd.exists():
                tracker = FileVersionTracker.from_branch(branch)
                focus: list[str] = []
                seen: set[str] = set()
                for path in (
                    *prep.file_ops.sorted_modified(),
                    *tracker.modified_paths(),
                    *prep.file_ops.sorted_read_only(),
                    *tracker.read_paths(),
                ):
                    if path and path not in seen:
                        seen.add(path)
                        focus.append(path)
                rmap = build_repo_map(cwd, max_tokens=self.repo_map_max_tokens, focus_files=focus)
                if rmap.files_indexed > 0:
                    details["repo_map"] = rmap.text
                    details["repo_map_tokens"] = rmap.estimated_tokens
                    details["repo_map_focus_files"] = focus[:20]

        # Zone B stays strictly frozen across compaction so Zone A + Zone B remain cache-warm;
        # the programmatically refreshed RepoMap lives inside the post-compaction recovery context.
        entry = self.session.append_compaction(
            summary=result.summary,
            first_kept_entry_id=result.first_kept_entry_id,
            tokens_before=result.tokens_before,
            details=details,
            usage=result.usage,
        )
        return entry

    async def switch_branch(
        self,
        target_id: str,
        *,
        summarize: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> BranchSummaryEntry | None:
        """Navigate to another session tree node, optionally summarizing abandoned work."""
        entry = await summarize_and_navigate(
            self.session,
            target_id,
            model=self.summary_model or self.model,
            registry=self.registry,
            api_key=self.api_key,
            summarize=summarize,
            cancel_event=cancel_event,
        )
        self._ensure_frozen_repo_map(force_refresh=True)
        return entry

    def rollback(self, target_entry_id: str | None) -> RollbackResult:
        """Atomically roll back both disk file changes and session tree position to `target_entry_id`."""
        if self.checkpoint_manager is None:
            raise RuntimeError("Rollback requires a CheckpointManager attached to AgentSession.")
        result = self.checkpoint_manager.rollback_to(self.session, target_entry_id)
        self._ensure_frozen_repo_map(force_refresh=True)
        return result

    def cache_report(self) -> CacheSessionReport:
        """Compute prompt-cache hit rate, waste, and miss reasons for the active branch."""
        return analyze_session_cache(self.session.get_branch())

    def context_snapshot(self) -> ContextDiagnosticsSnapshot:
        """Inspect live context health: token budget, stale reads, epoch count, and prefix fingerprint."""
        branch = self.session.get_branch()
        tracker = FileVersionTracker.from_branch(branch)
        tool_schemas = [tool_to_schema(t) for t in self.tools]
        effective_sys = self._effective_system_blocks()
        est = estimate_branch_context_tokens(branch, system_blocks=effective_sys, tools=tool_schemas)
        effective_window = resolve_effective_context_window(
            self.model.context_window,
            self.compaction_settings,
        )
        compaction_threshold = compute_compaction_threshold(
            self.model.context_window,
            self.compaction_settings,
        )
        req = build_cache_aware_request(
            model=self.model,
            static_system_prompt=self.static_system_prompt,
            semi_static_blocks=self._zone_b_blocks(force_refresh_repo_map=False),
            messages=self.active_messages,
            tools=tool_schemas,
            cache_key=self.session.header.id,
            config=self.prefix_config,
        )
        return ContextDiagnosticsSnapshot(
            estimated_tokens=est,
            context_window=effective_window,
            tracked_files=len(tracker.files),
            modified_files=tuple(tracker.modified_paths()),
            stale_read_count=len(tracker.find_stale_reads()),
            epoch_collapses=sum(1 for e in branch if isinstance(e, EpochCollapseEntry)),
            compactions=sum(1 for e in branch if isinstance(e, CompactionEntry)),
            repo_map_injected=self.inject_repo_map and self._frozen_repo_map is not None,
            skills_discovered=len(self.skill_registry) if self.skill_registry is not None else 0,
            prefix_fingerprint=compute_prefix_fingerprint(req)[:12],
            compaction_threshold=compaction_threshold,
        )

    def prompt(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> EventStream[AgentEvent, list[LLMMessage]]:
        history = self.active_messages
        user_msg = UserMessage(content=text)

        def _persist(msg: LLMMessage) -> None:
            self.session.append_message(msg)

        async def _prepare_turn(
            messages: list[LLMMessage],
            cfg: AgentLoopConfig,
        ) -> list[LLMMessage] | None:
            return await self.hooks.run_before_turn(self, messages, cfg, cancel_event=cancel_event)

        req_builder = self.build_request or self._build_default_request

        async def _before_tool(
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
        ) -> BeforeToolCallResult | None:
            return await self.hooks.run_before_tool(assistant_msg, tool_call)

        async def _after_tool(
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
            result: AgentToolResult,
        ) -> AfterToolCallResult | None:
            return await self.hooks.run_after_tool(assistant_msg, tool_call, result)

        config = AgentLoopConfig(
            model=self.model,
            system_blocks=list(self.system_blocks),
            tools=list(self.tools),
            registry=self.registry,
            api_key=self.api_key,
            cache_key=self.session.header.id,
            cache_retention=self.cache_retention,
            thinking_level=self.thinking_level,
            tool_execution_mode=self.tool_execution_mode,
            max_turns=self.max_turns,
            budget=self.budget_config,
            retry_config=self.retry_config,
            fallback_models=self.fallback_models,
            build_request=req_builder,
            prepare_next_turn=_prepare_turn,
            before_tool_call=_before_tool,
            after_tool_call=_after_tool,
            on_message_complete=_persist,
            trace=self.trace,
        )
        return agent_loop([user_msg], history, config, cancel_event=cancel_event)

    def cumulative_usage(self, *, include_subagents: bool = False) -> Usage:
        """Sum token usage and costs on the current branch (optionally including shared UsageLedger)."""
        in_tok = out_tok = cache_r = cache_w = reason = 0
        c_in = c_out = c_cr = c_cw = 0.0
        for entry in self.session.get_branch():
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                u = entry.message.usage
                in_tok += u.input_tokens
                out_tok += u.output_tokens
                cache_r += u.cache_read_tokens
                cache_w += u.cache_write_tokens
                reason += u.reasoning_tokens
                c_in += u.cost.input
                c_out += u.cost.output
                c_cr += u.cost.cache_read
                c_cw += u.cost.cache_write
        if include_subagents:
            ext = self.usage_ledger.total()
            in_tok += ext.input_tokens
            out_tok += ext.output_tokens
            cache_r += ext.cache_read_tokens
            cache_w += ext.cache_write_tokens
            reason += ext.reasoning_tokens
            c_in += ext.cost.input
            c_out += ext.cost.output
            c_cr += ext.cost.cache_read
            c_cw += ext.cost.cache_write
        return Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cache_r,
            cache_write_tokens=cache_w,
            reasoning_tokens=reason,
            cost=CostBreakdown(input=c_in, output=c_out, cache_read=c_cr, cache_write=c_cw),
        )
