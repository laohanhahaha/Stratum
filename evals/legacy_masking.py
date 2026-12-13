"""Frozen historical comparators for reproducing the masking ablations, outside the runtime."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from stratum.agent import AgentLoopConfig, AgentSession, BaseHarnessHook
from stratum.ai.types import (
    AssistantMessage,
    CacheRetention,
    LLMMessage,
    ModelCost,
    ToolResultMessage,
    now_ms,
)
from stratum.context.cache_stats import DEFAULT_CACHE_TTL_MS
from stratum.context.compaction import (
    compute_compaction_threshold,
    default_compaction_ratio,
    resolve_effective_context_window,
)
from stratum.context.file_tracker import FileVersionTracker
from stratum.context.token_counter import estimate_message_tokens, estimate_text_tokens
from stratum.session.entries import (
    CollapsedRef,
    CompactionEntry,
    EpochCollapseEntry,
    MessageEntry,
    SessionEntry,
)
from stratum.session.store import SessionManager


class LegacyMaskingHook(BaseHarnessHook):
    name = "legacy_masking"
    priority = 21

    def __init__(self, policy: MaskingPolicy) -> None:
        self.policy = policy

    async def before_turn(
        self, session: AgentSession, messages: list[LLMMessage], config: AgentLoopConfig, *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        branch = session.session.get_branch()
        if not branch or isinstance(branch[-1], CompactionEntry):
            return None
        remaining = None
        if config.max_turns:
            used = sum(
                isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage)
                and entry.message.stop_reason not in ("error", "aborted") for entry in branch
            )
            remaining = max(1, config.max_turns - used)
        settings = session.compaction_settings
        plan = plan_epoch_collapse(
            branch, policy=self.policy, model_cost=config.model.cost,
            context_window=resolve_effective_context_window(config.model.context_window, settings),
            compaction_threshold=compute_compaction_threshold(config.model.context_window, settings) or None,
            provider=config.model.provider, remaining_turns=remaining,
            cache_retention=session.prefix_config.cache_retention if session.prefix_config.cache_aware else "none",
            available_tools=[tool.name for tool in config.tools],
        )
        if plan is None:
            return None
        append_legacy_epoch(session.session, plan)
        return session.active_messages


def append_legacy_epoch(session: SessionManager, plan: EpochCollapsePlan) -> None:
    session.append_epoch_collapse(
        epoch_id=plan.epoch_id, boundary_entry_id=plan.boundary_entry_id,
        collapsed=plan.collapsed, tokens_saved=plan.tokens_saved,
    )


@dataclass(frozen=True, slots=True)
class MaskingPolicy:
    enabled: bool = True
    protect_recent_turns: int = 2
    verbose_log_token_threshold: int = 800
    epoch_reclaim_threshold_tokens: int = 2_500
    ttl_expired_reclaim_threshold_tokens: int = 600
    # Explicit idle TTL (ms) after which cache is treated as expired for free cleanup.
    # When None, uses provider-aware defaults (Anthropic 5m, OpenAI 10m, long retention 1h;
    # None for DeepSeek/Gemini/unknown providers to avoid speculatively busting warm cache).
    cache_ttl_ms: int | None = None
    # Cost-break-even gating: during hot cache, only collapse when amortized cache-read savings
    # over the effective horizon exceed the prefix-invalidation reset cost, or when active
    # context enters the pre-compaction pressure band.
    cost_aware_breakeven: bool = True
    amortize_horizon_turns: int = 8
    # Conservative fallback (miss_price / hit_price) ratio when a model is unlisted in MODEL_CATALOG
    # (zero configured cost) yet live API usage reports active cache_read/cache_write tokens.
    fallback_cache_discount_ratio: float = 4.0
    # Optional explicit context pressure override; when None, derived from tiered compaction threshold.
    context_pressure_ratio: float | None = None
    soft_context_ceiling_tokens: int | None = None
    # When True (used only by the naive_per_turn_masking ablation baseline), aggressively
    # collapses even non-stale `read` outputs outside recent turns to demonstrate cache busting.
    collapse_non_stale_reads: bool = False


@dataclass(frozen=True, slots=True)
class EpochCollapsePlan:
    epoch_id: int
    boundary_entry_id: str
    collapsed: tuple[CollapsedRef, ...]
    tokens_saved: int
    triggered_by: Literal["reclaim_threshold", "ttl_expired", "context_pressure"]


@dataclass(frozen=True, slots=True)
class _LiveCacheTelemetry:
    status: Literal["active", "inactive", "unknown"]
    observed_miss_to_hit_ratio: float | None = None


def resolve_cache_ttl_ms(
    *,
    provider: str | None = None,
    cache_retention: CacheRetention = "short",
    policy_ttl_ms: int | None = None,
) -> int | None:
    """
    Resolve effective idle cache TTL in milliseconds without blindly assuming 5 minutes
    for providers with longer/server-managed disk caches (e.g., DeepSeek, Gemini, custom proxies).
    """
    if policy_ttl_ms is not None:
        return policy_ttl_ms if policy_ttl_ms > 0 else None
    if cache_retention == "none":
        return None
    if cache_retention == "long":
        return 60 * 60 * 1000
    prov = (provider or "").lower()
    if prov == "anthropic":
        return DEFAULT_CACHE_TTL_MS
    if prov == "openai":
        return 10 * 60 * 1000
    return None


def _observe_live_cache_telemetry(active: Sequence[SessionEntry]) -> _LiveCacheTelemetry:
    """
    Inspect real provider Usage feedback on active turns so unlisted/custom models still get
    automatic cache protection when `cache_read_tokens > 0`, and truly uncached endpoints can
    reclaim stale observations without paying an imaginary cache-reset penalty.
    """
    turns_with_real_prompt = 0
    saw_cache_activity = False
    observed_ratio: float | None = None

    for entry in active:
        if not isinstance(entry, MessageEntry) or not isinstance(entry.message, AssistantMessage):
            continue
        msg = entry.message
        if msg.stop_reason in ("error", "aborted"):
            continue
        usage = msg.usage
        if usage.cache_read_tokens > 0 or usage.cache_write_tokens > 0:
            saw_cache_activity = True
            paid_tokens = usage.input_tokens + usage.cache_write_tokens
            if (
                usage.cache_read_tokens > 0
                and usage.cost.cache_read > 0.0
                and paid_tokens > 0
                and (usage.cost.input + usage.cost.cache_write) > 0.0
            ):
                hit_rate = usage.cost.cache_read / usage.cache_read_tokens
                miss_rate = (usage.cost.input + usage.cost.cache_write) / paid_tokens
                if hit_rate > 0.0 and miss_rate > hit_rate:
                    observed_ratio = miss_rate / hit_rate
        if usage.prompt_tokens >= 1024:
            turns_with_real_prompt += 1

    if saw_cache_activity:
        return _LiveCacheTelemetry(status="active", observed_miss_to_hit_ratio=observed_ratio)
    if turns_with_real_prompt >= 2:
        return _LiveCacheTelemetry(status="inactive")
    return _LiveCacheTelemetry(status="unknown")


def _active_entries_since_compaction(branch: Sequence[SessionEntry]) -> list[SessionEntry]:
    if not branch:
        return []
    last_comp_idx = -1
    for idx, entry in enumerate(branch):
        if isinstance(entry, CompactionEntry):
            last_comp_idx = idx
    if last_comp_idx < 0:
        return list(branch)

    comp = branch[last_comp_idx]
    assert isinstance(comp, CompactionEntry)
    first_kept_idx = next(
        (i for i, e in enumerate(branch[:last_comp_idx]) if e.id == comp.first_kept_entry_id),
        None,
    )
    active: list[SessionEntry] = []
    if first_kept_idx is not None:
        active.extend(branch[first_kept_idx:last_comp_idx])
    active.extend(branch[last_comp_idx + 1 :])
    return active


def _recent_protected_entry_ids(active: Sequence[SessionEntry], protect_recent_turns: int) -> set[str]:
    """Protect all entries belonging to the most recent N assistant/user turns."""
    if protect_recent_turns <= 0:
        return set()
    protected: set[str] = set()
    turns_seen = 0
    for entry in reversed(active):
        protected.add(entry.id)
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
            turns_seen += 1
            if turns_seen >= protect_recent_turns:
                break
    return protected


def _latest_assistant_timestamp(active: Sequence[SessionEntry]) -> int | None:
    for entry in reversed(active):
        if (
            isinstance(entry, MessageEntry)
            and isinstance(entry.message, AssistantMessage)
            and entry.message.stop_reason not in ("error", "aborted")
        ):
            return entry.message.timestamp
    return None


def compute_breakeven_reclaim_tokens(
    *,
    invalidated_prefix_tokens: int,
    model_cost: ModelCost,
    amortize_horizon_turns: int = 8,
) -> int:
    """
    Minimum tokens that must be reclaimed to break even on a hot-cache prefix invalidation:
        reset_cost = invalidated_prefix_tokens * (c_miss - c_hit)
        future_savings = amortize_horizon_turns * reclaimed_tokens * c_hit
    """
    c_hit = model_cost.cache_read
    c_miss = max(model_cost.input, model_cost.cache_write)
    if c_hit <= 0.0 or c_miss <= c_hit or invalidated_prefix_tokens <= 0:
        return 0
    horizon = max(1, amortize_horizon_turns)
    return int((invalidated_prefix_tokens * (c_miss - c_hit)) / (horizon * c_hit))


def plan_epoch_collapse(
    branch: Sequence[SessionEntry],
    *,
    policy: MaskingPolicy | None = None,
    current_time_ms: int | None = None,
    model_cost: ModelCost | None = None,
    context_window: int | None = None,
    compaction_threshold: int | None = None,
    provider: str | None = None,
    cache_retention: CacheRetention = "short",
    remaining_turns: int | None = None,
    available_tools: Collection[str] | None = None,
) -> EpochCollapsePlan | None:
    """
    Evaluate whether accumulated stale reads and verbose tool outputs justify an Epoch boundary.
    Returns None on normal hot-cache turns below threshold so the prompt prefix stays byte-stable.
    """
    cfg = policy or MaskingPolicy()
    if not cfg.enabled or not branch:
        return None

    has_recall_tool = True if available_tools is None else ("session_recall" in available_tools)
    has_skill_load_tool = True if available_tools is None else ("skill_load" in available_tools)

    def _recall_suffix(entry_id: str, *, verb: str = "retrieve verbatim via") -> str:
        if has_recall_tool:
            return f"{verb} session_recall(entry_id={entry_id!r})"
        return f"full output preserved in session entry {entry_id!r}"

    active = _active_entries_since_compaction(branch)
    if not active:
        return None

    already_collapsed: set[str] = set()
    latest_epoch_id = 0
    for entry in active:
        if isinstance(entry, EpochCollapseEntry):
            latest_epoch_id = max(latest_epoch_id, entry.epoch_id)
            for ref in entry.collapsed:
                already_collapsed.add(ref.entry_id)

    protected_ids = _recent_protected_entry_ids(active, cfg.protect_recent_turns)
    tracker = FileVersionTracker.from_branch(branch)
    stale_by_id = {cand.entry_id: cand for cand in tracker.find_stale_reads()}

    # Track the latest successful skill_load entry per skill_name so duplicate loads can be superseded
    latest_skill_load_id: dict[str, str] = {}
    for entry in active:
        if (
            isinstance(entry, MessageEntry)
            and isinstance(entry.message, ToolResultMessage)
            and not entry.message.is_error
            and entry.message.tool_name == "skill_load"
        ):
            sname = entry.message.details.get("skill_name")
            if isinstance(sname, str) and sname:
                latest_skill_load_id[sname] = entry.id

    candidates: list[CollapsedRef] = []
    tokens_saved = 0
    last_candidate_boundary: str | None = None
    earliest_candidate_idx: int | None = None

    for idx, entry in enumerate(active):
        if not isinstance(entry, MessageEntry):
            continue
        if entry.id in already_collapsed or entry.id in protected_ids:
            continue
        msg = entry.message
        if not isinstance(msg, ToolResultMessage):
            continue

        # 1. Stale file reads (superseded by edit/write or wider re-read)
        stale = stale_by_id.get(entry.id)
        if stale is not None:
            range_desc = f"lines {stale.offset}-{stale.end_line}" if stale.end_line > 0 else "content"
            stub = (
                f"[collapsed stale read: {stale.path} {range_desc} "
                f"(v{stale.read_version} superseded by {stale.superseded_by_op} at entry {stale.superseded_by_entry_id}); "
                f"{_recall_suffix(entry.id)}]"
            )
            stub_tokens = estimate_text_tokens(stub) + 10
            saved = max(0, stale.original_tokens - stub_tokens)
            if saved > 0:
                candidates.append(
                    CollapsedRef(
                        entry_id=entry.id,
                        tool_name=msg.tool_name,
                        reason="stale_read",
                        original_tokens=stale.original_tokens,
                        stub_text=stub,
                    )
                )
                tokens_saved += saved
                last_candidate_boundary = entry.id
                if earliest_candidate_idx is None:
                    earliest_candidate_idx = idx
            continue

        # 2. Duplicate/superseded skill_load calls for the same skill
        if not msg.is_error and msg.tool_name == "skill_load":
            sname = msg.details.get("skill_name")
            if isinstance(sname, str) and sname and latest_skill_load_id.get(sname) != entry.id:
                orig_tokens = estimate_message_tokens(msg)
                stub = (
                    f"[collapsed superseded skill_load '{sname}' ({orig_tokens} tokens, reloaded at "
                    f"entry {latest_skill_load_id[sname]}); {_recall_suffix(entry.id, verb='retrieve via')}]"
                )
                stub_tokens = estimate_text_tokens(stub) + 10
                saved = max(0, orig_tokens - stub_tokens)
                if saved > 0:
                    candidates.append(
                        CollapsedRef(
                            entry_id=entry.id,
                            tool_name=msg.tool_name,
                            reason="superseded_output",
                            original_tokens=orig_tokens,
                            stub_text=stub,
                        )
                    )
                    tokens_saved += saved
                    last_candidate_boundary = entry.id
                    if earliest_candidate_idx is None:
                        earliest_candidate_idx = idx
                continue

        # 3. Verbose successful logs / manuals / skills outside recent turns (never drop error tracebacks)
        collapsible_tools = (
            "bash",
            "grep",
            "repo_map",
            "docs_search",
            "docs_read",
            "skill_load",
            "skill_read_resource",
            "session_recall",
            *(("read",) if cfg.collapse_non_stale_reads else ()),
        )
        if not msg.is_error and msg.tool_name in collapsible_tools:
            orig_tokens = estimate_message_tokens(msg)
            if orig_tokens >= cfg.verbose_log_token_threshold:
                if msg.tool_name == "skill_load":
                    sname = msg.details.get("skill_name", "unknown")
                    if has_skill_load_tool and has_recall_tool:
                        hint = f"reload via skill_load('{sname}') or session_recall(entry_id={entry.id!r})"
                    elif has_skill_load_tool:
                        hint = f"reload via skill_load('{sname}')"
                    else:
                        hint = _recall_suffix(entry.id)
                    stub = f"[collapsed skill '{sname}' instructions ({orig_tokens} tokens); {hint}]"
                else:
                    cmd = msg.details.get("command")
                    extra = f", command={cmd!r}" if isinstance(cmd, str) and cmd else ""
                    stub = (
                        f"[collapsed verbose {msg.tool_name} output ({orig_tokens} tokens, ok{extra}); "
                        f"{_recall_suffix(entry.id)}]"
                    )
                stub_tokens = estimate_text_tokens(stub) + 10
                saved = max(0, orig_tokens - stub_tokens)
                if saved > 0:
                    candidates.append(
                        CollapsedRef(
                            entry_id=entry.id,
                            tool_name=msg.tool_name,
                            reason="verbose_log",
                            original_tokens=orig_tokens,
                            stub_text=stub,
                        )
                    )
                    tokens_saved += saved
                    last_candidate_boundary = entry.id
                    if earliest_candidate_idx is None:
                        earliest_candidate_idx = idx

    if not candidates or last_candidate_boundary is None or earliest_candidate_idx is None:
        return None

    now = current_time_ms if current_time_ms is not None else now_ms()
    last_ts = _latest_assistant_timestamp(active)
    effective_ttl_ms = resolve_cache_ttl_ms(
        provider=provider,
        cache_retention=cache_retention,
        policy_ttl_ms=cfg.cache_ttl_ms,
    )
    ttl_expired = (
        effective_ttl_ms is not None
        and last_ts is not None
        and (now - last_ts) >= effective_ttl_ms
    )

    triggered_by: Literal["reclaim_threshold", "ttl_expired", "context_pressure"]
    if ttl_expired:
        threshold = cfg.ttl_expired_reclaim_threshold_tokens
        triggered_by = "ttl_expired"
    else:
        total_active_tokens = sum(
            estimate_message_tokens(e.message) for e in active if isinstance(e, MessageEntry)
        )
        pressure_limit: int | None = (
            cfg.soft_context_ceiling_tokens
            if (cfg.soft_context_ceiling_tokens is not None and cfg.soft_context_ceiling_tokens > 0)
            else None
        )
        window_pressure: int | None = None
        if compaction_threshold is not None and compaction_threshold > 0:
            window_pressure = int(compaction_threshold * 0.90)
        elif context_window is not None and context_window > 0:
            if cfg.context_pressure_ratio is not None and 0.0 < cfg.context_pressure_ratio < 1.0:
                window_pressure = int(context_window * cfg.context_pressure_ratio)
            else:
                window_pressure = int(context_window * default_compaction_ratio(context_window) * 0.90)

        if window_pressure is not None and window_pressure > 0:
            pressure_limit = (
                min(pressure_limit, window_pressure) if pressure_limit is not None else window_pressure
            )

        if pressure_limit is not None and total_active_tokens >= pressure_limit:
            threshold = cfg.epoch_reclaim_threshold_tokens
            triggered_by = "context_pressure"
        elif cfg.cost_aware_breakeven and cache_retention != "none":
            telemetry = _observe_live_cache_telemetry(active)
            if telemetry.status == "inactive":
                breakeven = 0
            else:
                invalidated_tail_tokens = sum(
                    estimate_message_tokens(e.message)
                    for e in active[earliest_candidate_idx:]
                    if isinstance(e, MessageEntry)
                )
                horizon = cfg.amortize_horizon_turns
                if remaining_turns is not None and remaining_turns > 0:
                    horizon = min(horizon, remaining_turns)
                horizon = max(1, horizon)

                if (
                    model_cost is not None
                    and model_cost.cache_read > 0.0
                    and max(model_cost.input, model_cost.cache_write) > model_cost.cache_read
                ):
                    breakeven = compute_breakeven_reclaim_tokens(
                        invalidated_prefix_tokens=invalidated_tail_tokens,
                        model_cost=model_cost,
                        amortize_horizon_turns=horizon,
                    )
                elif telemetry.status == "active":
                    ratio = (
                        telemetry.observed_miss_to_hit_ratio
                        if (
                            telemetry.observed_miss_to_hit_ratio is not None
                            and telemetry.observed_miss_to_hit_ratio > 1.0
                        )
                        else cfg.fallback_cache_discount_ratio
                    )
                    breakeven = int((invalidated_tail_tokens * max(0.0, ratio - 1.0)) / horizon)
                else:
                    breakeven = 0
            threshold = max(cfg.epoch_reclaim_threshold_tokens, breakeven)
            triggered_by = "reclaim_threshold"
        else:
            threshold = cfg.epoch_reclaim_threshold_tokens
            triggered_by = "reclaim_threshold"

    if tokens_saved < threshold:
        return None

    return EpochCollapsePlan(
        epoch_id=latest_epoch_id + 1,
        boundary_entry_id=last_candidate_boundary,
        collapsed=tuple(candidates),
        tokens_saved=tokens_saved,
        triggered_by=triggered_by,
    )
