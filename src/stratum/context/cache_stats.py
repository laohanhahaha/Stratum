"""Prompt-cache miss detection, cost-waste calculation, and root-cause attribution.

Tracks per-turn prompt-cache hits/misses and classifies root causes
(ttl_expired, model_changed, epoch_collapse, prefix_mutated).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from stratum.ai.pricing import MODEL_CATALOG
from stratum.ai.types import AssistantMessage, ModelCost
from stratum.session.entries import (
    BranchSummaryEntry,
    CompactionEntry,
    EpochCollapseEntry,
    MessageEntry,
    SessionEntry,
)

DEFAULT_CACHE_TTL_MS = 5 * 60 * 1000
DEFAULT_NOISE_FLOOR_TOKENS = 1024

CacheMissReason = Literal[
    "ttl_expired",
    "model_changed",
    "epoch_collapse",
    "prefix_mutated",
]

ModelCostLookup = Callable[[str, str], ModelCost | None]


def default_cost_lookup(provider: str, model_id: str) -> ModelCost | None:
    spec = MODEL_CATALOG.get(f"{provider}/{model_id}")
    return spec.cost if spec is not None else None


@dataclass(frozen=True, slots=True)
class CacheMissEvent:
    entry_id: str
    missed_tokens: int
    missed_cost_usd: float
    idle_ms: int
    reason: CacheMissReason
    prev_prompt_tokens: int
    curr_prompt_tokens: int
    cache_read_tokens: int


@dataclass(frozen=True, slots=True)
class CacheSessionReport:
    total_turns: int = 0
    total_prompt_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    missed_tokens: int = 0
    missed_cost_usd: float = 0.0
    miss_count: int = 0
    compaction_resets: int = 0
    epoch_resets: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)
    misses: tuple[CacheMissEvent, ...] = ()

    @property
    def overall_hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return self.total_cache_read_tokens / self.total_prompt_tokens


@dataclass(slots=True)
class _PrevRequest:
    prompt_tokens: int
    model_key: str
    timestamp: int
    reported_cache: bool


def _detect_miss(
    prev: _PrevRequest | None,
    entry_id: str,
    message: AssistantMessage,
    *,
    saw_epoch_collapse: bool,
    cost_lookup: ModelCostLookup,
    cache_ttl_ms: int,
    noise_floor_tokens: int,
) -> CacheMissEvent | None:
    usage = message.usage
    prompt_tokens = usage.prompt_tokens
    if prev is None or prompt_tokens <= 0:
        return None
    if (usage.cache_read_tokens + usage.cache_write_tokens == 0) and not prev.reported_cache:
        return None

    missed_tokens = min(prev.prompt_tokens, prompt_tokens) - usage.cache_read_tokens
    if missed_tokens <= noise_floor_tokens:
        return None

    paid_tokens = usage.input_tokens + usage.cache_write_tokens
    paid_per_token = (
        (usage.cost.input + usage.cost.cache_write) / paid_tokens if paid_tokens > 0 else 0.0
    )
    if usage.cache_read_tokens > 0:
        read_per_token = usage.cost.cache_read / usage.cache_read_tokens
    else:
        spec_cost = cost_lookup(message.provider, message.model)
        read_per_token = (spec_cost.cache_read / 1_000_000) if spec_cost is not None else 0.0

    missed_cost = missed_tokens * max(0.0, paid_per_token - read_per_token)
    idle_ms = max(0, message.timestamp - prev.timestamp)
    model_changed = f"{message.provider}/{message.model}" != prev.model_key

    reason: CacheMissReason
    if model_changed:
        reason = "model_changed"
    elif saw_epoch_collapse:
        reason = "epoch_collapse"
    elif idle_ms >= cache_ttl_ms:
        reason = "ttl_expired"
    else:
        reason = "prefix_mutated"

    return CacheMissEvent(
        entry_id=entry_id,
        missed_tokens=missed_tokens,
        missed_cost_usd=missed_cost,
        idle_ms=idle_ms,
        reason=reason,
        prev_prompt_tokens=prev.prompt_tokens,
        curr_prompt_tokens=prompt_tokens,
        cache_read_tokens=usage.cache_read_tokens,
    )


def analyze_session_cache(
    entries: Sequence[SessionEntry],
    *,
    cost_lookup: ModelCostLookup = default_cost_lookup,
    cache_ttl_ms: int = DEFAULT_CACHE_TTL_MS,
    noise_floor_tokens: int = DEFAULT_NOISE_FLOOR_TOKENS,
) -> CacheSessionReport:
    """Scan a branch's entries and compute prompt-cache hit rate, waste, and miss reasons."""
    prev: _PrevRequest | None = None
    saw_epoch_collapse = False

    total_turns = 0
    total_prompt = 0
    total_cache_read = 0
    total_cache_write = 0
    missed_tokens = 0
    missed_cost = 0.0
    compaction_resets = 0
    epoch_resets = 0
    by_reason: dict[str, int] = {}
    misses: list[CacheMissEvent] = []

    for entry in entries:
        if isinstance(entry, (CompactionEntry, BranchSummaryEntry)):
            prev = None
            saw_epoch_collapse = False
            compaction_resets += 1
            continue
        if isinstance(entry, EpochCollapseEntry):
            saw_epoch_collapse = True
            epoch_resets += 1
            continue
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
            msg = entry.message
            if msg.stop_reason in ("error", "aborted"):
                continue
            u = msg.usage
            if u.prompt_tokens <= 0:
                continue

            total_turns += 1
            total_prompt += u.prompt_tokens
            total_cache_read += u.cache_read_tokens
            total_cache_write += u.cache_write_tokens

            miss = _detect_miss(
                prev,
                entry.id,
                msg,
                saw_epoch_collapse=saw_epoch_collapse,
                cost_lookup=cost_lookup,
                cache_ttl_ms=cache_ttl_ms,
                noise_floor_tokens=noise_floor_tokens,
            )
            if miss is not None:
                misses.append(miss)
                missed_tokens += miss.missed_tokens
                missed_cost += miss.missed_cost_usd
                by_reason[miss.reason] = by_reason.get(miss.reason, 0) + 1

            prev = _PrevRequest(
                prompt_tokens=u.prompt_tokens,
                model_key=f"{msg.provider}/{msg.model}",
                timestamp=msg.timestamp,
                reported_cache=(prev.reported_cache if prev is not None else False)
                or (u.cache_read_tokens + u.cache_write_tokens > 0),
            )
            saw_epoch_collapse = False

    return CacheSessionReport(
        total_turns=total_turns,
        total_prompt_tokens=total_prompt,
        total_cache_read_tokens=total_cache_read,
        total_cache_write_tokens=total_cache_write,
        missed_tokens=missed_tokens,
        missed_cost_usd=missed_cost,
        miss_count=len(misses),
        compaction_resets=compaction_resets,
        epoch_resets=epoch_resets,
        by_reason=by_reason,
        misses=tuple(misses),
    )
