"""Domain-agnostic context compaction: cut-point selection, split-turn handling, and pluggable SummaryPolicy."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    StopReason,
    SystemBlock,
    TextContent,
    ThinkingContent,
    ToolResultMessage,
    ToolSchema,
    Usage,
    UserMessage,
)
from stratum.session.entries import BranchSummaryEntry, CompactionEntry, MessageEntry, SessionEntry

from .policies import (
    DEFAULT_SUMMARY_POLICY,
    REQUIRED_WORKING_MEMORY_SECTIONS,
    SUMMARIZATION_SYSTEM_PROMPT,
    SUMMARY_TEMPLATE_INSTRUCTIONS,
    DefaultSummaryPolicy,
    SummaryPolicy,
)
from .token_counter import (
    estimate_branch_context_tokens,
    estimate_context_tokens,
    estimate_entry_tokens,
)


class ContextWindowError(ValueError):
    """The prepared input cannot fit the configured model window."""


@dataclass(frozen=True, slots=True)
class CompactionSettings:
    enabled: bool = True
    reserve_tokens: int = 16_384
    keep_recent_tokens: int = 20_000
    summary_max_tokens: int = 4_096
    tool_serialize_max_chars: int = 2_000
    # Optional user-configured context budget (tokens). When None, uses model.context_window.
    max_context_tokens: int | None = None
    # Optional explicit compaction ratio in (0, 1). When None, uses tiered defaults:
    # <= 384k -> 0.80, (384k, 512k] -> 0.75, > 512k -> 0.65.
    trigger_ratio: float | None = None
    target_ratio: float | None = None
    guard_window: bool = False

    def __post_init__(self) -> None:
        if self.target_ratio is not None and not 0 < self.target_ratio < 1:
            raise ValueError("target_ratio must be between zero and one")
        if self.keep_recent_tokens < 0 or self.reserve_tokens < 0 or self.summary_max_tokens <= 0:
            raise ValueError("Invalid compaction token budget")


def default_compaction_ratio(context_window: int) -> float:
    """
    Tiered context utilization ratio before triggering compaction:
      - <= 384k tokens: 80%
      - (384k, 512k] tokens: 75%
      - > 512k tokens: 65%
    """
    if context_window <= 384_000:
        return 0.80
    if context_window <= 512_000:
        return 0.75
    return 0.65


def resolve_effective_context_window(
    context_window: int,
    settings: CompactionSettings | None = None,
) -> int:
    """Resolve effective context window, honoring user-configured `max_context_tokens`."""
    if settings is not None and settings.max_context_tokens is not None and settings.max_context_tokens > 0:
        return min(context_window, settings.max_context_tokens) if context_window > 0 else settings.max_context_tokens
    return context_window


def compute_compaction_threshold(
    context_window: int,
    settings: CompactionSettings | None = None,
) -> int:
    """
    Compute the token threshold at which compaction triggers, combining the tiered
    utilization ratio (or explicit `trigger_ratio`) with `reserve_tokens` safety margin.
    """
    cfg = settings or CompactionSettings()
    effective_window = resolve_effective_context_window(context_window, cfg)
    if effective_window <= 0:
        return 0
    if cfg.trigger_ratio is not None and 0.0 < cfg.trigger_ratio < 1.0:
        ratio = cfg.trigger_ratio
    else:
        ratio = default_compaction_ratio(effective_window)
    ratio_limit = int(effective_window * ratio)
    reserve_limit = input_safety_limit(context_window, cfg) if cfg.guard_window else effective_window - cfg.reserve_tokens
    return max(0, min(ratio_limit, reserve_limit))


def prefetch_threshold(context_window: int, settings: CompactionSettings) -> int:
    """Leave 1/16 of the hard threshold for overlap (75% with an 80% trigger)."""
    return compute_compaction_threshold(context_window, settings) * 15 // 16


def output_reserve(window: int, settings: CompactionSettings) -> int:
    if 0 < settings.reserve_tokens < window:
        return settings.reserve_tokens
    return max(1, window // 8)


def input_safety_limit(context_window: int, settings: CompactionSettings) -> int:
    window = resolve_effective_context_window(context_window, settings)
    return max(0, window - output_reserve(window, settings) - window // 50)


def recent_budget(
    context_window: int,
    settings: CompactionSettings,
    *,
    fixed_tokens: int,
    post_compaction_tokens: int = 0,
    repo_map_tokens: int = 0,
) -> int:
    if settings.target_ratio is None:
        return settings.keep_recent_tokens
    window = resolve_effective_context_window(context_window, settings)
    growth = max(0, input_safety_limit(context_window, settings) - prefetch_threshold(context_window, settings))
    summary = settings.summary_max_tokens * 3 // 2
    reserved_post = max(0, post_compaction_tokens) + max(0, repo_map_tokens)
    available = int(window * settings.target_ratio) - fixed_tokens - reserved_post - summary - growth
    return min(settings.keep_recent_tokens, max(0, available))


@dataclass(slots=True)
class CompactionPreparation:
    first_kept_entry_id: str
    messages_to_summarize: list[LLMMessage]
    turn_prefix_messages: list[LLMMessage]
    is_split_turn: bool
    previous_summary: str | None
    tokens_before: int
    domain_state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompactionResult:
    summary: str
    first_kept_entry_id: str
    tokens_before: int
    details: dict[str, Any]
    usage: Usage | None = None


def serialize_conversation(messages: Sequence[LLMMessage], *, max_tool_chars: int = 2_000) -> str:
    """Serialize LLM messages into a flat transcript so the summarizer does not continue the chat."""
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            lines.append(f"[User]: {msg.text}")
        elif isinstance(msg, AssistantMessage):
            for blk in msg.content:
                if isinstance(blk, ThinkingContent) and blk.thinking.strip():
                    lines.append(f"[Assistant thinking]: {blk.thinking.strip()}")
                elif isinstance(blk, TextContent) and blk.text.strip():
                    lines.append(f"[Assistant]: {blk.text.strip()}")
            if msg.tool_calls:
                calls_desc = "; ".join(
                    f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})" for tc in msg.tool_calls
                )
                lines.append(f"[Assistant tool calls]: {calls_desc}")
        elif isinstance(msg, ToolResultMessage):
            text = msg.text
            if len(text) > max_tool_chars:
                omitted = len(text) - max_tool_chars
                text = f"{text[:max_tool_chars]}\n... ({omitted} chars truncated)"
            status = " ERROR" if msg.is_error else ""
            lines.append(f"[Tool result {msg.tool_name}{status}]: {text}")
    return "\n\n".join(lines)


def _is_valid_cut_point(entry: SessionEntry) -> bool:
    if isinstance(entry, BranchSummaryEntry):
        return True
    if isinstance(entry, MessageEntry):
        return not isinstance(entry.message, ToolResultMessage)
    return False


def _entry_to_message(entry: SessionEntry) -> LLMMessage | None:
    if isinstance(entry, MessageEntry):
        return entry.visible_message
    if isinstance(entry, BranchSummaryEntry):
        return UserMessage(content=f"<branch_summary>\n{entry.summary}\n</branch_summary>")
    return None


def should_compact(
    branch: Sequence[SessionEntry],
    model: ModelSpec,
    settings: CompactionSettings,
    *,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
) -> bool:
    if not settings.enabled:
        return False
    threshold = compute_compaction_threshold(model.context_window, settings)
    if threshold <= 0:
        return False
    tokens = estimate_branch_context_tokens(branch, model=model, system_blocks=system_blocks, tools=tools, guard=settings.guard_window)
    return tokens > threshold


def prepare_compaction(
    branch: Sequence[SessionEntry],
    settings: CompactionSettings,
    *,
    model: ModelSpec | None = None,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
    policy: SummaryPolicy | None = None,
) -> CompactionPreparation | None:
    """
    Determine cut point, split-turn status, messages to summarize, and domain state via `policy`.
    Returns None if there is not enough history to compact.
    """
    if not branch:
        return None

    active_policy = policy or DEFAULT_SUMMARY_POLICY

    prev_comp_idx = -1
    for idx, entry in enumerate(branch):
        if isinstance(entry, CompactionEntry):
            prev_comp_idx = idx

    previous_summary: str | None = None
    previous_details: dict[str, Any] | None = None
    active_entries: list[SessionEntry] = []

    if prev_comp_idx >= 0:
        prev_comp = branch[prev_comp_idx]
        assert isinstance(prev_comp, CompactionEntry)
        previous_summary = prev_comp.summary
        previous_details = dict(prev_comp.details)

        first_kept_idx = next(
            (i for i, e in enumerate(branch[:prev_comp_idx]) if e.id == prev_comp.first_kept_entry_id),
            None,
        )
        if first_kept_idx is not None:
            active_entries.extend(branch[first_kept_idx:prev_comp_idx])
        active_entries.extend(branch[prev_comp_idx + 1 :])
    else:
        active_entries = list(branch)

    # Filter to message-bearing entries for cut point computation
    msg_entries = [e for e in active_entries if isinstance(e, (MessageEntry, BranchSummaryEntry))]
    if len(msg_entries) < 2:
        return None

    # Walk backwards accumulating tokens until keep_recent_tokens is reached
    accumulated = 0
    cut_idx = 0
    for idx in range(len(msg_entries) - 1, -1, -1):
        entry = msg_entries[idx]
        accumulated += estimate_entry_tokens(entry, model)
        if accumulated >= settings.keep_recent_tokens:
            candidate = idx
            while candidate < len(msg_entries) and not _is_valid_cut_point(msg_entries[candidate]):
                candidate += 1
            if candidate < len(msg_entries):
                cut_idx = candidate
            break

    # If budget wasn't exceeded (e.g., manual /compact on small session), keep the last valid turn/entry
    if cut_idx == 0:
        for idx in range(len(msg_entries) - 1, 0, -1):
            if _is_valid_cut_point(msg_entries[idx]):
                cut_idx = idx
                break

    if cut_idx <= 0 or cut_idx >= len(msg_entries):
        return None

    cut_entry = msg_entries[cut_idx]
    is_split_turn = False
    turn_start_idx = -1

    # Detect split turn: cut landed on an AssistantMessage mid-turn after a UserMessage
    if isinstance(cut_entry, MessageEntry) and isinstance(cut_entry.message, AssistantMessage):
        for idx in range(cut_idx - 1, -1, -1):
            e = msg_entries[idx]
            if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage):
                turn_start_idx = idx
                is_split_turn = True
                break

    messages_to_summarize: list[LLMMessage] = []
    turn_prefix_messages: list[LLMMessage] = []

    if is_split_turn and turn_start_idx >= 0:
        for e in msg_entries[:turn_start_idx]:
            m = _entry_to_message(e)
            if m is not None:
                messages_to_summarize.append(m)
        for e in msg_entries[turn_start_idx:cut_idx]:
            m = _entry_to_message(e)
            if m is not None:
                turn_prefix_messages.append(m)
    else:
        for e in msg_entries[:cut_idx]:
            m = _entry_to_message(e)
            if m is not None:
                messages_to_summarize.append(m)

    if not messages_to_summarize and not turn_prefix_messages:
        return None

    domain_state = active_policy.extract_state(
        [*messages_to_summarize, *turn_prefix_messages],
        previous_details=previous_details,
    )
    tokens_before = estimate_branch_context_tokens(branch, model=model, system_blocks=system_blocks, tools=tools, guard=settings.guard_window)

    return CompactionPreparation(
        first_kept_entry_id=cut_entry.id,
        messages_to_summarize=messages_to_summarize,
        turn_prefix_messages=turn_prefix_messages,
        is_split_turn=is_split_turn,
        previous_summary=previous_summary,
        tokens_before=tokens_before,
        domain_state=domain_state,
    )


async def _call_summarizer(
    prompt: str,
    *,
    system_prompt: str,
    model: ModelSpec,
    registry: ProviderRegistry,
    api_key: str | None,
    max_output_tokens: int,
    settings: CompactionSettings,
    cancel_event: asyncio.Event | None,
    on_usage: Callable[[Usage], None] | None,
) -> tuple[str, Usage, StopReason]:
    request = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text=system_prompt)],
        messages=[UserMessage(content=prompt)],
        cache_retention="none",
        max_output_tokens=max(1, min(max_output_tokens, model.max_output_tokens)),
    )
    window = resolve_effective_context_window(model.context_window, settings)
    if settings.guard_window and window > 0:
        size = estimate_context_tokens(request.messages, system_blocks=request.system_blocks)
        if size + (request.max_output_tokens or 0) > window - window // 50:
            raise ContextWindowError("Summary exceeds the model window. Use a larger summary model or a smaller history segment.")
    stream = registry.stream(request, api_key=api_key, cancel_event=cancel_event)
    try:
        msg = await stream.result()
    except asyncio.CancelledError:
        if on_usage is not None and stream.done:
            on_usage((await stream.result()).usage)
        await stream.aclose()
        raise
    if on_usage is not None:
        on_usage(msg.usage)
    if msg.stop_reason in ("error", "aborted"):
        raise RuntimeError(msg.error_message or f"Summarization failed ({msg.stop_reason})")
    if not msg.text.strip():
        raise RuntimeError("Summarization returned an empty result")
    return msg.text.strip(), msg.usage, msg.stop_reason


async def run_compaction(
    preparation: CompactionPreparation,
    *,
    model: ModelSpec,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
    api_key: str | None = None,
    settings: CompactionSettings | None = None,
    custom_instructions: str | None = None,
    cancel_event: asyncio.Event | None = None,
    on_usage: Callable[[Usage], None] | None = None,
    policy: SummaryPolicy | None = None,
) -> CompactionResult:
    """Execute LLM summarization for a CompactionPreparation using the active SummaryPolicy."""
    cfg = settings or CompactionSettings()
    active_policy = policy or DEFAULT_SUMMARY_POLICY

    usages: list[Usage] = []
    stop_reasons: list[StopReason] = []
    history_summary = preparation.previous_summary or ""

    if preparation.messages_to_summarize:
        transcript = serialize_conversation(
            preparation.messages_to_summarize,
            max_tool_chars=cfg.tool_serialize_max_chars,
        )
        prompt = active_policy.build_history_prompt(
            transcript,
            previous_summary=preparation.previous_summary,
            state=preparation.domain_state,
            custom_instructions=custom_instructions,
        )
        history_summary, history_usage, history_stop = await _call_summarizer(
            prompt,
            system_prompt=active_policy.system_prompt,
            model=model,
            registry=registry,
            api_key=api_key,
            max_output_tokens=cfg.summary_max_tokens,
            settings=cfg,
            cancel_event=cancel_event,
            on_usage=on_usage,
        )
        usages.append(history_usage)
        stop_reasons.append(history_stop)

    if preparation.is_split_turn and preparation.turn_prefix_messages:
        prefix_transcript = serialize_conversation(
            preparation.turn_prefix_messages,
            max_tool_chars=cfg.tool_serialize_max_chars,
        )
        prefix_limit = max(1, min(model.max_output_tokens, cfg.summary_max_tokens // 2))
        target = max(1, prefix_limit * 2 // 3)
        prefix_prompt = active_policy.build_turn_prefix_prompt(
            prefix_transcript,
            target_tokens=target,
            state=preparation.domain_state,
            custom_instructions=custom_instructions,
        )
        turn_prefix_summary, prefix_usage, prefix_stop = await _call_summarizer(
            prefix_prompt,
            system_prompt=active_policy.system_prompt,
            model=model,
            registry=registry,
            api_key=api_key,
            max_output_tokens=prefix_limit,
            settings=cfg,
            cancel_event=cancel_event,
            on_usage=on_usage,
        )
        usages.append(prefix_usage)
        stop_reasons.append(prefix_stop)
        if history_summary:
            final_summary = (
                f"{history_summary}\n\n---\n\n### Current Turn Prefix Context\n{turn_prefix_summary}"
            )
        else:
            final_summary = f"### Current Turn Prefix Context\n{turn_prefix_summary}"
    else:
        final_summary = history_summary

    final_summary, policy_details = active_policy.finalize_summary(final_summary, preparation.domain_state)

    return CompactionResult(
        summary=final_summary,
        first_kept_entry_id=preparation.first_kept_entry_id,
        tokens_before=preparation.tokens_before,
        details={
            "summary_policy": active_policy.name,
            **policy_details,
            "is_split_turn": preparation.is_split_turn,
            "summary_prompt_tokens": [usage.prompt_tokens for usage in usages],
            "summary_output_tokens": [usage.output_tokens for usage in usages],
            "summary_stop_reasons": stop_reasons,
            "summary_truncated": "length" in stop_reasons,
        },
        usage=Usage.combine(usages) if usages else None,
    )


__all__ = [
    "DEFAULT_SUMMARY_POLICY",
    "REQUIRED_WORKING_MEMORY_SECTIONS",
    "SUMMARIZATION_SYSTEM_PROMPT",
    "SUMMARY_TEMPLATE_INSTRUCTIONS",
    "CompactionPreparation",
    "CompactionResult",
    "CompactionSettings",
    "ContextWindowError",
    "DefaultSummaryPolicy",
    "SummaryPolicy",
    "compute_compaction_threshold",
    "default_compaction_ratio",
    "input_safety_limit",
    "output_reserve",
    "prefetch_threshold",
    "prepare_compaction",
    "recent_budget",
    "resolve_effective_context_window",
    "run_compaction",
    "serialize_conversation",
    "should_compact",
]
