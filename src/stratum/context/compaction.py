"""Context compaction with safe cut-point selection, split-turn handling, and cumulative file tracking."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.types import (
    AssistantMessage,
    CostBreakdown,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    TextContent,
    ThinkingContent,
    ToolResultMessage,
    ToolSchema,
    Usage,
    UserMessage,
)
from stratum.session.entries import BranchSummaryEntry, CompactionEntry, MessageEntry, SessionEntry

from .token_counter import estimate_branch_context_tokens, estimate_entry_tokens

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context compaction assistant for a coding agent. "
    "Summarize the serialized conversation accurately without continuing it. "
    "Preserve goals, hard constraints, verified facts, failed approaches, key decisions, "
    "file paths, symbol names, error messages, and concrete next steps."
)

SUMMARY_TEMPLATE_INSTRUCTIONS = """Produce a concise, structured summary using these exact sections:

## Goal
## Constraints & Preferences
## Progress
### Done
### In Progress
### Blocked
## Key Decisions
## Tried & Failed
## Next Steps
## Critical Context"""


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
    # When True (or None and AgentSession.inject_repo_map is True), programmatically compute
    # a focus-weighted RepoMap before finalizing compaction and inject it into post-compaction context.
    inject_repo_map_on_compaction: bool | None = None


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
        return settings.max_context_tokens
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
    reserve_limit = effective_window - cfg.reserve_tokens
    return max(0, min(ratio_limit, reserve_limit))


@dataclass(slots=True)
class FileOperations:
    read_files: set[str] = field(default_factory=set)
    modified_files: set[str] = field(default_factory=set)

    def sorted_read_only(self) -> list[str]:
        return sorted(self.read_files - self.modified_files)

    def sorted_modified(self) -> list[str]:
        return sorted(self.modified_files)

    def to_details(self) -> dict[str, list[str]]:
        return {
            "read_files": self.sorted_read_only(),
            "modified_files": self.sorted_modified(),
        }


@dataclass(slots=True)
class CompactionPreparation:
    first_kept_entry_id: str
    messages_to_summarize: list[LLMMessage]
    turn_prefix_messages: list[LLMMessage]
    is_split_turn: bool
    previous_summary: str | None
    file_ops: FileOperations
    tokens_before: int


@dataclass(frozen=True, slots=True)
class CompactionResult:
    summary: str
    first_kept_entry_id: str
    tokens_before: int
    details: dict[str, Any]
    usage: Usage | None = None


def extract_file_ops_from_messages(
    messages: Sequence[LLMMessage],
    *,
    seed: FileOperations | None = None,
) -> FileOperations:
    """Cumulatively extract read and modified file paths from tool calls and tool results."""
    ops = FileOperations(
        read_files=set(seed.read_files) if seed else set(),
        modified_files=set(seed.modified_files) if seed else set(),
    )
    for msg in messages:
        if isinstance(msg, AssistantMessage):
            for tc in msg.tool_calls:
                path = tc.arguments.get("path")
                if not isinstance(path, str) or not path.strip():
                    continue
                if tc.name == "read":
                    ops.read_files.add(path.strip())
                elif tc.name in ("write", "edit"):
                    ops.modified_files.add(path.strip())
        elif isinstance(msg, ToolResultMessage):
            path = msg.details.get("path")
            op = msg.details.get("op")
            if isinstance(path, str) and path.strip():
                if op == "read":
                    ops.read_files.add(path.strip())
                elif op in ("write", "edit"):
                    ops.modified_files.add(path.strip())
    return ops


@dataclass(frozen=True, slots=True)
class WorkingMemoryValidation:
    missing_sections: tuple[str, ...]
    missing_modified_files: tuple[str, ...]
    repaired: bool


REQUIRED_WORKING_MEMORY_SECTIONS = (
    "## Goal",
    "## Progress",
    "## Next Steps",
)


def validate_and_repair_summary(
    summary: str,
    file_ops: FileOperations,
) -> tuple[str, WorkingMemoryValidation]:
    """
    Verify that a compaction summary preserves required working-memory sections and
    every modified file path. Deterministically repairs missing file anchors if needed.
    """
    missing_sections = tuple(sec for sec in REQUIRED_WORKING_MEMORY_SECTIONS if sec not in summary)
    missing_modified = tuple(path for path in file_ops.sorted_modified() if path not in summary)

    repaired_summary = summary.strip()
    repaired = False

    file_section = format_file_ops_section(file_ops)
    if file_section and "<modified-files>" not in repaired_summary and "<read-files>" not in repaired_summary:
        repaired_summary = f"{repaired_summary}\n\n{file_section}".strip()
        repaired = bool(missing_modified)
    elif missing_modified:
        anchor_block = "<preserved-modified-files>\n" + "\n".join(missing_modified) + "\n</preserved-modified-files>"
        repaired_summary = f"{repaired_summary}\n\n{anchor_block}".strip()
        repaired = True

    validation = WorkingMemoryValidation(
        missing_sections=missing_sections,
        missing_modified_files=missing_modified,
        repaired=repaired,
    )
    return repaired_summary, validation


def format_file_ops_section(file_ops: FileOperations) -> str:
    sections: list[str] = []
    read_only = file_ops.sorted_read_only()
    modified = file_ops.sorted_modified()
    if read_only:
        sections.append("<read-files>\n" + "\n".join(read_only) + "\n</read-files>")
    if modified:
        sections.append("<modified-files>\n" + "\n".join(modified) + "\n</modified-files>")
    return "\n\n".join(sections)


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
        return entry.message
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
    tokens = estimate_branch_context_tokens(branch, system_blocks=system_blocks, tools=tools)
    return tokens > threshold


def prepare_compaction(
    branch: Sequence[SessionEntry],
    settings: CompactionSettings,
    *,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
) -> CompactionPreparation | None:
    """
    Determine cut point, split-turn status, messages to summarize, and cumulative file ops.
    Returns None if there is not enough history to compact.
    """
    if not branch:
        return None

    prev_comp_idx = -1
    for idx, entry in enumerate(branch):
        if isinstance(entry, CompactionEntry):
            prev_comp_idx = idx

    previous_summary: str | None = None
    seed_ops = FileOperations()
    active_entries: list[SessionEntry] = []

    if prev_comp_idx >= 0:
        prev_comp = branch[prev_comp_idx]
        assert isinstance(prev_comp, CompactionEntry)
        previous_summary = prev_comp.summary
        read_list = prev_comp.details.get("read_files")
        mod_list = prev_comp.details.get("modified_files")
        if isinstance(read_list, list):
            seed_ops.read_files.update(str(p) for p in read_list)
        if isinstance(mod_list, list):
            seed_ops.modified_files.update(str(p) for p in mod_list)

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
        accumulated += estimate_entry_tokens(entry)
        if accumulated >= settings.keep_recent_tokens:
            # Find nearest valid cut point at or after idx (prefer idx itself if valid)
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

    file_ops = extract_file_ops_from_messages(
        [*messages_to_summarize, *turn_prefix_messages],
        seed=seed_ops,
    )
    tokens_before = estimate_branch_context_tokens(branch, system_blocks=system_blocks, tools=tools)

    return CompactionPreparation(
        first_kept_entry_id=cut_entry.id,
        messages_to_summarize=messages_to_summarize,
        turn_prefix_messages=turn_prefix_messages,
        is_split_turn=is_split_turn,
        previous_summary=previous_summary,
        file_ops=file_ops,
        tokens_before=tokens_before,
    )


def _combine_usage(first: Usage | None, second: Usage | None) -> Usage | None:
    if first is None:
        return second
    if second is None:
        return first
    return Usage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        cache_read_tokens=first.cache_read_tokens + second.cache_read_tokens,
        cache_write_tokens=first.cache_write_tokens + second.cache_write_tokens,
        reasoning_tokens=first.reasoning_tokens + second.reasoning_tokens,
        cost=CostBreakdown(
            input=first.cost.input + second.cost.input,
            output=first.cost.output + second.cost.output,
            cache_read=first.cost.cache_read + second.cost.cache_read,
            cache_write=first.cost.cache_write + second.cost.cache_write,
        ),
    )


async def _call_summarizer(
    prompt: str,
    *,
    model: ModelSpec,
    registry: ProviderRegistry,
    api_key: str | None,
    max_output_tokens: int,
    cancel_event: asyncio.Event | None,
) -> tuple[str, Usage]:
    request = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text=SUMMARIZATION_SYSTEM_PROMPT)],
        messages=[UserMessage(content=prompt)],
        cache_retention="none",
        max_output_tokens=min(max_output_tokens, model.max_output_tokens),
    )
    stream = registry.stream(request, api_key=api_key, cancel_event=cancel_event)
    msg = await stream.result()
    if msg.stop_reason in ("error", "aborted"):
        raise RuntimeError(msg.error_message or f"Summarization failed ({msg.stop_reason})")
    return msg.text.strip(), msg.usage


async def run_compaction(
    preparation: CompactionPreparation,
    *,
    model: ModelSpec,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
    api_key: str | None = None,
    settings: CompactionSettings | None = None,
    custom_instructions: str | None = None,
    cancel_event: asyncio.Event | None = None,
) -> CompactionResult:
    """Execute LLM summarization for a CompactionPreparation and append deterministic file lists."""
    cfg = settings or CompactionSettings()
    extra = f"\n\nAdditional focus instructions from user:\n{custom_instructions}" if custom_instructions else ""

    summary_usage: Usage | None = None
    history_summary = preparation.previous_summary or ""

    if preparation.messages_to_summarize:
        transcript = serialize_conversation(
            preparation.messages_to_summarize,
            max_tool_chars=cfg.tool_serialize_max_chars,
        )
        if preparation.previous_summary:
            prompt = (
                f"Update the previous summary with the new conversation segment below.\n\n"
                f"<previous_summary>\n{preparation.previous_summary}\n</previous_summary>\n\n"
                f"<new_messages>\n{transcript}\n</new_messages>\n\n"
                f"{SUMMARY_TEMPLATE_INSTRUCTIONS}{extra}"
            )
        else:
            prompt = (
                f"Summarize the following coding agent conversation.\n\n"
                f"<conversation>\n{transcript}\n</conversation>\n\n"
                f"{SUMMARY_TEMPLATE_INSTRUCTIONS}{extra}"
            )
        history_summary, u1 = await _call_summarizer(
            prompt,
            model=model,
            registry=registry,
            api_key=api_key,
            max_output_tokens=cfg.summary_max_tokens,
            cancel_event=cancel_event,
        )
        summary_usage = _combine_usage(summary_usage, u1)

    if preparation.is_split_turn and preparation.turn_prefix_messages:
        prefix_transcript = serialize_conversation(
            preparation.turn_prefix_messages,
            max_tool_chars=cfg.tool_serialize_max_chars,
        )
        prefix_prompt = (
            "Summarize the early portion of the current in-progress turn below so the agent can seamlessly "
            "continue from the kept recent messages of the same turn. Focus on the original user request, "
            "intermediate tool findings, and what remains to be done.\n\n"
            f"<turn_prefix>\n{prefix_transcript}\n</turn_prefix>{extra}"
        )
        turn_prefix_summary, u2 = await _call_summarizer(
            prefix_prompt,
            model=model,
            registry=registry,
            api_key=api_key,
            max_output_tokens=cfg.summary_max_tokens // 2,
            cancel_event=cancel_event,
        )
        summary_usage = _combine_usage(summary_usage, u2)
        if history_summary:
            final_summary = (
                f"{history_summary}\n\n---\n\n### Current Turn Prefix Context\n{turn_prefix_summary}"
            )
        else:
            final_summary = f"### Current Turn Prefix Context\n{turn_prefix_summary}"
    else:
        final_summary = history_summary

    final_summary, validation = validate_and_repair_summary(final_summary, preparation.file_ops)

    return CompactionResult(
        summary=final_summary,
        first_kept_entry_id=preparation.first_kept_entry_id,
        tokens_before=preparation.tokens_before,
        details={
            **preparation.file_ops.to_details(),
            "is_split_turn": preparation.is_split_turn,
            "validation": {
                "missing_sections": list(validation.missing_sections),
                "missing_modified_files": list(validation.missing_modified_files),
                "repaired": validation.repaired,
            },
        },
        usage=summary_usage,
    )
