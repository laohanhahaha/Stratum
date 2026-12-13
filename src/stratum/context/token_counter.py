"""Token estimation utilities for context budgeting and compaction thresholds."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    SystemBlock,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResultMessage,
    ToolSchema,
    UserMessage,
    image_blocks,
)
from stratum.session.entries import BranchSummaryEntry, CompactionEntry, MessageEntry, SessionEntry

MESSAGE_FRAMING_TOKENS = 6
ESTIMATED_IMAGE_TOKENS = 1536


def estimate_text_tokens(text: str) -> int:
    """
    Fast deterministic token estimator (~4 chars/token for ASCII, ~1.5 chars/token for CJK).
    Avoids runtime network fetches for BPE tables while staying conservative for budgeting.
    """
    if not text:
        return 0
    if text.isascii():
        return (len(text) + 3) // 4
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4.0 + non_ascii_chars / 1.5))


def estimate_input_tokens(msg: UserMessage | ToolResultMessage) -> int:
    return estimate_text_tokens(msg.text) + ESTIMATED_IMAGE_TOKENS * len(image_blocks(msg))


def estimate_message_tokens(msg: LLMMessage) -> int:
    tokens = MESSAGE_FRAMING_TOKENS
    if isinstance(msg, UserMessage):
        tokens += estimate_input_tokens(msg)
    elif isinstance(msg, AssistantMessage):
        for blk in msg.content:
            if isinstance(blk, TextContent):
                tokens += estimate_text_tokens(blk.text)
            elif isinstance(blk, ThinkingContent):
                tokens += estimate_text_tokens(blk.thinking)
            elif isinstance(blk, ToolCallContent):
                args_json = json.dumps(blk.arguments, ensure_ascii=False)
                tokens += estimate_text_tokens(blk.name) + estimate_text_tokens(args_json) + 8
    elif isinstance(msg, ToolResultMessage):
        tokens += estimate_text_tokens(msg.tool_name) + estimate_input_tokens(msg) + 4
    return tokens


def estimate_entry_tokens(entry: SessionEntry) -> int:
    if isinstance(entry, MessageEntry):
        return estimate_message_tokens(entry.visible_message)
    if isinstance(entry, CompactionEntry):
        return (estimate_text_tokens(entry.summary) + estimate_text_tokens(str(entry.details.get("repo_map", "")))
                + int(entry.details.get("retained_tokens", 0)) + MESSAGE_FRAMING_TOKENS)
    if isinstance(entry, BranchSummaryEntry):
        return estimate_text_tokens(entry.summary) + MESSAGE_FRAMING_TOKENS
    return 0


def estimate_context_tokens(
    messages: Sequence[LLMMessage],
    *,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
) -> int:
    total = sum(estimate_text_tokens(sb.text) for sb in system_blocks)
    for tool in tools:
        schema_json = json.dumps(tool.parameters, ensure_ascii=False)
        total += estimate_text_tokens(tool.name) + estimate_text_tokens(tool.description) + estimate_text_tokens(schema_json) + 12
    total += sum(estimate_message_tokens(m) for m in messages)
    return total


def estimate_branch_context_tokens(
    branch: Sequence[SessionEntry],
    *,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
    guard: bool = False,
) -> int:
    """
    Estimate current active context size on a branch.
    Prefer the latest valid assistant reported usage.total_tokens after the last compaction,
    plus estimated tokens for any subsequent trailing entries.
    """
    if not branch:
        return estimate_context_tokens([], system_blocks=system_blocks, tools=tools)

    last_compaction_idx = -1
    for idx, entry in enumerate(branch):
        if isinstance(entry, CompactionEntry):
            last_compaction_idx = idx

    # Find latest valid assistant usage after last compaction
    last_usage_idx = -1
    last_usage_tokens = 0
    for idx in range(len(branch) - 1, last_compaction_idx, -1):
        entry = branch[idx]
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
            msg = entry.message
            if msg.stop_reason not in ("error", "aborted") and msg.usage.total_tokens > 0:
                last_usage_idx = idx
                last_usage_tokens = msg.usage.total_tokens
                break

    measured = 0
    if last_usage_idx >= 0:
        trailing = sum(estimate_entry_tokens(e) for e in branch[last_usage_idx + 1 :])
        measured = last_usage_tokens + trailing
        if not guard:
            return measured

    start_idx = max(0, last_compaction_idx)
    segment_tokens = sum(estimate_entry_tokens(entry) for entry in branch[start_idx:])
    if last_compaction_idx >= 0:
        compaction = branch[last_compaction_idx]
        assert isinstance(compaction, CompactionEntry)
        kept = next(
            (index for index, entry in enumerate(branch[:last_compaction_idx]) if entry.id == compaction.first_kept_entry_id),
            last_compaction_idx,
        )
        segment_tokens += sum(
            estimate_entry_tokens(entry) for entry in branch[kept:last_compaction_idx]
            if isinstance(entry, (MessageEntry, BranchSummaryEntry))
        )
    overhead = estimate_context_tokens([], system_blocks=system_blocks, tools=tools)
    return max(measured, overhead + segment_tokens)
