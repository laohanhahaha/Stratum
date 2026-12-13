"""Token estimation utilities for context budgeting and compaction thresholds."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from stratum.ai.providers.media import ESTIMATED_IMAGE_TOKENS as ESTIMATED_IMAGE_TOKENS
from stratum.ai.providers.media import estimate_media_tokens
from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResultMessage,
    ToolSchema,
    UserMessage,
    input_blocks,
)
from stratum.session.entries import BranchSummaryEntry, CompactionEntry, MessageEntry, SessionEntry

MESSAGE_FRAMING_TOKENS = 6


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


def estimate_input_tokens(msg: UserMessage | ToolResultMessage, model: ModelSpec | None = None) -> int:
    if isinstance(msg.content, str):
        return estimate_text_tokens(msg.content)
    blocks = input_blocks(msg, model) if model else msg.content
    include_references = isinstance(msg, ToolResultMessage) and model and model.api in ("google-genai", "openai-completions")
    text = "\n".join(block.text for block in blocks if isinstance(block, TextContent) or include_references)
    return estimate_text_tokens(text) + sum(estimate_media_tokens(block, model) for block in blocks if not isinstance(block, TextContent))


def estimate_message_tokens(msg: LLMMessage, model: ModelSpec | None = None) -> int:
    tokens = MESSAGE_FRAMING_TOKENS
    if isinstance(msg, UserMessage):
        tokens += estimate_input_tokens(msg, model)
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
        tokens += estimate_text_tokens(msg.tool_name) + estimate_input_tokens(msg, model) + 4
    return tokens


def estimate_entry_tokens(entry: SessionEntry, model: ModelSpec | None = None) -> int:
    if isinstance(entry, MessageEntry):
        return estimate_message_tokens(entry.visible_message, model)
    if isinstance(entry, CompactionEntry):
        return (estimate_text_tokens(entry.summary) + estimate_text_tokens(str(entry.details.get("repo_map", "")))
                + int(entry.details.get("retained_tokens", 0)) + MESSAGE_FRAMING_TOKENS)
    if isinstance(entry, BranchSummaryEntry):
        return estimate_text_tokens(entry.summary) + MESSAGE_FRAMING_TOKENS
    return 0


def estimate_context_tokens(
    messages: Sequence[LLMMessage],
    *,
    model: ModelSpec | None = None,
    system_blocks: Sequence[SystemBlock] = (),
    tools: Sequence[ToolSchema] = (),
) -> int:
    total = sum(estimate_text_tokens(sb.text) for sb in system_blocks)
    for tool in tools:
        schema_json = json.dumps(tool.parameters, ensure_ascii=False)
        total += estimate_text_tokens(tool.name) + estimate_text_tokens(tool.description) + estimate_text_tokens(schema_json) + 12
    total += sum(estimate_message_tokens(message, model) for message in messages)
    return total


def media_metrics(request: LLMRequest, actual: int) -> dict[str, int | float]:
    media = [block for message in request.messages if isinstance(message, (UserMessage, ToolResultMessage))
             and not isinstance(message.content, str) for block in message.content if not isinstance(block, TextContent)]
    if not media:
        return {}
    model = request.model
    native = [block for block in media if model.accepts(block)]
    estimated = estimate_context_tokens(request.messages, model=model, system_blocks=request.system_blocks, tools=request.tools)
    return {
        "media_fallback_count": len(media) - len(native),
        "media_tokens_estimated": sum(estimate_media_tokens(block, model) for block in native),
        "estimated_input_tokens": estimated,
        "actual_input_tokens": actual,
        **({"estimation_error_ratio": round((estimated - actual) / actual, 4)} if actual else {}),
    }


def estimate_branch_context_tokens(
    branch: Sequence[SessionEntry],
    *,
    model: ModelSpec | None = None,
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
        trailing = sum(estimate_entry_tokens(entry, model) for entry in branch[last_usage_idx + 1 :])
        measured = last_usage_tokens + trailing
        if not guard:
            return measured

    start_idx = max(0, last_compaction_idx)
    segment_tokens = sum(estimate_entry_tokens(entry, model) for entry in branch[start_idx:])
    if last_compaction_idx >= 0:
        compaction = branch[last_compaction_idx]
        assert isinstance(compaction, CompactionEntry)
        kept = next(
            (index for index, entry in enumerate(branch[:last_compaction_idx]) if entry.id == compaction.first_kept_entry_id),
            last_compaction_idx,
        )
        segment_tokens += sum(
            estimate_entry_tokens(entry, model) for entry in branch[kept:last_compaction_idx]
            if isinstance(entry, (MessageEntry, BranchSummaryEntry))
        )
    overhead = estimate_context_tokens([], system_blocks=system_blocks, tools=tools)
    return max(measured, overhead + segment_tokens)
