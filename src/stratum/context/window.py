"""Allocate tool previews at ingestion so older visible messages remain stable."""

from __future__ import annotations

from dataclasses import dataclass

from stratum.ai.types import LLMRequest, ModelSpec, ToolResultMessage

from .compaction import (
    CompactionSettings,
    ContextWindowError,
    input_safety_limit,
    output_reserve,
    resolve_effective_context_window,
)
from .token_counter import (
    MESSAGE_FRAMING_TOKENS,
    estimate_context_tokens,
    estimate_input_tokens,
    estimate_text_tokens,
)


@dataclass(slots=True)
class ToolOutputBudget:
    remaining: int
    calls_left: int
    per_call: int

    @classmethod
    def for_turn(cls, window: int, headroom: int, calls: int) -> ToolOutputBudget:
        combined = min(16_384, window // 8, max(0, headroom))
        return cls(combined, calls, min(8_192, window // 16))

    def preview(self, message: ToolResultMessage, model: ModelSpec | None = None) -> str | None:
        framing = MESSAGE_FRAMING_TOKENS + estimate_text_tokens(message.tool_name) + 4
        limit = max(0, min(self.per_call, self.remaining // max(1, self.calls_left) - framing))
        self.calls_left -= 1
        content = message.text
        size = estimate_input_tokens(message, model)
        if size <= limit:
            self.remaining = max(0, self.remaining - size - framing)
            return None
        marker = "\n[Tool output truncated. Full result saved in session history. Request a smaller range.]\n"
        if limit < estimate_text_tokens(marker):
            marker = "[truncated]"
        low, high = 0, min(len(content), limit * 4)
        while low < high:
            count = (low + high + 1) // 2
            if estimate_text_tokens(content[:count - count // 2] + marker + content[len(content) - count // 2:]) <= limit:
                low = count
            else:
                high = count - 1
        preview = content[:low - low // 2] + marker + content[len(content) - low // 2:]
        self.remaining = max(0, self.remaining - estimate_text_tokens(preview) - framing)
        return preview


def guard_request(request: LLMRequest, settings: CompactionSettings, *, measured: int = 0) -> None:
    window = resolve_effective_context_window(request.model.context_window, settings)
    if not settings.guard_window or window <= 0:
        return
    estimated = max(measured, estimate_context_tokens(request.messages, model=request.model, system_blocks=request.system_blocks, tools=request.tools))
    limit = input_safety_limit(window, settings)
    if estimated > limit:
        raise ContextWindowError(f"Request requires ~{estimated} input tokens, exceeding the safe limit {limit}. Split the input or increase the window.")
    request.max_output_tokens = min(
        request.max_output_tokens or request.model.max_output_tokens,
        request.model.max_output_tokens, output_reserve(window, settings),
    )
