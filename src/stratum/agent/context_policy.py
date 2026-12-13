"""Per-turn context selection with explicit operations for persisting history changes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from stratum.ai.types import LLMMessage, ModelSpec


@dataclass(frozen=True, slots=True)
class ContextTurn:
    messages: tuple[LLMMessage, ...]
    model: ModelSpec
    should_compact: Callable[[], bool]
    compact: Callable[[], Awaitable[list[LLMMessage] | None]]
    prefetch: Callable[[bool], Awaitable[list[LLMMessage] | None]] | None = None


ContextPolicy = Callable[[ContextTurn], Awaitable[Sequence[LLMMessage] | None] | Sequence[LLMMessage] | None]


async def compaction_only(turn: ContextTurn) -> list[LLMMessage] | None:
    if turn.should_compact():
        return await turn.compact()
    return None


async def async_compaction(turn: ContextTurn) -> list[LLMMessage] | None:
    """Start a draft early and switch views only at the usual hard threshold."""
    return await turn.prefetch(False) if turn.prefetch is not None else await compaction_only(turn)


async def session_async_compaction(turn: ContextTurn) -> list[LLMMessage] | None:
    """Keep the speculative summary available across consecutive prompts of this session."""
    return await turn.prefetch(True) if turn.prefetch is not None else await compaction_only(turn)
