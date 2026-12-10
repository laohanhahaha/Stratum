"""Provider adapter interface and deterministic FauxProvider for testing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Protocol

import httpx

from ..stream import AssistantEventStream
from ..types import (
    AssistantMessage,
    LLMRequest,
    StreamStartEvent,
    TextContent,
    TextDeltaEvent,
    ThinkingContent,
    ThinkingDeltaEvent,
    ToolCallContent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


class ProviderAdapter(Protocol):
    """Protocol implemented by every LLM API adapter."""

    def stream(
        self,
        request: LLMRequest,
        *,
        api_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> AssistantEventStream: ...


def make_error_message(request: LLMRequest, error_message: str, *, aborted: bool = False) -> AssistantMessage:
    return AssistantMessage(
        content=(),
        provider=request.model.provider,
        model=request.model.model_id,
        api=request.model.api,
        stop_reason="aborted" if aborted else "error",
        error_message=error_message,
    )


FauxHandler = Callable[[LLMRequest, int], AssistantMessage]


class FauxProvider:
    """Deterministic in-memory provider for unit/integration tests without real API keys."""

    def __init__(
        self,
        responses: Sequence[AssistantMessage] | None = None,
        handler: FauxHandler | None = None,
    ) -> None:
        self._responses = list(responses) if responses is not None else []
        self._handler = handler
        self.requests: list[LLMRequest] = []
        self._call_index = 0

    def stream(
        self,
        request: LLMRequest,
        *,
        api_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> AssistantEventStream:
        stream = AssistantEventStream()
        self.requests.append(request)
        call_idx = self._call_index
        self._call_index += 1

        async def _run() -> None:
            stream.push(StreamStartEvent())
            if cancel_event is not None and cancel_event.is_set():
                stream.finish(make_error_message(request, "Request aborted", aborted=True))
                return

            if self._handler is not None:
                message = self._handler(request, call_idx)
            elif call_idx < len(self._responses):
                message = self._responses[call_idx]
            else:
                message = make_error_message(request, f"FauxProvider exhausted at call #{call_idx}")
                stream.finish(message)
                return

            for idx, block in enumerate(message.content):
                if isinstance(block, ThinkingContent):
                    stream.push(ThinkingDeltaEvent(delta=block.thinking, content_index=idx))
                elif isinstance(block, TextContent):
                    stream.push(TextDeltaEvent(delta=block.text, content_index=idx))
                elif isinstance(block, ToolCallContent):
                    stream.push(ToolCallStartEvent(id=block.id, name=block.name, content_index=idx))
                    stream.push(ToolCallEndEvent(tool_call=block, content_index=idx))
            stream.finish(message)

        asyncio.get_running_loop().create_task(_run())
        return stream
