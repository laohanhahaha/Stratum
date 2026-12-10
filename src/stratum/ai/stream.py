"""Push-based async event stream for normalized LLM provider responses."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from .types import AssistantMessage, AssistantStreamEvent, DoneEvent, ErrorEvent

_SENTINEL = object()


class EventStream[TEvent, TResult]:
    """Push-based async event stream that resolves to a final result."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TEvent | object] = asyncio.Queue()
        self._result_future: asyncio.Future[TResult] | None = None
        self._final_result: TResult | None = None
        self._ended = False

    def _ensure_future(self) -> asyncio.Future[TResult]:
        if self._result_future is None:
            loop = asyncio.get_running_loop()
            self._result_future = loop.create_future()
            if self._ended and self._final_result is not None:
                self._result_future.set_result(self._final_result)
        return self._result_future

    def push(self, event: TEvent) -> None:
        if self._ended:
            return
        self._queue.put_nowait(event)

    def end(self, result: TResult) -> None:
        if self._ended:
            return
        self._ended = True
        self._final_result = result
        self._queue.put_nowait(_SENTINEL)
        if self._result_future is not None and not self._result_future.done():
            self._result_future.set_result(result)

    async def result(self) -> TResult:
        if self._ended and self._final_result is not None:
            return self._final_result
        return await self._ensure_future()

    def __aiter__(self) -> AsyncIterator[TEvent]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[TEvent]:
        while True:
            item = await self._queue.get()
            if item is _SENTINEL:
                break
            yield item  # type: ignore[misc]


class AssistantEventStream(EventStream[AssistantStreamEvent, AssistantMessage]):
    """Typed event stream emitted by all LLM provider adapters."""

    def finish(self, message: AssistantMessage) -> None:
        if message.stop_reason in ("error", "aborted"):
            self.push(ErrorEvent(message=message))
        else:
            self.push(DoneEvent(message=message))
        self.end(message)
