"""Push-based async event stream for normalized LLM provider responses."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any, cast

from .types import AssistantMessage, AssistantStreamEvent, DoneEvent, ErrorEvent

_SENTINEL = object()


class EventStream[TEvent, TResult]:
    """Push-based async event stream that resolves to a final result."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TEvent | object] = asyncio.Queue()
        self._done = asyncio.Event()
        self._final_result: TResult | None = None
        self._error: BaseException | None = None
        self._producer: asyncio.Task[None] | None = None

    def start(self, producer: Coroutine[Any, Any, None]) -> None:
        self._producer = asyncio.create_task(producer)
        self._producer.add_done_callback(self._producer_finished)

    def add_done_callback(self, callback: Callable[[], None]) -> None:
        """Release producer resources even when cancelled before its coroutine starts."""
        if self._producer is None:
            callback()
        else:
            self._producer.add_done_callback(lambda _: callback())

    def _producer_finished(self, producer: asyncio.Task[None]) -> None:
        self._producer = None
        if producer.cancelled():
            self.fail(asyncio.CancelledError())
        elif (error := producer.exception()) is not None:
            self.fail(error)

    async def aclose(self, *, grace: float = 0) -> None:
        producer = self._producer
        if producer is not None and producer is not asyncio.current_task():
            if grace > 0 and not self.done:
                await asyncio.wait([producer], timeout=grace)
            if not self.done:
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
        if not self.done:
            self.fail(asyncio.CancelledError())

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def push(self, event: TEvent) -> None:
        if self.done:
            return
        self._queue.put_nowait(event)

    def end(self, result: TResult) -> None:
        if self.done:
            return
        self._final_result = result
        self._done.set()
        self._queue.put_nowait(_SENTINEL)

    def fail(self, error: BaseException) -> None:
        if self.done:
            return
        self._error = error
        self._done.set()
        self._queue.put_nowait(_SENTINEL)

    async def result(self) -> TResult:
        await self._done.wait()
        if self._error is not None:
            raise self._error
        return cast(TResult, self._final_result)

    def __aiter__(self) -> AsyncIterator[TEvent]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[TEvent]:
        while True:
            item = await self._queue.get()
            if item is _SENTINEL:
                if self._error is not None:
                    raise self._error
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
