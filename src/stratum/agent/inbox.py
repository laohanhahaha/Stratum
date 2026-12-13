"""In-memory, single-event-loop delivery of steering and follow-up messages."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from stratum.ai.types import LLMMessage, UserMessage

if TYPE_CHECKING:
    from .runtime import AgentSession


class SteeringInbox:
    def __init__(self) -> None:
        self.pending: list[tuple[str, asyncio.Future[bool]]] = []
        self.delivering: list[asyncio.Future[bool]] = []

    def add(self, text: str) -> asyncio.Future[bool]:
        receipt = asyncio.get_running_loop().create_future()
        self.pending.append((text, receipt))
        return receipt

    def waiting(self) -> bool:
        return any(not receipt.done() for _, receipt in self.pending)

    def take(self) -> UserMessage | None:
        batch, self.pending = self.pending, []
        texts = []
        for text, receipt in batch:
            if not receipt.done():
                self.delivering.append(receipt)
                texts.append(text)
        return UserMessage("\n\n".join(texts)) if texts else None

    def acknowledge(self, delivered: bool) -> None:
        for receipt in self.delivering:
            if not receipt.done():
                receipt.set_result(delivered)
        self.delivering.clear()

    def close(self) -> None:
        self.delivering.extend(receipt for _, receipt in self.pending)
        self.pending.clear()
        self.acknowledge(False)


@dataclass(slots=True)
class _Followup:
    text: str
    collect: bool
    interrupt: bool
    navigation_version: int
    result: asyncio.Future[list[LLMMessage]]


class PromptQueue:
    def __init__(self, agent: AgentSession) -> None:
        self.agent = agent
        self.pending: deque[_Followup] = deque()
        self.worker: asyncio.Task[None] | None = None

    def submit(self, text: str, *, interrupt: bool, collect: bool) -> asyncio.Future[list[LLMMessage]]:
        if interrupt and (collect or any(item.interrupt for item in self.pending)):
            raise ValueError("Only one unmerged interrupt may be pending")
        result = asyncio.get_running_loop().create_future()
        item = _Followup(text, collect, interrupt, self.agent.session.navigation_version, result)
        if interrupt:
            self.pending.appendleft(item)
            self.agent.interrupt("redirect")
        else:
            self.pending.append(item)
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain(), name="stratum-prompt-queue")
        return result

    def _fail_pending(self, error: BaseException) -> None:
        while self.pending:
            result = self.pending.popleft().result
            if not result.done():
                if isinstance(error, asyncio.CancelledError):
                    result.cancel()
                else:
                    result.set_exception(error)

    async def _drain(self) -> None:
        batch: list[_Followup] = []
        try:
            await self.agent.wait_idle()
            while self.pending:
                first = self.pending.popleft()
                if first.result.cancelled():
                    continue
                batch = [first]
                while first.collect and self.pending and self.pending[0].collect:
                    item = self.pending.popleft()
                    if not item.result.cancelled():
                        batch.append(item)
                session = self.agent.session
                if any(item.navigation_version != session.navigation_version for item in batch):
                    raise RuntimeError("Queued prompt belongs to a previous branch")
                if session.run and session.run.resumable and not (
                    first.interrupt and session.run.status == "interrupted" and session.run.reason == "redirect"
                ):
                    raise RuntimeError("Resume or abandon the interrupted task before sending follow-ups")
                stream = self.agent.prompt("\n\n".join(item.text for item in batch))
                messages = await stream.result()
                for item in batch:
                    if not item.result.done():
                        item.result.set_result(messages.copy())
                batch = []
        except (Exception, asyncio.CancelledError) as exc:
            self.pending.extendleft(batch)
            self._fail_pending(exc)

    async def close(self) -> None:
        self._fail_pending(asyncio.CancelledError())
        if self.worker and self.worker is not asyncio.current_task():
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
