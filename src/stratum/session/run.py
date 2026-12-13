"""Durable execution metadata kept outside the conversation tree."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

RunStatus = Literal["running", "paused", "interrupted", "budget_exhausted", "completed", "cancelled"]


@dataclass(frozen=True, slots=True)
class RunState:
    run_id: str
    status: RunStatus
    limits: dict[str, int | float | None]
    detached_start: int
    elapsed_sec: float = 0.0
    reason: str = ""
    review_tools: tuple[str, ...] = ()

    @property
    def resumable(self) -> bool:
        return self.status in ("paused", "interrupted", "budget_exhausted")

    def interrupt_if_running(self) -> RunState:
        if self.status == "running":
            return replace(self, status="interrupted", reason="process_interrupted")
        return self
