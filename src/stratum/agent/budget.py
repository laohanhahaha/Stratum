"""Multi-dimensional execution budget guard and stuck-loop detector for AgentLoop."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from stratum.ai.types import AssistantMessage, ToolCallContent, ToolResultMessage, Usage

BudgetStopReason = Literal[
    "max_turns",
    "max_wall_time",
    "max_total_tokens",
    "max_cost_usd",
    "max_tool_calls",
    "stuck_loop",
]


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    max_turns: int | None = None
    max_wall_time_sec: float | None = None
    max_total_tokens: int | None = None
    max_cost_usd: float | None = None
    max_tool_calls: int | None = None
    max_consecutive_identical_errors: int = 3

    def with_default_turn_limit(self, limit: int | None) -> BudgetConfig:
        if self.max_turns is not None or limit is None:
            return self
        return replace(self, max_turns=limit)


@dataclass(frozen=True, slots=True)
class BudgetCheckResult:
    exceeded: bool = False
    reason: BudgetStopReason | None = None
    detail: str = ""


class BudgetTracker:
    """Tracks turns, elapsed time, tokens, cost, tool calls, and repeated failing tool calls."""

    def __init__(self, config: BudgetConfig, *, clock_fn=time.monotonic, elapsed: float = 0.0) -> None:
        self.config = config
        self._clock = clock_fn
        self._start_time = clock_fn() - elapsed
        self.stop_reason: BudgetStopReason | None = None
        self.turns = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.tool_calls = 0
        self._last_error_sig: str | None = None
        self._consecutive_error_count = 0

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, self._clock() - self._start_time)

    def _signature_for_error(self, tc: ToolCallContent) -> str:
        raw = json.dumps({"name": tc.name, "args": tc.arguments}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def record_usage(self, usage: Usage) -> None:
        self.total_tokens += usage.total_tokens
        self.total_cost_usd += usage.cost.total

    def record_turn(
        self,
        assistant_msg: AssistantMessage,
        tool_results: Sequence[ToolResultMessage],
    ) -> None:
        self.turns += 1
        self.record_usage(assistant_msg.usage)
        self.tool_calls += len(tool_results)

        if not tool_results:
            self._last_error_sig = None
            self._consecutive_error_count = 0
            return

        calls_by_id = {tc.id: tc for tc in assistant_msg.tool_calls}
        all_errors = all(tr.is_error for tr in tool_results)
        if all_errors:
            sigs = [
                self._signature_for_error(calls_by_id[tr.tool_call_id])
                for tr in tool_results
                if tr.tool_call_id in calls_by_id
            ]
            batch_sig = "|".join(sigs) if sigs else "unknown_error"
            if batch_sig == self._last_error_sig:
                self._consecutive_error_count += 1
            else:
                self._last_error_sig = batch_sig
                self._consecutive_error_count = 1
        else:
            self._last_error_sig = None
            self._consecutive_error_count = 0

    def check(self) -> BudgetCheckResult:
        cfg = self.config
        if cfg.max_turns is not None and self.turns >= cfg.max_turns:
            return BudgetCheckResult(True, "max_turns", f"Reached max_turns={cfg.max_turns}")
        if cfg.max_wall_time_sec is not None and self.elapsed_sec >= cfg.max_wall_time_sec:
            return BudgetCheckResult(
                True,
                "max_wall_time",
                f"Elapsed {self.elapsed_sec:.1f}s >= max_wall_time_sec={cfg.max_wall_time_sec:.1f}s",
            )
        if cfg.max_total_tokens is not None and self.total_tokens >= cfg.max_total_tokens:
            return BudgetCheckResult(
                True,
                "max_total_tokens",
                f"Used {self.total_tokens} tokens >= max_total_tokens={cfg.max_total_tokens}",
            )
        if cfg.max_cost_usd is not None and self.total_cost_usd >= cfg.max_cost_usd:
            return BudgetCheckResult(
                True,
                "max_cost_usd",
                f"Spent ${self.total_cost_usd:.4f} >= max_cost_usd=${cfg.max_cost_usd:.4f}",
            )
        if cfg.max_tool_calls is not None and self.tool_calls >= cfg.max_tool_calls:
            return BudgetCheckResult(
                True,
                "max_tool_calls",
                f"Executed {self.tool_calls} tool calls >= max_tool_calls={cfg.max_tool_calls}",
            )
        if (
            cfg.max_consecutive_identical_errors > 0
            and self._consecutive_error_count >= cfg.max_consecutive_identical_errors
        ):
            return BudgetCheckResult(
                True,
                "stuck_loop",
                f"Same failing tool call repeated {self._consecutive_error_count} consecutive times",
            )
        return BudgetCheckResult(False)
