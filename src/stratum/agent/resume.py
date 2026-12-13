"""Rebuild per-task accounting from committed entries, including compacted turns."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, replace
from typing import Any

from stratum.ai.types import AssistantMessage, ToolResultMessage, Usage, UserMessage
from stratum.session.entries import BranchSummaryEntry, CompactionEntry, MessageEntry, SessionEntry
from stratum.session.run import RunState
from stratum.session.store import SessionManager

from .budget import BudgetConfig, BudgetTracker


def recover_children(session: SessionManager, background: dict[str, dict[str, Any]] | None = None) -> None:
    if not session.path:
        return
    directory = session.path.with_suffix(".children")
    for key, child in {**session.children, **(background or {})}.items():
        if child.get("status") != "running" or not re.fullmatch(r"sub_[a-f0-9]{8}", key):
            continue
        path = directory / f"{key}.jsonl"
        if not path.is_file() or path.is_symlink() or directory.resolve() != directory.absolute():
            continue
        try:
            saved = SessionManager.open(path)
        except (OSError, ValueError):
            continue
        if saved.header.cwd != session.header.cwd or not saved.run:
            continue
        calls = saved.detached_usage
        for entry in saved.get_branch():
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                calls.append(entry.message.usage)
                if saved.run.status == "completed":
                    child["summary"] = entry.message.text[:600]
            elif isinstance(entry, (CompactionEntry, BranchSummaryEntry)) and entry.usage:
                calls.append(entry.usage)
        child["usage"] = Usage.combine(calls).to_dict()
        if saved.run.status in ("completed", "budget_exhausted"):
            child["status"] = saved.run.status


def run_entries(session: SessionManager, state: RunState) -> list[SessionEntry]:
    branch = session.get_branch()
    for index, entry in enumerate(branch):
        if entry.id == state.run_id and isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage):
            return branch[index:]
    raise ValueError("The interrupted task is not on the active branch.")


def restore_tracker(session: SessionManager, state: RunState, limits: BudgetConfig) -> BudgetTracker:
    tracker = BudgetTracker(limits, elapsed=state.elapsed_sec)
    pending: AssistantMessage | None = None
    results: list[ToolResultMessage] = []

    def count_request(message: AssistantMessage) -> None:
        tracker.record_turn(message, results)
        tracker.tool_calls += max(0, len(message.tool_calls) - len(results))
        results.clear()

    entries = run_entries(session, state)
    for entry in entries:
        if isinstance(entry, MessageEntry):
            if isinstance(entry.message, AssistantMessage):
                if pending:
                    count_request(pending)
                pending = entry.message
            elif isinstance(entry.message, ToolResultMessage) and pending:
                results.append(entry.message)
        elif isinstance(entry, (CompactionEntry, BranchSummaryEntry)) and entry.usage:
            tracker.record_usage(entry.usage)
    if pending:
        count_request(pending)
    for usage in session.detached_usage[state.detached_start:]:
        tracker.record_usage(usage)
    anchors = {entry.id for entry in entries}
    for child in session.children.values():
        if child["anchor"] in anchors and child.get("usage"):
            tracker.record_usage(Usage.from_dict(child["usage"]))
    return tracker


def saved_limits(state: RunState) -> BudgetConfig:
    values: dict[str, Any] = dict(state.limits)
    return BudgetConfig(**values)


def extend_limit(state: RunState, new_limit: float) -> BudgetConfig:
    if state.status != "budget_exhausted" or not math.isfinite(new_limit):
        raise ValueError("A finite new limit is only valid for an exhausted task.")
    field = {"max_wall_time": "max_wall_time_sec", "stuck_loop": "max_consecutive_identical_errors"}.get(state.reason, state.reason)
    if field not in asdict(BudgetConfig()) or new_limit <= (state.limits.get(field) or 0):
        raise ValueError("Enter a higher total limit for the exhausted budget.")
    values: dict[str, Any] = dict(state.limits)
    if field not in ("max_cost_usd", "max_wall_time_sec"):
        if not float(new_limit).is_integer():
            raise ValueError("This budget requires a whole number.")
        new_limit = int(new_limit)
    values[field] = new_limit
    return BudgetConfig(**values)


def begin_run(
    session: SessionManager, defaults: BudgetConfig, *, new_limits: BudgetConfig | None = None,
) -> tuple[RunState, BudgetTracker]:
    previous = session.run
    if not previous or not previous.resumable:
        state = RunState("", "running", asdict(defaults), len(session.detached_usage))
        return state, BudgetTracker(defaults)
    limits = new_limits or (saved_limits(previous) if previous.limits else defaults)
    tracker = restore_tracker(session, previous, limits)
    check = tracker.check()
    if check.exceeded:
        session.save_run(replace(previous, status="budget_exhausted", limits=asdict(limits), reason=check.reason or "budget"))
        raise ValueError(f"{check.detail}. Adjust the task budget before resuming or abandon the task.")
    review = set(previous.review_tools)
    review.update(call.name for call in session.unresolved_tools())
    return replace(previous, limits=asdict(limits), status="running", reason="", review_tools=tuple(sorted(review))), tracker
