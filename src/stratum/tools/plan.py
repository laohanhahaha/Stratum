"""Structured execution plan state and UpdatePlanTool for semi-hard Plan Mode."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from stratum.agent.hooks import BaseHarnessHook
from stratum.agent.types import AgentToolResult
from stratum.ai.types import ToolResultMessage
from stratum.session import MessageEntry, SessionManager

if TYPE_CHECKING:
    from stratum.agent.runtime import AgentSession

PlanStepStatus = Literal["pending", "in_progress", "done", "blocked"]
_VALID_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "done", "blocked"})


@dataclass(frozen=True, slots=True)
class PlanStep:
    title: str
    status: PlanStepStatus = "pending"
    note: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "status": self.status, "note": self.note}


@dataclass(slots=True)
class PlanTracker:
    """In-session structured execution plan tracked across Plan Mode and Build Mode."""

    goal: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    approved: bool = False

    def update(self, steps: list[PlanStep], *, goal: str | None = None) -> None:
        next_goal = self.goal if goal is None else goal.strip()
        if next_goal != self.goal or self.steps != steps:
            self.approved = False
        self.goal = next_goal
        self.steps = list(steps)

    def create_hook(self) -> PlanStateHook:
        return PlanStateHook(self)

    def restore(self, session: SessionManager) -> None:
        self.goal, self.steps, self.approved = "", [], False
        for entry in reversed(session.get_branch()):
            if not isinstance(entry, MessageEntry) or not isinstance(entry.message, ToolResultMessage):
                continue
            result = entry.message
            if result.tool_name == "update_plan" and not result.is_error and "plan" in result.details:
                plan = result.details["plan"]
                self.update([PlanStep(**step) for step in plan["steps"]], goal=plan["goal"])
                return

    @property
    def done_count(self) -> int:
        return sum(1 for s in self.steps if s.status == "done")

    @property
    def incomplete_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status != "done"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "approved": self.approved,
            "done_count": self.done_count,
            "total_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
        }

    def render_markdown(self) -> str:
        if not self.steps:
            return "(empty plan)"
        icon = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "blocked": "[!]"}
        lines: list[str] = []
        if self.goal:
            lines.append(f"Goal: {self.goal}")
        for idx, s in enumerate(self.steps, start=1):
            suffix = f" — {s.note}" if s.note else ""
            lines.append(f"{idx}. {icon[s.status]} {s.title}{suffix}")
        return "\n".join(lines)


class PlanStateHook(BaseHarnessHook):
    name = "plan_restore"
    priority = 90

    def __init__(self, tracker: PlanTracker) -> None:
        self.tracker = tracker

    def on_setup(self, session: AgentSession) -> None:
        if session.session.entries:
            self.on_state_restored(session)

    def on_state_restored(self, session: AgentSession) -> None:
        self.tracker.restore(session.session)

    def on_policy_changed(self, session: AgentSession) -> None:
        self.tracker.approved = bool(self.tracker.steps) and not session.plan_mode


class UpdatePlanTool:
    name = "update_plan"
    side_effect = "mutating"
    description = (
        "Publish or update the structured step-by-step execution plan for the current task. "
        "In Plan Mode, inspect available information, call update_plan with concrete steps, "
        "and wait for user approval before making changes."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "goal": {"type": "string", "description": "Short summary of the overall task goal."},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Concise imperative step title."},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "blocked"],
                        },
                        "note": {"type": "string", "description": "Optional brief detail or file target."},
                    },
                    "required": ["title", "status"],
                },
            },
        },
        "required": ["steps"],
    }

    def __init__(self, tracker: PlanTracker) -> None:
        self.tracker = tracker

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        raw_steps = args.get("steps")
        if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= 12:
            return AgentToolResult.text("update_plan requires 1 to 12 steps.", is_error=True)
        if not isinstance(args.get("goal", ""), str):
            return AgentToolResult.text("Plan goal must be a string.", is_error=True)

        parsed: list[PlanStep] = []
        for item in raw_steps:
            if not isinstance(item, dict):
                return AgentToolResult.text("Every plan step must be an object with 'title' and 'status'.", is_error=True)
            if not all(isinstance(item.get(key, ""), str) for key in ("title", "status", "note")):
                return AgentToolResult.text("Plan step fields must be strings.", is_error=True)
            title = item.get("title", "").strip()
            status_raw = item.get("status", "")
            if not title:
                return AgentToolResult.text("Plan step 'title' must be non-empty.", is_error=True)
            if status_raw not in _VALID_STATUSES:
                return AgentToolResult.text(f"Invalid step status '{status_raw}'.", is_error=True)
            note = item.get("note", "").strip()
            parsed.append(PlanStep(title=title, status=cast(PlanStepStatus, status_raw), note=note))

        self.tracker.update(parsed, goal=args.get("goal"))
        return AgentToolResult.text(
            f"Plan updated ({self.tracker.done_count}/{len(parsed)} done):\n{self.tracker.render_markdown()}",
            details={"op": "update_plan", "plan": self.tracker.to_dict()},
        )
