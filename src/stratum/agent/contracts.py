"""Domain-agnostic Kernel extension protocols for recovery, rollback, and access governance."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from stratum.ai.types import AssistantMessage, ToolCallContent

from .types import AgentTool, BeforeToolCallResult

if TYPE_CHECKING:
    from stratum.session.store import SessionManager


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Kernel-level human-in-the-loop approval request for risky or unverified tool calls."""

    tool_name: str
    arguments: dict[str, object]
    reason: str


ApprovalCallback = Callable[[ApprovalRequest], Awaitable[bool] | bool]


@dataclass(frozen=True, slots=True)
class RecoveryCheckResult:
    """Domain state verification report returned by a RecoveryVerifier before resuming a run."""

    name: str
    checks: dict[str, str] = field(default_factory=dict)
    review_tools: tuple[str, ...] = ()
    summary_label: str = "State checks"

    @property
    def has_uncertain_state(self) -> bool:
        return any(status not in ("verified", "unchanged") for status in self.checks.values())


class RecoveryVerifier(Protocol):
    """Domain verifier that inspects persisted side effects after an interruption or restart."""

    name: str

    def inspect_recovery(
        self,
        session: SessionManager,
        anchors: set[str],
    ) -> RecoveryCheckResult: ...


class RollbackProvider(Protocol):
    """Domain rollback provider that restores state anchored to a session entry."""

    name: str

    def rollback_to(self, session: SessionManager, target_entry_id: str | None) -> Any: ...


class AccessPolicy(Protocol):
    """Structural contract for domain access-control policies."""

    plan_mode: bool

    async def before_tool_call(
        self,
        assistant_message: AssistantMessage,
        tool_call: ToolCallContent,
        *,
        tool: AgentTool | None = None,
        role_registry: Any | None = None,
    ) -> BeforeToolCallResult | None: ...

    async def review_interrupted(
        self,
        tool_call: ToolCallContent,
        *,
        tool: AgentTool | None = None,
    ) -> BeforeToolCallResult | None: ...
