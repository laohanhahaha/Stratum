"""Core types and lifecycle hooks for the event-driven agent loop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.types import (
    AssistantMessage,
    AssistantStreamEvent,
    CacheRetention,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    TextContent,
    ThinkingLevel,
    ToolCallContent,
    ToolResultMessage,
    ToolSchema,
)

from .budget import BudgetConfig, BudgetStopReason

if TYPE_CHECKING:
    from .trace import TraceRecorder

ToolExecutionMode = Literal["sequential", "parallel"]


@dataclass(frozen=True, slots=True)
class AgentToolResult:
    content: tuple[TextContent, ...]
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def text(cls, text: str, *, is_error: bool = False, details: dict[str, Any] | None = None) -> AgentToolResult:
        return cls(content=(TextContent(text=text),), is_error=is_error, details=details or {})


class AgentTool(Protocol):
    """Protocol implemented by all built-in and custom agent tools."""

    name: str
    description: str
    parameters: ClassVar[dict[str, Any]]

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult: ...


def tool_to_schema(tool: AgentTool) -> ToolSchema:
    return ToolSchema(name=tool.name, description=tool.description, parameters=tool.parameters)


ToolDecisionKind = Literal["allow", "deny", "require_approval"]


@dataclass(frozen=True, slots=True)
class BeforeToolCallResult:
    block: bool = False
    reason: str | None = None
    decision: ToolDecisionKind | None = None

    @property
    def effective_decision(self) -> ToolDecisionKind:
        if self.decision is not None:
            return self.decision
        return "deny" if self.block else "allow"

    @property
    def should_block(self) -> bool:
        return self.block or self.effective_decision in ("deny", "require_approval")

    @classmethod
    def allow(cls) -> BeforeToolCallResult:
        return cls(block=False, decision="allow")

    @classmethod
    def deny(cls, reason: str) -> BeforeToolCallResult:
        return cls(block=True, reason=reason, decision="deny")

    @classmethod
    def require_approval(cls, reason: str) -> BeforeToolCallResult:
        return cls(block=True, reason=reason, decision="require_approval")


@dataclass(frozen=True, slots=True)
class AfterToolCallResult:
    content: tuple[TextContent, ...] | None = None
    is_error: bool | None = None
    details: dict[str, Any] | None = None


BeforeToolCallHook = Callable[
    [AssistantMessage, ToolCallContent],
    Awaitable[BeforeToolCallResult | None] | BeforeToolCallResult | None,
]
AfterToolCallHook = Callable[
    [AssistantMessage, ToolCallContent, AgentToolResult],
    Awaitable[AfterToolCallResult | None] | AfterToolCallResult | None,
]
BuildRequestHook = Callable[
    [list[LLMMessage], "AgentLoopConfig"],
    Awaitable[LLMRequest] | LLMRequest,
]
PrepareNextTurnHook = Callable[
    [list[LLMMessage], "AgentLoopConfig"],
    Awaitable[list[LLMMessage] | None] | list[LLMMessage] | None,
]
OnMessageCompleteHook = Callable[[LLMMessage], Awaitable[None] | None]


@dataclass(slots=True)
class AgentLoopConfig:
    model: ModelSpec
    system_blocks: list[SystemBlock] = field(default_factory=list)
    tools: list[AgentTool] = field(default_factory=list)
    registry: ProviderRegistry = field(default_factory=lambda: DEFAULT_REGISTRY)
    api_key: str | None = None
    cache_key: str | None = None
    cache_retention: CacheRetention = "short"
    thinking_level: ThinkingLevel = "off"
    max_output_tokens: int | None = None
    temperature: float | None = None
    tool_execution_mode: ToolExecutionMode = "sequential"
    max_turns: int = 40
    budget: BudgetConfig | None = None
    retry_config: RetryConfig | None = None
    fallback_models: tuple[ModelSpec, ...] = ()
    build_request: BuildRequestHook | None = None
    prepare_next_turn: PrepareNextTurnHook | None = None
    before_tool_call: BeforeToolCallHook | None = None
    after_tool_call: AfterToolCallHook | None = None
    on_message_complete: OnMessageCompleteHook | None = None
    trace: TraceRecorder | None = None


# --- Agent loop events ---


@dataclass(frozen=True, slots=True)
class AgentStartEvent:
    type: Literal["agent_start"] = "agent_start"


@dataclass(frozen=True, slots=True)
class TurnStartEvent:
    turn_index: int
    type: Literal["turn_start"] = "turn_start"


@dataclass(frozen=True, slots=True)
class AssistantStreamForwardEvent:
    event: AssistantStreamEvent
    type: Literal["assistant_stream"] = "assistant_stream"


@dataclass(frozen=True, slots=True)
class MessageEndEvent:
    message: LLMMessage
    type: Literal["message_end"] = "message_end"


@dataclass(frozen=True, slots=True)
class ToolExecutionStartEvent:
    tool_call: ToolCallContent
    type: Literal["tool_execution_start"] = "tool_execution_start"


@dataclass(frozen=True, slots=True)
class ToolExecutionEndEvent:
    tool_call: ToolCallContent
    result: AgentToolResult
    type: Literal["tool_execution_end"] = "tool_execution_end"


@dataclass(frozen=True, slots=True)
class TurnEndEvent:
    turn_index: int
    assistant_message: AssistantMessage
    tool_results: tuple[ToolResultMessage, ...]
    type: Literal["turn_end"] = "turn_end"


@dataclass(frozen=True, slots=True)
class BudgetExceededEvent:
    reason: BudgetStopReason
    detail: str
    type: Literal["budget_exceeded"] = "budget_exceeded"


@dataclass(frozen=True, slots=True)
class AgentEndEvent:
    messages: tuple[LLMMessage, ...]
    type: Literal["agent_end"] = "agent_end"


AgentEvent = (
    AgentStartEvent
    | TurnStartEvent
    | AssistantStreamForwardEvent
    | MessageEndEvent
    | ToolExecutionStartEvent
    | ToolExecutionEndEvent
    | TurnEndEvent
    | BudgetExceededEvent
    | AgentEndEvent
)

AgentEventSink = Callable[[AgentEvent], Awaitable[None] | None]
