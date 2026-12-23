"""Core types and lifecycle hooks for the event-driven agent loop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import FallbackGuard, RetryConfig
from stratum.ai.types import (
    AssistantMessage,
    AssistantStreamEvent,
    CacheRetention,
    InputBlock,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    TextContent,
    ThinkingLevel,
    ToolCallContent,
    ToolResultMessage,
    ToolSchema,
    Usage,
    UserMessage,
)

from .budget import BudgetConfig, BudgetStopReason, BudgetTracker

if TYPE_CHECKING:
    from .trace import TraceRecorder

ToolExecutionMode = Literal["sequential", "parallel"]
ToolSideEffect = Literal["read_only", "mutating", "external"]


@dataclass(frozen=True, slots=True)
class AgentToolResult:
    content: tuple[InputBlock, ...]
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def text(cls, text: str, *, is_error: bool = False, details: dict[str, Any] | None = None) -> AgentToolResult:
        return cls(content=(TextContent(text=text),), is_error=is_error, details=details or {})


class _ToolExecutor(Protocol):
    """Common execution contract for tools with static or session-specific schemas."""

    name: str
    description: str

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult: ...


class StaticSchemaTool(_ToolExecutor, Protocol):
    parameters: ClassVar[dict[str, Any]]


class BoundSchemaTool(_ToolExecutor, Protocol):
    @property
    def parameters(self) -> dict[str, Any]: ...


AgentTool = StaticSchemaTool | BoundSchemaTool


def tool_side_effect(tool: AgentTool | None) -> ToolSideEffect:
    """
    Return the declared side-effect class of a tool.
    Defaults FAIL-CLOSED to 'mutating' when undeclared or unknown so missing plugin metadata
    never relaxes recovery or read-only safety gates.
    """
    if tool is None:
        return "mutating"
    declared = getattr(tool, "side_effect", None)
    if declared in ("read_only", "mutating", "external"):
        return declared
    return "mutating"


def is_read_only_tool(tool: AgentTool | None) -> bool:
    """True only when a tool explicitly declares `side_effect == 'read_only'`."""
    return tool_side_effect(tool) == "read_only"


def tool_to_schema(tool: AgentTool) -> ToolSchema:
    return ToolSchema(name=tool.name, description=tool.description, parameters=tool.parameters,
                      kind=getattr(tool, "schema_kind", "function"))


@dataclass(frozen=True, slots=True)
class ToolRoute:
    call: ToolCallContent
    tool: AgentTool | None
    error: str | None = None
    authorized: Callable[[], bool] | None = None


class ToolRouter(Protocol):
    """Resolve optional targets against the history actually shown for this request."""

    def lookup(self, name: str) -> AgentTool | None: ...

    def route(self, call: ToolCallContent, history: Sequence[LLMMessage], tools: dict[str, AgentTool]) -> ToolRoute | None: ...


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
    content: tuple[InputBlock, ...] | None = None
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


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    messages: list[LLMMessage]
    usage: Usage


PrepareNextTurnHook = Callable[
    [list[LLMMessage], "AgentLoopConfig"],
    Awaitable[list[LLMMessage] | PreparedTurn | None] | list[LLMMessage] | PreparedTurn | None,
]
OnMessageCompleteHook = Callable[[LLMMessage], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class AgentLoopConfig:
    model: ModelSpec
    system_blocks: list[SystemBlock] = field(default_factory=list)
    tools: Sequence[AgentTool] = ()
    _tool_schemas: tuple[ToolSchema, ...] = field(init=False, repr=False)
    registry: ProviderRegistry = field(default_factory=lambda: DEFAULT_REGISTRY)
    api_key: str | None = None
    cache_key: str | None = None
    cache_retention: CacheRetention = "short"
    thinking_level: ThinkingLevel = "off"
    max_output_tokens: int | None = None
    temperature: float | None = None
    tool_execution_mode: ToolExecutionMode = "sequential"
    max_turns: int | None = None
    budget: BudgetConfig | None = None
    budget_tracker: BudgetTracker | None = None
    stage_tool_result: Callable[[ToolResultMessage], None] | None = None
    retry_config: RetryConfig | None = None
    fallback_models: tuple[ModelSpec, ...] = ()
    build_request: BuildRequestHook | None = None
    prepare_next_turn: PrepareNextTurnHook | None = None
    before_tool_call: BeforeToolCallHook | None = None
    after_tool_call: AfterToolCallHook | None = None
    on_message_complete: OnMessageCompleteHook | None = None
    trace: TraceRecorder | None = None
    fallback_guard: FallbackGuard | None = None
    tool_router: ToolRouter | None = None
    take_steering: Callable[[], UserMessage | None] | None = None
    has_steering: Callable[[], bool] | None = None
    llm_timeout_sec: float | None = None
    tool_timeout_sec: float | None = None

    def __post_init__(self) -> None:
        tools = tuple(self.tools)
        object.__setattr__(self, "tools", tools)
        object.__setattr__(self, "_tool_schemas", tuple(deepcopy(tool_to_schema(tool)) for tool in tools))

    def tool_schemas(self) -> list[ToolSchema]:
        return deepcopy(list(self._tool_schemas))

    def validate_tool_schemas(self, schemas: Sequence[ToolSchema]) -> None:
        actual = {schema.name: schema for schema in schemas}
        if len(actual) != len(schemas) or actual != {schema.name: schema for schema in self._tool_schemas}:
            raise ValueError("Request tools must match the active tool snapshot")

    def tool_executors(self) -> dict[str, AgentTool]:
        executors: dict[str, AgentTool] = {}
        for schema, tool in zip(self._tool_schemas, self.tools, strict=True):
            if schema.name in executors:
                raise ValueError(f"Duplicate tool name '{schema.name}' in AgentLoopConfig.tools")
            executors[schema.name] = tool
        return executors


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
