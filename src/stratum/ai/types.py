"""Core unified types for multi-protocol LLM streaming and prompt-cache accounting."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

ApiType = Literal[
    "openai-completions",
    "openai-responses",
    "anthropic-messages",
    "google-genai",
    "faux",
]

StopReason = Literal["stop", "length", "tool_use", "error", "aborted"]
ThinkingLevel = Literal["off", "low", "medium", "high"]
CacheRetention = Literal["none", "short", "long"]


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class TextContent:
    text: str
    type: Literal["text"] = "text"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "text": self.text}


@dataclass(frozen=True, slots=True)
class ImageContent:
    """A durable image reference with a text projection for summaries and text-only models."""

    url: str
    mime_type: str = "image/png"
    alt: str = ""
    type: Literal["image"] = field(init=False, default="image")

    def __post_init__(self) -> None:
        parsed = urlsplit(self.url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or len(self.url) > 4096 or any(char.isspace() for char in self.url)):
            raise ValueError("Use an HTTPS image reference without credentials or inline data")
        if self.mime_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
            raise ValueError("Unsupported image MIME type")
        if len(self.alt) > 1024:
            raise ValueError("Image description exceeds 1024 characters")

    @property
    def text(self) -> str:
        return f"[Image reference: {self.alt or self.mime_type}]"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "url": self.url, "mime_type": self.mime_type, "alt": self.alt}


InputBlock = TextContent | ImageContent
PromptContent = str | tuple[InputBlock, ...]


def _input_block(data: dict[str, Any]) -> InputBlock:
    if data.get("type", "text") == "text":
        return TextContent(text=str(data.get("text", "")))
    if data["type"] == "image":
        return ImageContent(data["url"], data.get("mime_type", "image/png"), data.get("alt", ""))
    raise ValueError(f"Invalid input block type: {data['type']!r}")


@dataclass(frozen=True, slots=True)
class ThinkingContent:
    thinking: str
    signature: str | None = None
    type: Literal["thinking"] = "thinking"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "thinking": self.thinking}
        if self.signature is not None:
            data["signature"] = self.signature
        return data


@dataclass(frozen=True, slots=True)
class ToolCallContent:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    type: Literal["tool_call"] = "tool_call"
    resolved_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            **({"resolved_name": self.resolved_name} if self.resolved_name else {}),
        }


ContentBlock = TextContent | ThinkingContent | ToolCallContent


def content_block_from_dict(data: dict[str, Any]) -> ContentBlock:
    block_type = data.get("type")
    if block_type == "text":
        return TextContent(text=str(data.get("text", "")))
    if block_type == "thinking":
        sig = data.get("signature")
        return ThinkingContent(
            thinking=str(data.get("thinking", "")),
            signature=str(sig) if sig is not None else None,
        )
    if block_type == "tool_call":
        args = data.get("arguments")
        return ToolCallContent(
            id=str(data["id"]),
            name=str(data["name"]),
            arguments=args if isinstance(args, dict) else {},
            resolved_name=data.get("resolved_name"),
        )
    raise ValueError(f"Unknown content block type: {block_type!r}")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0

    @property
    def total(self) -> float:
        return self.input + self.output + self.cache_read + self.cache_write

    def to_dict(self) -> dict[str, float]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "total": self.total,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CostBreakdown:
        return cls(
            input=float(data.get("input", 0.0)),
            output=float(data.get("output", 0.0)),
            cache_read=float(data.get("cache_read", 0.0)),
            cache_write=float(data.get("cache_write", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class Usage:
    """Normalized token usage where prompt_tokens = input + cache_read + cache_write."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost: CostBreakdown = field(default_factory=CostBreakdown)

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    @classmethod
    def combine(cls, items: Sequence[Usage]) -> Usage:
        return cls(
            input_tokens=sum(item.input_tokens for item in items),
            output_tokens=sum(item.output_tokens for item in items),
            cache_read_tokens=sum(item.cache_read_tokens for item in items),
            cache_write_tokens=sum(item.cache_write_tokens for item in items),
            reasoning_tokens=sum(item.reasoning_tokens for item in items),
            cost=CostBreakdown(
                input=sum(item.cost.input for item in items),
                output=sum(item.cost.output for item in items),
                cache_read=sum(item.cost.cache_read for item in items),
                cache_write=sum(item.cost.cache_write for item in items),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost": self.cost.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
        cost_data = data.get("cost")
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cache_read_tokens=int(data.get("cache_read_tokens", 0)),
            cache_write_tokens=int(data.get("cache_write_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            cost=CostBreakdown.from_dict(cost_data) if isinstance(cost_data, dict) else CostBreakdown(),
        )


@dataclass(frozen=True, slots=True)
class ModelCost:
    """Prices in USD per 1 million tokens."""

    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider: str
    model_id: str
    api: ApiType
    context_window: int = 128_000
    max_output_tokens: int = 8_192
    cost: ModelCost = field(default_factory=ModelCost)
    base_url: str | None = None
    supports_reasoning: bool = False
    supports_cache_control: bool = False
    supports_images: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model_id}"


@dataclass(frozen=True, slots=True)
class CacheBreakpoint:
    zone: Literal["static_prefix", "semi_static_boundary"]
    ttl: Literal["short", "long"] = "short"


@dataclass(frozen=True, slots=True)
class SystemBlock:
    text: str
    cache_breakpoint: CacheBreakpoint | None = None


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, Any]
    kind: Literal["function", "search", "gateway"] = "function"


@dataclass(frozen=True, slots=True)
class UserMessage:
    content: PromptContent
    timestamp: int = field(default_factory=now_ms)
    cache_breakpoint: CacheBreakpoint | None = None
    role: Literal["user"] = "user"

    @property
    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(block.text for block in self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content if isinstance(self.content, str) else [b.to_dict() for b in self.content],
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    content: tuple[ContentBlock, ...]
    provider: str
    model: str
    api: ApiType
    usage: Usage = field(default_factory=Usage)
    stop_reason: StopReason = "stop"
    error_message: str | None = None
    timestamp: int = field(default_factory=now_ms)
    role: Literal["assistant"] = "assistant"

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, TextContent))

    @property
    def thinking(self) -> str:
        return "".join(b.thinking for b in self.content if isinstance(b, ThinkingContent))

    @property
    def tool_calls(self) -> tuple[ToolCallContent, ...]:
        return tuple(b for b in self.content if isinstance(b, ToolCallContent))

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role,
            "content": [b.to_dict() for b in self.content],
            "provider": self.provider,
            "model": self.model,
            "api": self.api,
            "usage": self.usage.to_dict(),
            "stop_reason": self.stop_reason,
            "timestamp": self.timestamp,
        }
        if self.error_message is not None:
            data["error_message"] = self.error_message
        return data


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: tuple[InputBlock, ...]
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: int = field(default_factory=now_ms)
    cache_breakpoint: CacheBreakpoint | None = None
    role: Literal["tool_result"] = "tool_result"

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "content": [b.to_dict() for b in self.content],
            "is_error": self.is_error,
            "details": self.details,
            "timestamp": self.timestamp,
        }


LLMMessage = UserMessage | AssistantMessage | ToolResultMessage


def image_blocks(message: UserMessage | ToolResultMessage) -> tuple[ImageContent, ...]:
    if isinstance(message.content, str):
        return ()
    return tuple(block for block in message.content if isinstance(block, ImageContent))


def input_blocks(message: UserMessage | ToolResultMessage, model: ModelSpec) -> tuple[InputBlock, ...]:
    if model.supports_images and not isinstance(message.content, str) and image_blocks(message):
        return message.content
    return (TextContent(message.text),)


def llm_message_from_dict(data: dict[str, Any]) -> LLMMessage:
    role = data.get("role")
    ts = int(data.get("timestamp", now_ms()))
    if role == "user":
        raw_content = data.get("content", "")
        if isinstance(raw_content, list):
            content: PromptContent = tuple(_input_block(item) for item in raw_content if isinstance(item, dict))
        else:
            content = str(raw_content)
        return UserMessage(content=content, timestamp=ts)
    if role == "assistant":
        raw_blocks = data.get("content", [])
        blocks = tuple(content_block_from_dict(b) for b in raw_blocks if isinstance(b, dict))
        raw_usage = data.get("usage")
        usage = Usage.from_dict(raw_usage) if isinstance(raw_usage, dict) else Usage()
        return AssistantMessage(
            content=blocks,
            provider=str(data.get("provider", "unknown")),
            model=str(data.get("model", "unknown")),
            api=data.get("api", "openai-completions"),
            usage=usage,
            stop_reason=data.get("stop_reason", "stop"),
            error_message=data.get("error_message"),
            timestamp=ts,
        )
    if role == "tool_result":
        raw_blocks = data.get("content", [])
        inputs = tuple(_input_block(block) for block in raw_blocks if isinstance(block, dict))
        details = data.get("details")
        return ToolResultMessage(
            tool_call_id=str(data["tool_call_id"]),
            tool_name=str(data["tool_name"]),
            content=inputs,
            is_error=bool(data.get("is_error", False)),
            details=details if isinstance(details, dict) else {},
            timestamp=ts,
        )
    raise ValueError(f"Unknown message role: {role!r}")


@dataclass(slots=True)
class LLMRequest:
    model: ModelSpec
    system_blocks: list[SystemBlock] = field(default_factory=list)
    messages: list[LLMMessage] = field(default_factory=list)
    tools: list[ToolSchema] = field(default_factory=list)
    cache_key: str | None = None
    cache_retention: CacheRetention = "short"
    thinking_level: ThinkingLevel = "off"
    max_output_tokens: int | None = None
    temperature: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


# --- Streaming events ---


@dataclass(frozen=True, slots=True)
class StreamStartEvent:
    type: Literal["start"] = "start"


@dataclass(frozen=True, slots=True)
class TextDeltaEvent:
    delta: str
    content_index: int = 0
    type: Literal["text_delta"] = "text_delta"


@dataclass(frozen=True, slots=True)
class ThinkingDeltaEvent:
    delta: str
    content_index: int = 0
    type: Literal["thinking_delta"] = "thinking_delta"


@dataclass(frozen=True, slots=True)
class ToolCallStartEvent:
    id: str
    name: str
    content_index: int = 0
    type: Literal["tool_call_start"] = "tool_call_start"


@dataclass(frozen=True, slots=True)
class ToolCallDeltaEvent:
    delta: str
    content_index: int = 0
    type: Literal["tool_call_delta"] = "tool_call_delta"


@dataclass(frozen=True, slots=True)
class ToolCallEndEvent:
    tool_call: ToolCallContent
    content_index: int = 0
    type: Literal["tool_call_end"] = "tool_call_end"


@dataclass(frozen=True, slots=True)
class DoneEvent:
    message: AssistantMessage
    type: Literal["done"] = "done"


@dataclass(frozen=True, slots=True)
class ErrorEvent:
    message: AssistantMessage
    type: Literal["error"] = "error"


AssistantStreamEvent = (
    StreamStartEvent
    | TextDeltaEvent
    | ThinkingDeltaEvent
    | ToolCallStartEvent
    | ToolCallDeltaEvent
    | ToolCallEndEvent
    | DoneEvent
    | ErrorEvent
)
