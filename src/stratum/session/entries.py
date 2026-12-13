"""Append-only tree session entry definitions (Message, Compaction, EpochCollapse, BranchSummary)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal

from stratum.ai.types import (
    LLMMessage,
    TextContent,
    ToolResultMessage,
    Usage,
    llm_message_from_dict,
)

SESSION_SCHEMA_VERSION = 1


def new_entry_id() -> str:
    return uuid.uuid4().hex[:12]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class SessionHeader:
    id: str
    cwd: str
    timestamp: str = field(default_factory=now_iso)
    version: int = SESSION_SCHEMA_VERSION
    type: Literal["session"] = "session"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "version": self.version,
            "id": self.id,
            "cwd": self.cwd,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionHeader:
        return cls(
            id=str(data["id"]),
            cwd=str(data.get("cwd", "")),
            timestamp=str(data.get("timestamp", now_iso())),
            version=int(data.get("version", SESSION_SCHEMA_VERSION)),
        )


@dataclass(frozen=True, slots=True)
class MessageEntry:
    id: str
    parent_id: str | None
    message: LLMMessage
    timestamp: str = field(default_factory=now_iso)
    type: Literal["message"] = "message"
    tool_preview: str | None = None

    @property
    def visible_message(self) -> LLMMessage:
        if self.tool_preview is not None and isinstance(self.message, ToolResultMessage):
            return replace(self.message, content=(TextContent(self.tool_preview),), details={**self.message.details, "truncated": True})
        return self.message

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "id": self.id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "message": self.message.to_dict(),
            **({"tool_preview": self.tool_preview} if self.tool_preview is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class CompactionEntry:
    id: str
    parent_id: str | None
    summary: str
    first_kept_entry_id: str
    tokens_before: int
    details: dict[str, Any] = field(default_factory=dict)
    usage: Usage | None = None
    timestamp: str = field(default_factory=now_iso)
    type: Literal["compaction"] = "compaction"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": self.type,
            "id": self.id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "summary": self.summary,
            "first_kept_entry_id": self.first_kept_entry_id,
            "tokens_before": self.tokens_before,
            "details": self.details,
        }
        if self.usage is not None:
            data["usage"] = self.usage.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class CollapsedRef:
    """Reference to an older tool result collapsed at an Epoch boundary."""

    entry_id: str
    tool_name: str
    reason: Literal["stale_read", "superseded_output", "verbose_log"]
    original_tokens: int
    stub_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "tool_name": self.tool_name,
            "reason": self.reason,
            "original_tokens": self.original_tokens,
            "stub_text": self.stub_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollapsedRef:
        return cls(
            entry_id=str(data["entry_id"]),
            tool_name=str(data["tool_name"]),
            reason=data["reason"],
            original_tokens=int(data.get("original_tokens", 0)),
            stub_text=str(data.get("stub_text", "")),
        )


@dataclass(frozen=True, slots=True)
class EpochCollapseEntry:
    id: str
    parent_id: str | None
    epoch_id: int
    boundary_entry_id: str
    collapsed: tuple[CollapsedRef, ...]
    tokens_saved: int
    timestamp: str = field(default_factory=now_iso)
    type: Literal["epoch_collapse"] = "epoch_collapse"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "id": self.id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "epoch_id": self.epoch_id,
            "boundary_entry_id": self.boundary_entry_id,
            "collapsed": [ref.to_dict() for ref in self.collapsed],
            "tokens_saved": self.tokens_saved,
        }


@dataclass(frozen=True, slots=True)
class BranchSummaryEntry:
    id: str
    parent_id: str | None
    from_id: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    usage: Usage | None = None
    timestamp: str = field(default_factory=now_iso)
    type: Literal["branch_summary"] = "branch_summary"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": self.type,
            "id": self.id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "from_id": self.from_id,
            "summary": self.summary,
            "details": self.details,
        }
        if self.usage is not None:
            data["usage"] = self.usage.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class ModelChangeEntry:
    id: str
    parent_id: str | None
    provider: str
    model_id: str
    timestamp: str = field(default_factory=now_iso)
    type: Literal["model_change"] = "model_change"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "id": self.id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model_id": self.model_id,
        }


@dataclass(frozen=True, slots=True)
class ExtensionEntry:
    """Branch-local plugin data excluded from model messages."""

    id: str
    parent_id: str | None
    namespace: str
    data: dict[str, Any]
    timestamp: str = field(default_factory=now_iso)
    type: Literal["extension"] = "extension"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type, "id": self.id, "parent_id": self.parent_id,
            "namespace": self.namespace, "data": self.data, "timestamp": self.timestamp,
        }


SessionEntry = (
    MessageEntry
    | CompactionEntry
    | EpochCollapseEntry
    | BranchSummaryEntry
    | ModelChangeEntry
    | ExtensionEntry
)


def entry_from_dict(data: dict[str, Any]) -> SessionEntry:
    entry_type = data.get("type")
    entry_id = str(data["id"])
    parent_id = data.get("parent_id")
    parent_str = str(parent_id) if parent_id is not None else None
    ts = str(data.get("timestamp", now_iso()))

    if entry_type == "extension":
        return ExtensionEntry(entry_id, parent_str, data["namespace"], data["data"], timestamp=ts)
    if entry_type == "message":
        return MessageEntry(
            id=entry_id,
            parent_id=parent_str,
            timestamp=ts,
            message=llm_message_from_dict(data["message"]),
            tool_preview=data.get("tool_preview"),
        )
    if entry_type == "compaction":
        raw_usage = data.get("usage")
        raw_details = data.get("details")
        return CompactionEntry(
            id=entry_id,
            parent_id=parent_str,
            timestamp=ts,
            summary=str(data.get("summary", "")),
            first_kept_entry_id=str(data.get("first_kept_entry_id", "")),
            tokens_before=int(data.get("tokens_before", 0)),
            details=raw_details if isinstance(raw_details, dict) else {},
            usage=Usage.from_dict(raw_usage) if isinstance(raw_usage, dict) else None,
        )
    if entry_type == "epoch_collapse":
        raw_collapsed = data.get("collapsed") or []
        return EpochCollapseEntry(
            id=entry_id,
            parent_id=parent_str,
            timestamp=ts,
            epoch_id=int(data.get("epoch_id", 0)),
            boundary_entry_id=str(data.get("boundary_entry_id", "")),
            collapsed=tuple(CollapsedRef.from_dict(item) for item in raw_collapsed if isinstance(item, dict)),
            tokens_saved=int(data.get("tokens_saved", 0)),
        )
    if entry_type == "branch_summary":
        raw_usage = data.get("usage")
        raw_details = data.get("details")
        return BranchSummaryEntry(
            id=entry_id,
            parent_id=parent_str,
            timestamp=ts,
            from_id=str(data.get("from_id", "")),
            summary=str(data.get("summary", "")),
            details=raw_details if isinstance(raw_details, dict) else {},
            usage=Usage.from_dict(raw_usage) if isinstance(raw_usage, dict) else None,
        )
    if entry_type == "model_change":
        return ModelChangeEntry(
            id=entry_id,
            parent_id=parent_str,
            timestamp=ts,
            provider=str(data.get("provider", "")),
            model_id=str(data.get("model_id", "")),
        )
    raise ValueError(f"Unknown session entry type: {entry_type!r}")
