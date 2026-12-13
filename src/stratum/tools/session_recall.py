"""Read-only retrieval tool for recalling collapsed tool outputs and compacted session history."""

from __future__ import annotations

import asyncio
import json
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.ai.types import AssistantMessage, ToolResultMessage, UserMessage
from stratum.session.entries import (
    BranchSummaryEntry,
    CompactionEntry,
    MessageEntry,
    SessionEntry,
)
from stratum.session.store import SessionManager

from .base import truncate_output


def _extract_entry_label_and_text(entry: SessionEntry) -> tuple[str, str] | None:
    """Return `(label, raw_text)` for searchable/recallable session entries."""
    if isinstance(entry, MessageEntry):
        msg = entry.message
        if isinstance(msg, ToolResultMessage):
            status = "error" if msg.is_error else "ok"
            label = f"tool_result:{msg.tool_name} ({status})"
            return label, msg.text
        if isinstance(msg, UserMessage):
            return "user", msg.text
        if isinstance(msg, AssistantMessage):
            parts: list[str] = []
            if msg.text.strip():
                parts.append(msg.text.strip())
            for tc in msg.tool_calls:
                args_str = json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True)
                parts.append(f"[tool_call {tc.name}({args_str})]")
            return "assistant", "\n".join(parts)
    if isinstance(entry, CompactionEntry):
        return f"compaction (tokens_before={entry.tokens_before})", entry.summary
    if isinstance(entry, BranchSummaryEntry):
        return f"branch_summary (from={entry.from_id})", entry.summary
    return None


class SessionRecallTool:
    name = "session_recall"
    side_effect = "read_only"
    description = (
        "Retrieve verbatim content from a prior session entry by `entry_id` "
        "(including truncated tool results) or search earlier/compacted session history by keyword `query`."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "entry_id": {
                "type": "string",
                "description": "Exact session entry ID to inspect verbatim (with line numbers).",
            },
            "query": {
                "type": "string",
                "description": "Case-insensitive keyword to search across prior entries on the active session branch.",
            },
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": "1-indexed start line when reading an entry by `entry_id` (default 1).",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 400,
                "description": "Maximum lines to return when reading by `entry_id` (default 150).",
            },
            "max_matches": {
                "type": "integer",
                "minimum": 1,
                "maximum": 30,
                "description": "Maximum matching entries to return for `query` (default 10).",
            },
        },
    }

    def __init__(self, session: SessionManager) -> None:
        self.session = session

    def bind_child_session(self, session: SessionManager) -> SessionRecallTool:
        return SessionRecallTool(session)

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        entry_id = str(args.get("entry_id") or "").strip()
        query = str(args.get("query") or "").strip()

        if not entry_id and not query:
            return AgentToolResult.text(
                "Provide either `entry_id` (to read a specific entry verbatim) or `query` (to search history).",
                is_error=True,
            )

        branch = self.session.get_branch()
        if entry_id:
            return self._recall_by_id(branch, entry_id, args)
        return self._search_history(branch, query, args)

    def _recall_by_id(
        self,
        branch: list[SessionEntry],
        entry_id: str,
        args: dict[str, Any],
    ) -> AgentToolResult:
        target = next((e for e in branch if e.id == entry_id), None)
        if target is None:
            return AgentToolResult.text(
                f"Session entry '{entry_id}' was not found on the current branch.",
                is_error=True,
            )

        extracted = _extract_entry_label_and_text(target)
        if extracted is None:
            return AgentToolResult.text(
                f"Session entry '{entry_id}' (type={target.type}) has no readable text content.",
                is_error=True,
            )

        label, raw_text = extracted
        lines = raw_text.splitlines()
        total_lines = len(lines)
        offset = max(1, int(args.get("offset") or 1))
        limit = max(1, min(400, int(args.get("limit") or 150)))

        start_idx = offset - 1
        if total_lines == 0:
            body = "(empty)"
            end_line = 0
        elif start_idx >= total_lines:
            return AgentToolResult.text(
                f"Offset {offset} exceeds entry '{entry_id}' line count ({total_lines} lines).",
                is_error=True,
            )
        else:
            sliced = lines[start_idx : start_idx + limit]
            end_line = start_idx + len(sliced)
            body = "\n".join(f"L{ln}: {line}" for ln, line in enumerate(sliced, start=offset))

        header = f"[session_recall entry={entry_id} {label} lines={offset}-{end_line}/{total_lines}]"
        rendered, truncated = truncate_output(f"{header}\n{body}")
        if end_line < total_lines:
            rendered += f"\n... ({total_lines - end_line} more lines; pass offset={end_line + 1} to continue)"

        return AgentToolResult.text(
            rendered,
            details={
                "op": "session_recall",
                "mode": "entry",
                "entry_id": entry_id,
                "label": label,
                "offset": offset,
                "end_line": end_line,
                "total_lines": total_lines,
                "truncated": truncated,
            },
        )

    def _search_history(
        self,
        branch: list[SessionEntry],
        query: str,
        args: dict[str, Any],
    ) -> AgentToolResult:
        needle = query.lower()
        max_matches = max(1, min(30, int(args.get("max_matches") or 10)))
        hits: list[str] = []

        # Search newest-to-oldest so the freshest relevant prior findings appear first
        for entry in reversed(branch):
            if (
                isinstance(entry, MessageEntry)
                and isinstance(entry.message, ToolResultMessage)
                and entry.message.tool_name == self.name
            ):
                continue
            extracted = _extract_entry_label_and_text(entry)
            if extracted is None:
                continue
            label, raw_text = extracted
            if needle not in raw_text.lower():
                continue

            matching_lines: list[str] = []
            for ln, line in enumerate(raw_text.splitlines(), start=1):
                if needle in line.lower():
                    clipped = line if len(line) <= 200 else f"{line[:197]}..."
                    matching_lines.append(f"  L{ln}: {clipped}")
                    if len(matching_lines) >= 3:
                        break
            snippet = "\n".join(matching_lines) if matching_lines else "  (matched)"
            hits.append(f"- entry_id={entry.id} [{label}]\n{snippet}")
            if len(hits) >= max_matches:
                break

        if not hits:
            return AgentToolResult.text(
                f"No session entries on the current branch matched {query!r}.",
                details={"op": "session_recall", "mode": "search", "query": query, "matches": 0},
            )

        out = (
            f"Found {len(hits)} matching session entries for {query!r} "
            "(use session_recall(entry_id=...) for full lines):\n"
            + "\n".join(hits)
        )
        rendered, truncated = truncate_output(out)
        return AgentToolResult.text(
            rendered,
            details={
                "op": "session_recall",
                "mode": "search",
                "query": query,
                "matches": len(hits),
                "truncated": truncated,
            },
        )
