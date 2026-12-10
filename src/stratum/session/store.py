"""Append-only tree-structured JSONL session store with branch navigation and view reconstruction."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stratum.ai.types import LLMMessage, TextContent, ToolResultMessage, Usage, UserMessage

from .entries import (
    BranchSummaryEntry,
    CollapsedRef,
    CompactionEntry,
    EpochCollapseEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionEntry,
    SessionHeader,
    entry_from_dict,
    new_entry_id,
)


@dataclass(slots=True)
class SessionTreeNode:
    entry: SessionEntry
    children: list[SessionTreeNode] = field(default_factory=list)


class SessionManager:
    """Manages an append-only tree of session entries with optional JSONL persistence."""

    def __init__(
        self,
        header: SessionHeader,
        *,
        path: Path | None = None,
        entries: list[SessionEntry] | None = None,
    ) -> None:
        self.header = header
        self.path = path
        self._entries: list[SessionEntry] = []
        self._by_id: dict[str, SessionEntry] = {}
        self._leaf_id: str | None = None

        if entries:
            for entry in entries:
                self._entries.append(entry)
                self._by_id[entry.id] = entry
                self._leaf_id = entry.id

    @classmethod
    def in_memory(cls, cwd: str = ".") -> SessionManager:
        header = SessionHeader(id=uuid.uuid4().hex, cwd=str(Path(cwd).resolve()))
        return cls(header=header, path=None)

    @classmethod
    def create(cls, cwd: str, path: Path) -> SessionManager:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = SessionHeader(id=uuid.uuid4().hex, cwd=str(Path(cwd).resolve()))
        with path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(header.to_dict(), ensure_ascii=False) + "\n")
        return cls(header=header, path=path)

    @classmethod
    def open(cls, path: Path) -> SessionManager:
        header: SessionHeader | None = None
        entries: list[SessionEntry] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if data.get("type") == "session" and header is None:
                    header = SessionHeader.from_dict(data)
                else:
                    try:
                        entries.append(entry_from_dict(data))
                    except Exception as exc:
                        raise ValueError(f"Failed to parse session entry at {path}:{line_no}: {exc}") from exc

        if header is None:
            header = SessionHeader(id=uuid.uuid4().hex, cwd=str(path.parent.resolve()))
        return cls(header=header, path=path, entries=entries)

    @property
    def leaf_id(self) -> str | None:
        return self._leaf_id

    @property
    def entries(self) -> list[SessionEntry]:
        return list(self._entries)

    def get_entry(self, entry_id: str) -> SessionEntry | None:
        return self._by_id.get(entry_id)

    def navigate(self, target_id: str | None) -> None:
        """Move the active branch head to an existing entry (or root if None)."""
        if target_id is not None and target_id not in self._by_id:
            raise KeyError(f"Session entry not found: {target_id!r}")
        self._leaf_id = target_id

    def _append(self, entry: SessionEntry) -> SessionEntry:
        self._entries.append(entry)
        self._by_id[entry.id] = entry
        self._leaf_id = entry.id
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return entry

    def append_message(self, message: LLMMessage) -> MessageEntry:
        entry = MessageEntry(id=new_entry_id(), parent_id=self._leaf_id, message=message)
        self._append(entry)
        return entry

    def append_compaction(
        self,
        *,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
        details: dict[str, Any] | None = None,
        usage: Usage | None = None,
    ) -> CompactionEntry:
        entry = CompactionEntry(
            id=new_entry_id(),
            parent_id=self._leaf_id,
            summary=summary,
            first_kept_entry_id=first_kept_entry_id,
            tokens_before=tokens_before,
            details=details or {},
            usage=usage,
        )
        self._append(entry)
        return entry

    def append_epoch_collapse(
        self,
        *,
        epoch_id: int,
        boundary_entry_id: str,
        collapsed: list[CollapsedRef] | tuple[CollapsedRef, ...],
        tokens_saved: int,
    ) -> EpochCollapseEntry:
        entry = EpochCollapseEntry(
            id=new_entry_id(),
            parent_id=self._leaf_id,
            epoch_id=epoch_id,
            boundary_entry_id=boundary_entry_id,
            collapsed=tuple(collapsed),
            tokens_saved=tokens_saved,
        )
        self._append(entry)
        return entry

    def append_branch_summary(
        self,
        *,
        from_id: str,
        summary: str,
        details: dict[str, Any] | None = None,
        usage: Usage | None = None,
    ) -> BranchSummaryEntry:
        entry = BranchSummaryEntry(
            id=new_entry_id(),
            parent_id=self._leaf_id,
            from_id=from_id,
            summary=summary,
            details=details or {},
            usage=usage,
        )
        self._append(entry)
        return entry

    def append_model_change(self, *, provider: str, model_id: str) -> ModelChangeEntry:
        entry = ModelChangeEntry(
            id=new_entry_id(),
            parent_id=self._leaf_id,
            provider=provider,
            model_id=model_id,
        )
        self._append(entry)
        return entry

    def get_branch(self, leaf_id: str | None = None) -> list[SessionEntry]:
        """Return entries from root to `leaf_id` (defaulting to current active leaf) in chronological order."""
        cursor = self._leaf_id if leaf_id is None else leaf_id
        path: list[SessionEntry] = []
        visited: set[str] = set()
        while cursor is not None:
            if cursor in visited:
                break
            visited.add(cursor)
            entry = self._by_id.get(cursor)
            if entry is None:
                break
            path.append(entry)
            cursor = entry.parent_id
        path.reverse()
        return path

    def find_common_ancestor(self, id_a: str, id_b: str) -> str | None:
        """Find the deepest shared ancestor between two entry IDs."""
        ancestors_a = {e.id for e in self.get_branch(id_a)}
        cursor: str | None = id_b
        visited: set[str] = set()
        while cursor is not None and cursor not in visited:
            if cursor in ancestors_a:
                return cursor
            visited.add(cursor)
            entry = self._by_id.get(cursor)
            cursor = entry.parent_id if entry is not None else None
        return None

    def get_tree(self) -> list[SessionTreeNode]:
        """Construct the full session entry tree for visualization or `/tree` navigation."""
        nodes: dict[str, SessionTreeNode] = {e.id: SessionTreeNode(entry=e) for e in self._entries}
        roots: list[SessionTreeNode] = []
        for entry in self._entries:
            node = nodes[entry.id]
            if entry.parent_id is not None and entry.parent_id in nodes:
                nodes[entry.parent_id].children.append(node)
            else:
                roots.append(node)
        return roots

    def build_active_messages(self, leaf_id: str | None = None) -> list[LLMMessage]:
        """
        Rebuild active LLM messages for a branch:
        - Starts from latest CompactionEntry (injecting its summary, then entries from first_kept_entry_id onwards).
        - Applies EpochCollapseEntry stubs cumulatively to collapsed tool result entries.
        - Converts BranchSummaryEntry into a structured user context message.
        """
        branch = self.get_branch(leaf_id)
        if not branch:
            return []

        latest_compaction_idx = -1
        for idx, entry in enumerate(branch):
            if isinstance(entry, CompactionEntry):
                latest_compaction_idx = idx

        # Collect active collapse stubs after latest compaction
        collapsed_map: dict[str, CollapsedRef] = {}
        start_scan_for_collapses = max(0, latest_compaction_idx + 1)
        for entry in branch[start_scan_for_collapses:]:
            if isinstance(entry, EpochCollapseEntry):
                for ref in entry.collapsed:
                    collapsed_map[ref.entry_id] = ref

        messages: list[LLMMessage] = []
        if latest_compaction_idx >= 0:
            comp = branch[latest_compaction_idx]
            assert isinstance(comp, CompactionEntry)
            comp_parts = [
                "The conversation history before this point was compacted into the following summary "
                "(use session_recall(query=...) or session_recall(entry_id=...) if you need verbatim details "
                "from earlier turns):\n\n"
                f"<compaction_summary>\n{comp.summary}\n</compaction_summary>"
            ]
            refreshed_map = comp.details.get("repo_map")
            if isinstance(refreshed_map, str) and refreshed_map.strip():
                comp_parts.append(
                    "Updated repository map (refreshed programmatically at compaction and focused on active files):\n\n"
                    f"<repository_map>\n{refreshed_map.strip()}\n</repository_map>"
                )
            messages.append(UserMessage(content="\n\n".join(comp_parts)))
            # Include kept entries from first_kept_entry_id up to compaction, then everything after compaction
            first_kept_idx = next(
                (i for i, e in enumerate(branch[:latest_compaction_idx]) if e.id == comp.first_kept_entry_id),
                None,
            )
            active_entries: list[SessionEntry] = []
            if first_kept_idx is not None:
                active_entries.extend(branch[first_kept_idx:latest_compaction_idx])
            active_entries.extend(branch[latest_compaction_idx + 1 :])
        else:
            active_entries = branch

        for entry in active_entries:
            if isinstance(entry, MessageEntry):
                msg = entry.message
                if isinstance(msg, ToolResultMessage) and entry.id in collapsed_map:
                    ref = collapsed_map[entry.id]
                    msg = ToolResultMessage(
                        tool_call_id=msg.tool_call_id,
                        tool_name=msg.tool_name,
                        content=(TextContent(text=ref.stub_text),),
                        is_error=msg.is_error,
                        details={**msg.details, "collapsed_reason": ref.reason},
                        timestamp=msg.timestamp,
                    )
                messages.append(msg)
            elif isinstance(entry, BranchSummaryEntry):
                messages.append(
                    UserMessage(
                        content=(
                            "Context summary from an alternate session branch:\n\n"
                            f"<branch_summary from={entry.from_id!r}>\n{entry.summary}\n</branch_summary>"
                        )
                    )
                )
        return messages
