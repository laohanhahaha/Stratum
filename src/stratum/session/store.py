"""Append-only tree-structured JSONL session store with branch navigation and view reconstruction."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)

from .entries import (
    BranchSummaryEntry,
    CollapsedRef,
    CompactionEntry,
    EpochCollapseEntry,
    ExtensionEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionEntry,
    SessionHeader,
    entry_from_dict,
    new_entry_id,
)
from .run import RunState


@dataclass(slots=True)
class SessionTreeNode:
    entry: SessionEntry
    children: list[SessionTreeNode] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ActiveBranchView:
    """Domain-agnostic slice of effective entries on a branch for downstream context rendering."""

    compaction: CompactionEntry | None
    entries: tuple[SessionEntry, ...]
    collapsed_refs: dict[str, CollapsedRef]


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
        self._detached_usage: list[Usage] = []
        self._by_id: dict[str, SessionEntry] = {}
        self._leaf_id: str | None = None
        self._pending_start: int | None = None
        self.navigation_version = 0
        self.run: RunState | None = None
        self._paused_heads: dict[str, RunState] = {}
        self._recovered_prompt: dict[str, Any] | None = None
        self.settings: dict[str, Any] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.children: dict[str, dict[str, Any]] = {}
        self._batch_results: dict[str, ToolResultMessage] = {}
        self._pending_run: RunState | None = None
        self._intent_path: Path | None = None
        self._partial_tail: bytes = b""
        self._needs_newline = False
        self._size = path.stat().st_size if path else 0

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
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(header.to_dict(), ensure_ascii=False) + "\n")
        return cls(header=header, path=path)

    @classmethod
    def open(cls, path: Path) -> SessionManager:
        header: SessionHeader | None = None
        entries: list[SessionEntry] = []
        detached_usage: list[Usage] = []
        leaf: str | None = None
        run: RunState | None = None
        settings: dict[str, Any] = {}
        snapshots: dict[str, dict[str, Any]] = {}
        children: dict[str, dict[str, Any]] = {}
        batch: dict[str, ToolResultMessage] = {}
        paused_heads: dict[str, RunState] = {}
        partial = b""
        with path.open("rb") as fh:
            raw_line = b""
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if header is None or raw_line.endswith(b"\n"):
                        raise ValueError(f"Corrupt session record at {path}:{line_no}") from exc
                    partial = raw_line
                    break
                try:
                    kind = data["type"]
                    if header is None and kind != "session":
                        raise ValueError("Session header must be the first record")
                    if kind == "session" and header is None:
                        header = SessionHeader.from_dict(data)
                    elif kind == "detached_usage":
                        detached_usage.extend(Usage.from_dict(call) for call in data["calls"])
                    elif kind == "settings":
                        settings.update(data["values"])
                    elif kind == "subtask":
                        children[data["run_id"]] = data["values"]
                    elif kind == "batch_result":
                        result = entry_from_dict(data["entry"])
                        if not isinstance(result, MessageEntry) or not isinstance(result.message, ToolResultMessage):
                            raise ValueError("Invalid result in pending tool batch")
                        if result.parent_id != leaf:
                            raise ValueError("Pending tool result does not match the active batch")
                        batch[result.message.tool_call_id] = result.message
                    elif kind == "checkpoint":
                        snapshots.setdefault(data["key"], {}).update(data["values"])
                    elif kind == "discard_checkpoints":
                        for key in data["keys"]:
                            snapshots.pop(key, None)
                    elif kind == "navigation":
                        if leaf and run and (run.resumable or run.status == "running"):
                            paused_heads[leaf] = run.interrupt_if_running()
                        leaf = data["leaf_id"]
                        run = paused_heads.pop(leaf, None) if leaf else None
                        batch.clear()
                    elif kind == "run":
                        run = RunState(**data["state"])
                    else:
                        entry = entry_from_dict(data)
                        entries.append(entry)
                        leaf = entry.id
                        if "run" in data:
                            run = RunState(**data["run"])
                            paused_heads = {key: value for key, value in paused_heads.items() if value.run_id != run.run_id}
                        if isinstance(entry, MessageEntry):
                            if isinstance(entry.message, ToolResultMessage):
                                batch.pop(entry.message.tool_call_id, None)
                            else:
                                batch.clear()
                        if (run and isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage)
                                and entry.message.stop_reason == "stop" and not entry.message.tool_calls):
                            run = replace(run, status="completed")
                except Exception as exc:
                    raise ValueError(f"Failed to parse session entry at {path}:{line_no}: {exc}") from exc
            size = fh.tell()

        if header is None:
            raise ValueError(f"Missing session header in {path}")
        session = cls(header=header, path=path, entries=entries)
        if leaf is not None and leaf not in session._by_id:
            raise ValueError(f"Invalid branch head in {path}")
        session._leaf_id = leaf
        session._size = size
        session._partial_tail = partial
        session._needs_newline = bool(raw_line and not partial and not raw_line.endswith(b"\n"))
        session.settings = settings
        session.snapshots = snapshots
        session.children = children
        session._paused_heads = paused_heads
        session._batch_results = batch
        pending = path.with_suffix(path.suffix + ".pending")
        if pending.is_file() and not pending.is_symlink():
            intent = json.loads(pending.read_bytes())
            if intent["session_id"] == header.id and intent["size"] <= size - len(partial):
                prompt = entry_from_dict(intent["entry"])
                if (isinstance(prompt, MessageEntry) and isinstance(prompt.message, UserMessage)
                        and prompt.parent_id == leaf and prompt.id not in session._by_id):
                    session._entries.append(prompt)
                    session._by_id[prompt.id] = prompt
                    session._leaf_id = prompt.id
                    session._recovered_prompt = intent["entry"]
                    run = RunState(**intent["entry"]["run"])
        session.run = run.interrupt_if_running() if run else None
        session._detached_usage = detached_usage
        if run is None and (session.unresolved_tools() or session._batch_results):
            for entry in reversed(session.get_branch()):
                if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage):
                    session.run = RunState(entry.id, "interrupted", {}, len(detached_usage), reason="incomplete_batch")
                    break
        return session

    def save_settings(self, **values: Any) -> None:
        if any(self.settings.get(key) != value for key, value in values.items()):
            self._write_record({"type": "settings", "values": values})
            self.settings.update(values)

    def save_run(self, state: RunState) -> None:
        self._write_record({"type": "run", "state": asdict(state)})
        self.run = state

    def save_checkpoint(self, key: str, **values: Any) -> None:
        self._write_record({"type": "checkpoint", "key": key, "values": values})
        self.snapshots.setdefault(key, {}).update(values)

    def save_child(self, run_id: str, **values: Any) -> None:
        self._write_record({"type": "subtask", "run_id": run_id, "values": values})
        self.children[run_id] = values

    def discard_checkpoints(self, keys: list[str]) -> None:
        if keys:
            self._write_record({"type": "discard_checkpoints", "keys": keys})
            for key in keys:
                self.snapshots.pop(key, None)

    def stage_tool_result(self, result: ToolResultMessage) -> None:
        if self.path is not None:
            entry = MessageEntry(id=new_entry_id(), parent_id=self.leaf_id, message=result)
            self._write_record({"type": "batch_result", "entry": entry.to_dict()})
            self._batch_results[result.tool_call_id] = result

    def _last_batch(self) -> tuple[list[ToolCallContent], dict[str, ToolResultMessage]]:
        results: dict[str, ToolResultMessage] = {}
        for entry in reversed(self.get_branch()):
            if not isinstance(entry, MessageEntry):
                continue
            message = entry.message
            if isinstance(message, ToolResultMessage):
                results[message.tool_call_id] = message
            elif isinstance(message, AssistantMessage):
                return list(message.tool_calls), results
            else:
                break
        return [], results

    def unresolved_tools(self) -> list[ToolCallContent]:
        calls, results = self._last_batch()
        return [replace(call, name=call.resolved_name) if call.resolved_name else call
                for call in calls if (call.id not in results and call.id not in self._batch_results)
                or (call.id in results and results[call.id].details.get("cancelled"))]

    def repair_tool_pairs(self) -> None:
        """Close an incomplete batch without replaying any calls or fabricating success."""
        calls, returned = self._last_batch()
        for call in calls:
            if call.id in returned:
                continue
            if call.id in self._batch_results:
                self.append_message(self._batch_results[call.id])
            else:
                self.append_message(ToolResultMessage(
                    call.id, call.name, (TextContent("Interrupted. Outcome unknown. Inspect current state before retrying."),),
                    is_error=True, details={"cancelled": True, "outcome_unknown": True},
                ))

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
        if self._leaf_id != target_id:
            self.finish_pending_prompt()
            if self._batch_results:
                self.repair_tool_pairs()
            if self._leaf_id and self.run and self.run.resumable:
                self._paused_heads[self._leaf_id] = self.run
            self._write_record({"type": "navigation", "leaf_id": target_id})
            self._batch_results.clear()
            self.run = self._paused_heads.pop(target_id, None) if target_id else None
            self.navigation_version += 1
            self._leaf_id = target_id

    def _append(self, entry: SessionEntry) -> SessionEntry:
        if self._pending_start is not None and len(self._entries) > self._pending_start and not isinstance(entry, CompactionEntry):
            self.finish_pending_prompt()
        if self.path is not None and self._pending_start is None:
            self._write_record(entry.to_dict())
        self._entries.append(entry)
        self._by_id[entry.id] = entry
        self._leaf_id = entry.id
        return entry

    def stage_prompt(self, message: UserMessage, *, run: RunState | None = None, protect: bool = False) -> MessageEntry:
        """Make a prompt visible to context policies until the first request passes its window check."""
        if self._pending_start is not None:
            raise RuntimeError("Another prompt is awaiting validation")
        self._commit_recovered_prompt()
        self._pending_start = len(self._entries)
        entry = self.append_message(message)
        self._pending_run = replace(run, run_id=run.run_id or entry.id) if run else None
        if protect and self.path and self._pending_run:
            pending = self.path.with_suffix(self.path.suffix + ".pending")
            temporary = pending.with_name(f"{pending.name}.{uuid.uuid4().hex}.tmp")
            try:
                if self.path.stat().st_size != self._size:
                    raise ValueError("Session changed on disk. Reopen it before continuing.")
                intent = {"session_id": self.header.id, "size": self._size - len(self._partial_tail),
                          "entry": {**entry.to_dict(), "run": asdict(self._pending_run)}}
                with temporary.open("x", encoding="utf-8") as stream:
                    json.dump(intent, stream, ensure_ascii=False)
                temporary.replace(pending)
            except Exception:
                self.finish_pending_prompt(rejected=True)
                raise
            finally:
                temporary.unlink(missing_ok=True)
            self._intent_path = pending
        return entry

    def finish_pending_prompt(self, *, rejected: bool = False) -> None:
        """Finalize only the staged prompt and any summaries appended while preparing it."""
        start = self._pending_start
        if start is None:
            return
        pending = self._entries[start:]
        self._pending_start = None
        run, self._pending_run = self._pending_run, None
        intent, self._intent_path = self._intent_path, None
        if not rejected:
            for entry in pending:
                data = entry.to_dict()
                if run and entry is pending[0]:
                    data["run"] = asdict(run)
                self._write_record(data)
                if run and entry is pending[0]:
                    self.run = run
                    self._paused_heads = {key: value for key, value in self._paused_heads.items() if value.run_id != run.run_id}
            if intent:
                intent.unlink(missing_ok=True)
            return
        if intent:
            intent.unlink(missing_ok=True)
        self._leaf_id = pending[0].parent_id
        self.navigation_version += 1
        del self._entries[start:]
        for entry in pending:
            del self._by_id[entry.id]
        self.record_detached_usage([
            entry.usage for entry in pending if isinstance(entry, CompactionEntry) and entry.usage is not None
        ])

    def _commit_recovered_prompt(self) -> None:
        if self.path and self._recovered_prompt:
            self._append_record(self.path, self._recovered_prompt)
            self._recovered_prompt = None
            self.path.with_suffix(self.path.suffix + ".pending").unlink(missing_ok=True)

    def _write_record(self, data: dict[str, Any]) -> None:
        if self.path is not None:
            self._commit_recovered_prompt()
            self._append_record(self.path, data)

    def _append_record(self, path: Path, data: dict[str, Any]) -> None:
        payload = (json.dumps(data, ensure_ascii=False) + "\n").encode()
        with path.open("r+b") as fh:
            if fh.seek(0, 2) != self._size:
                raise ValueError("Session changed on disk. Reopen it before continuing.")
            if self._partial_tail:
                fh.seek(-len(self._partial_tail), 2)
                if fh.read() != self._partial_tail:
                    raise ValueError("Session tail changed. Reopen it before continuing.")
                fh.seek(-len(self._partial_tail), 2)
                fh.truncate()
            fh.write((b"\n" if self._needs_newline else b"") + payload)
            self._size = fh.tell()
            self._partial_tail = b""
            self._needs_newline = False

    @property
    def detached_usage(self) -> list[Usage]:
        return list(self._detached_usage)

    def record_detached_usage(self, calls: list[Usage]) -> None:
        """Keep spend from unused work across restarts without moving the conversation leaf."""
        if calls:
            self._write_record({"type": "detached_usage", "calls": [call.to_dict() for call in calls]})
            self._detached_usage.extend(calls)

    def append_extension(self, namespace: str, data: dict[str, Any]) -> ExtensionEntry:
        entry = ExtensionEntry(new_entry_id(), self._leaf_id, namespace, data)
        self._append(entry)
        return entry

    def append_message(self, message: LLMMessage, *, tool_preview: str | None = None) -> MessageEntry:
        entry = MessageEntry(id=new_entry_id(), parent_id=self._leaf_id, message=message, tool_preview=tool_preview)
        self._append(entry)
        if isinstance(message, ToolResultMessage):
            self._batch_results.pop(message.tool_call_id, None)
        else:
            self._batch_results.clear()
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

    def active_view(self, leaf_id: str | None = None) -> ActiveBranchView:
        """
        Resolve the domain-agnostic active history slice for a branch:
        - Finds the latest CompactionEntry (if any) and entries kept from `first_kept_entry_id` onwards.
        - Collects cumulative EpochCollapseEntry references after the latest compaction.
        """
        branch = self.get_branch(leaf_id)
        if not branch:
            return ActiveBranchView(compaction=None, entries=(), collapsed_refs={})

        latest_compaction_idx = -1
        for idx, entry in enumerate(branch):
            if isinstance(entry, CompactionEntry):
                latest_compaction_idx = idx

        collapsed_map: dict[str, CollapsedRef] = {}
        start_scan_for_collapses = max(0, latest_compaction_idx + 1)
        for entry in branch[start_scan_for_collapses:]:
            if isinstance(entry, EpochCollapseEntry):
                for ref in entry.collapsed:
                    collapsed_map[ref.entry_id] = ref

        if latest_compaction_idx >= 0:
            comp = branch[latest_compaction_idx]
            assert isinstance(comp, CompactionEntry)
            first_kept_idx = next(
                (i for i, e in enumerate(branch[:latest_compaction_idx]) if e.id == comp.first_kept_entry_id),
                None,
            )
            active_entries: list[SessionEntry] = []
            if first_kept_idx is not None:
                active_entries.extend(branch[first_kept_idx:latest_compaction_idx])
            active_entries.extend(branch[latest_compaction_idx + 1 :])
            return ActiveBranchView(
                compaction=comp,
                entries=tuple(active_entries),
                collapsed_refs=collapsed_map,
            )

        return ActiveBranchView(
            compaction=None,
            entries=tuple(branch),
            collapsed_refs=collapsed_map,
        )

    def build_active_messages(
        self,
        leaf_id: str | None = None,
        *,
        include_recall_hint: bool = False,
        compaction_addenda: Sequence[str] = (),
    ) -> list[LLMMessage]:
        """
        Rebuild active LLM messages for a branch from stored session facts.

        Domain-specific tool hints (such as `session_recall`) and post-compaction context addenda
        are excluded by default so raw history replay stays decoupled from installed plugins;
        `ContextEngine` opts in based on registered tools and `ContextContributor`s.
        """
        view = self.active_view(leaf_id)
        messages: list[LLMMessage] = []
        if view.compaction is not None:
            comp = view.compaction
            if include_recall_hint:
                header = (
                    "The conversation history before this point was compacted into the following summary "
                    "(use session_recall(query=...) or session_recall(entry_id=...) if you need verbatim details "
                    "from earlier turns):"
                )
            else:
                header = "The conversation history before this point was compacted into the following summary:"
            comp_parts = [f"{header}\n\n<compaction_summary>\n{comp.summary}\n</compaction_summary>"]
            for addendum in compaction_addenda:
                if addendum.strip():
                    comp_parts.append(addendum.strip())
            messages.append(UserMessage(content="\n\n".join(comp_parts)))

        for entry in view.entries:
            if isinstance(entry, MessageEntry):
                msg = entry.visible_message
                if isinstance(msg, ToolResultMessage) and entry.id in view.collapsed_refs:
                    ref = view.collapsed_refs[entry.id]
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
