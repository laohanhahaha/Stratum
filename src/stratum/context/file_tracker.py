"""Tracks file read/write/edit versions across a session branch to identify stale reads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from stratum.ai.types import ToolResultMessage
from stratum.session.entries import CompactionEntry, MessageEntry, SessionEntry

from .token_counter import estimate_message_tokens

FileOpKind = Literal["read", "write", "edit"]


@dataclass(frozen=True, slots=True)
class FileEvent:
    entry_id: str
    path: str
    op: FileOpKind
    version: int
    sha256: str | None
    offset: int
    end_line: int
    total_lines: int
    token_count: int
    order_index: int


@dataclass(slots=True)
class FileState:
    path: str
    current_version: int = 0
    latest_sha256: str | None = None
    modified: bool = False
    events: list[FileEvent] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class StaleReadCandidate:
    entry_id: str
    path: str
    superseded_by_entry_id: str
    superseded_by_op: FileOpKind
    read_version: int
    current_version: int
    offset: int
    end_line: int
    total_lines: int
    original_tokens: int


class FileVersionTracker:
    """
    Reconstructs per-file version history for the active branch (since last compaction)
    and identifies stale/superseded read tool results without dropping disjoint slices.
    """

    def __init__(self) -> None:
        self._files: dict[str, FileState] = {}

    @property
    def files(self) -> dict[str, FileState]:
        return self._files

    @classmethod
    def from_branch(cls, branch: Sequence[SessionEntry]) -> FileVersionTracker:
        tracker = cls()
        start_idx = 0
        for idx, entry in enumerate(branch):
            if isinstance(entry, CompactionEntry):
                start_idx = idx + 1

        # Also include kept entries before the latest compaction if present
        if start_idx > 0:
            comp = branch[start_idx - 1]
            assert isinstance(comp, CompactionEntry)
            kept_idx = next(
                (i for i, e in enumerate(branch[: start_idx - 1]) if e.id == comp.first_kept_entry_id),
                None,
            )
            active = (
                [*branch[kept_idx : start_idx - 1], *branch[start_idx:]]
                if kept_idx is not None
                else list(branch[start_idx:])
            )
        else:
            active = list(branch)

        for order_idx, entry in enumerate(active):
            if not isinstance(entry, MessageEntry):
                continue
            msg = entry.message
            if not isinstance(msg, ToolResultMessage) or msg.is_error:
                continue
            op = msg.details.get("op")
            raw_path = msg.details.get("path")
            if op not in ("read", "write", "edit") or not isinstance(raw_path, str) or not raw_path.strip():
                continue

            path = raw_path.strip()
            state = tracker._files.setdefault(path, FileState(path=path))
            sha = msg.details.get("sha256")
            sha_str = str(sha) if isinstance(sha, str) and sha else None

            if op in ("write", "edit"):
                state.current_version += 1
                state.modified = True
                if sha_str is not None:
                    state.latest_sha256 = sha_str
            else:
                # A read observes a new version if file was modified externally (different sha256)
                if state.current_version == 0:
                    state.current_version = 1
                elif sha_str is not None and state.latest_sha256 is not None and sha_str != state.latest_sha256:
                    state.current_version += 1
                if sha_str is not None:
                    state.latest_sha256 = sha_str

            state.events.append(
                FileEvent(
                    entry_id=entry.id,
                    path=path,
                    op=op,
                    version=state.current_version,
                    sha256=sha_str,
                    offset=int(msg.details.get("offset", 1)),
                    end_line=int(msg.details.get("end_line", 0)),
                    total_lines=int(msg.details.get("total_lines", 0)),
                    token_count=estimate_message_tokens(msg),
                    order_index=order_idx,
                )
            )
        return tracker

    def modified_paths(self) -> list[str]:
        return sorted(path for path, st in self._files.items() if st.modified)

    def read_paths(self) -> list[str]:
        return sorted(self._files.keys())

    def find_stale_reads(self) -> list[StaleReadCandidate]:
        """
        A read event R is stale if:
        1. A later write/edit mutated the same file (making R's snapshot outdated), OR
        2. A later read of the same file covers R's line range (making R strictly redundant).
        Disjoint line slices of an unmodified file are preserved as fresh.
        """
        stale: list[StaleReadCandidate] = []
        for state in self._files.values():
            events = state.events
            for i, ev in enumerate(events):
                if ev.op != "read":
                    continue
                superseding: FileEvent | None = None
                for later in events[i + 1 :]:
                    if later.op in ("write", "edit"):
                        superseding = later
                        break
                    if later.op == "read":
                        # Covers same/wider range, or external change detected via version bump
                        covers_range = (
                            later.offset <= ev.offset
                            and (later.end_line >= ev.end_line or later.end_line == 0)
                        )
                        if covers_range or later.version > ev.version:
                            superseding = later
                            break
                if superseding is not None:
                    stale.append(
                        StaleReadCandidate(
                            entry_id=ev.entry_id,
                            path=ev.path,
                            superseded_by_entry_id=superseding.entry_id,
                            superseded_by_op=superseding.op,
                            read_version=ev.version,
                            current_version=state.current_version,
                            offset=ev.offset,
                            end_line=ev.end_line,
                            total_lines=ev.total_lines,
                            original_tokens=ev.token_count,
                        )
                    )
        return stale
