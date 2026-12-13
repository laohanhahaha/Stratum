"""Workspace file checkpoints and conflict-checked rollback."""

from __future__ import annotations

import base64
import hashlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from stratum.agent.contracts import RecoveryCheckResult
from stratum.session.store import SessionManager


@dataclass(frozen=True, slots=True)
class FileSnapshotRecord:
    """Pre-mutation snapshot bound to the session leaf active right before a write/edit."""

    anchor_entry_id: str | None
    abs_path: Path
    rel_path: str
    existed_before: bool
    before_bytes: bytes | None
    before_sha256: str | None
    key: str = field(default_factory=lambda: uuid.uuid4().hex)
    after_sha256: str | None = None


def _fingerprint(path: Path) -> str:
    if not path.exists():
        return "missing"
    if not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class RollbackResult:
    target_entry_id: str | None
    restored_files: tuple[str, ...]
    deleted_files: tuple[str, ...]
    undone_entries: int


class CheckpointManager:
    """
    Captures pre-mutation file snapshots bound to session entries so `/rollback <entry_id>`
    restores tracked files and session tree position without changing Git history.
    """

    name: str = "files"

    def __init__(self, cwd: Path, *, review_tools: tuple[str, ...] = ("write", "edit")) -> None:
        self.cwd = cwd.resolve()
        self.review_tools = review_tools
        self._records: list[FileSnapshotRecord] = []
        self._session: SessionManager | None = None

    def _workspace_path(self, raw: str) -> Path:
        path = (self.cwd / raw).resolve()
        if not path.is_relative_to(self.cwd) or path == self.cwd:
            raise ValueError(f"Checkpoint path outside workspace: {raw}")
        return path

    def bind(self, session: SessionManager) -> None:
        if session.path is None or self._session is session:
            return
        if self._session is not None or self._records or Path(session.header.cwd).resolve() != self.cwd:
            raise ValueError("Checkpoint manager belongs to a different workspace or session.")
        records = []
        for key, data in session.snapshots.items():
            path = self._workspace_path(data["path"])
            if path != self.cwd / data["path"]:
                raise ValueError("Checkpoint target changed since capture.")
            raw = base64.b64decode(data["before"], validate=True) if data["before"] is not None else None
            records.append(FileSnapshotRecord(
                data["anchor"], path, data["path"], raw is not None, raw,
                hashlib.sha256(raw).hexdigest()[:16] if raw is not None else None, key, data.get("after"),
            ))
        self._session = session
        self._records = records

    def complete(self, record: FileSnapshotRecord) -> None:
        after = _fingerprint(record.abs_path)
        if self._session:
            self._session.save_checkpoint(record.key, after=after)
        self._records[self._records.index(record)] = replace(record, after_sha256=after)

    def inspect_files(self, anchors: set[str]) -> dict[str, str]:
        files: dict[str, str] = {}
        for record in reversed(self._records):
            if record.anchor_entry_id not in anchors or record.rel_path in files:
                continue
            try:
                if self._workspace_path(record.rel_path) != record.abs_path:
                    raise ValueError("Target changed")
                current = _fingerprint(record.abs_path)
                before = hashlib.sha256(record.before_bytes).hexdigest() if record.before_bytes is not None else "missing"
                if record.after_sha256 is not None:
                    status = "verified" if current == record.after_sha256 else "changed_externally"
                else:
                    status = "unchanged" if current == before else "outcome_unknown"
            except (OSError, ValueError):
                status = "unavailable"
            files[record.rel_path] = status
        return files

    def inspect_recovery(self, session: SessionManager, anchors: set[str]) -> RecoveryCheckResult:
        del session
        return RecoveryCheckResult(
            name=self.name,
            checks=self.inspect_files(anchors),
            review_tools=self.review_tools,
            summary_label="Workspace checks",
        )

    def create_hook(self, get_leaf_id: Callable[[], str | None]) -> Any:
        from stratum.plugins.checkpoint import CheckpointHook

        return CheckpointHook(self, get_leaf_id, mutating_tools=frozenset(self.review_tools))

    @property
    def records(self) -> tuple[FileSnapshotRecord, ...]:
        return tuple(self._records)

    def capture_before_write(self, raw_path: str, *, anchor_entry_id: str | None) -> FileSnapshotRecord:
        abs_path = self._workspace_path(raw_path)
        rel_path = abs_path.relative_to(self.cwd).as_posix()
        if abs_path.exists() and not abs_path.is_file():
            raise ValueError("Cannot checkpoint a directory.")

        if abs_path.exists() and abs_path.is_file():
            raw_bytes = abs_path.read_bytes()
            rec = FileSnapshotRecord(
                anchor_entry_id=anchor_entry_id,
                abs_path=abs_path,
                rel_path=rel_path,
                existed_before=True,
                before_bytes=raw_bytes,
                before_sha256=hashlib.sha256(raw_bytes).hexdigest()[:16],
            )
        else:
            rec = FileSnapshotRecord(
                anchor_entry_id=anchor_entry_id,
                abs_path=abs_path,
                rel_path=rel_path,
                existed_before=False,
                before_bytes=None,
                before_sha256=None,
            )

        if self._session:
            self._session.save_checkpoint(
                rec.key, anchor=anchor_entry_id, path=rel_path,
                before=base64.b64encode(rec.before_bytes).decode() if rec.before_bytes is not None else None,
            )
        self._records.append(rec)
        return rec

    def discard(self, record: FileSnapshotRecord) -> None:
        """Drop a reservation for a tool call that never started."""
        if self._session:
            self._session.discard_checkpoints([record.key])
        self._records = [item for item in self._records if item is not record]

    def rollback_to(self, session: SessionManager, target_entry_id: str | None) -> RollbackResult:
        """
        Revert all captured file mutations made after `target_entry_id` on the current branch,
        and navigate the session tree back to `target_entry_id`.
        """
        branch = session.get_branch()
        if target_entry_id is None:
            keep_ids: set[str] = set()
            undone_entries = len(branch)
        else:
            target_idx = next((i for i, e in enumerate(branch) if e.id == target_entry_id), None)
            if target_idx is None:
                raise KeyError(f"Target entry '{target_entry_id}' is not on the active session branch.")
            keep_ids = {e.id for e in branch[: target_idx + 1]}
            undone_entries = len(branch) - (target_idx + 1)

        # Determine records whose anchor_entry_id is at or after target_entry_id
        # A mutation anchored at entry E happens AFTER E; if E == target_entry_id it was performed
        # by the turn immediately following target_entry_id, so it MUST be rolled back!
        undone_anchors = {e.id for e in branch if e.id not in keep_ids}
        if target_entry_id is not None:
            undone_anchors.add(target_entry_id)

        to_revert: list[FileSnapshotRecord] = []
        remaining: list[FileSnapshotRecord] = []
        for rec in self._records:
            if rec.anchor_entry_id in undone_anchors or (target_entry_id is None and rec.anchor_entry_id is None):
                to_revert.append(rec)
            else:
                remaining.append(rec)

        restored: list[str] = []
        deleted: list[str] = []

        expected: dict[Path, str] = {}
        for rec in reversed(to_revert):
            if self._workspace_path(rec.rel_path) != rec.abs_path or rec.abs_path.is_symlink():
                raise ValueError(f"Refusing rollback because the target changed: {rec.rel_path}")
            current = expected.get(rec.abs_path) or _fingerprint(rec.abs_path)
            before = hashlib.sha256(rec.before_bytes).hexdigest() if rec.before_bytes is not None else "missing"
            if current not in (rec.after_sha256, before):
                raise ValueError(f"Refusing rollback because the file changed or the write is unverified: {rec.rel_path}")
            expected[rec.abs_path] = before

        # Replay in reverse chronological order so multi-edit files return to exact pre-target bytes
        for rec in reversed(to_revert):
            if rec.existed_before and rec.before_bytes is not None:
                rec.abs_path.parent.mkdir(parents=True, exist_ok=True)
                rec.abs_path.write_bytes(rec.before_bytes)
                if rec.rel_path not in restored:
                    restored.append(rec.rel_path)
            else:
                if rec.abs_path.exists() and rec.abs_path.is_file():
                    rec.abs_path.unlink()
                    if rec.rel_path not in deleted:
                        deleted.append(rec.rel_path)
                    # Clean up empty parent directories inside workspace
                    parent = rec.abs_path.parent
                    while parent != self.cwd and parent.exists():
                        try:
                            parent.relative_to(self.cwd)
                            parent.rmdir()
                            parent = parent.parent
                        except (ValueError, OSError):
                            break

        if self._session:
            self._session.discard_checkpoints([rec.key for rec in to_revert])
        self._records = remaining
        session.navigate(target_entry_id)
        return RollbackResult(
            target_entry_id=target_entry_id,
            restored_files=tuple(sorted(restored)),
            deleted_files=tuple(sorted(deleted)),
            undone_entries=undone_entries,
        )
