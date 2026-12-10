"""Atomic disk-and-session checkpoint manager for one-command rollback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True, slots=True)
class RollbackResult:
    target_entry_id: str | None
    restored_files: tuple[str, ...]
    deleted_files: tuple[str, ...]
    undone_entries: int


class CheckpointManager:
    """
    Captures pre-mutation file snapshots bound to session entries so `/rollback <entry_id>`
    restores both disk files and session tree position atomically without polluting Git history.
    """

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._records: list[FileSnapshotRecord] = []

    @property
    def records(self) -> tuple[FileSnapshotRecord, ...]:
        return tuple(self._records)

    def capture_before_write(self, raw_path: str, *, anchor_entry_id: str | None) -> FileSnapshotRecord:
        candidate = Path(raw_path)
        abs_path = candidate.resolve() if candidate.is_absolute() else (self.cwd / candidate).resolve()
        try:
            rel_path = abs_path.relative_to(self.cwd).as_posix()
        except ValueError:
            rel_path = abs_path.as_posix()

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

        self._records.append(rec)
        return rec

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
            if target_entry_id is None or rec.anchor_entry_id in undone_anchors:
                to_revert.append(rec)
            else:
                remaining.append(rec)

        restored: list[str] = []
        deleted: list[str] = []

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

        self._records = remaining
        session.navigate(target_entry_id)
        return RollbackResult(
            target_entry_id=target_entry_id,
            restored_files=tuple(sorted(restored)),
            deleted_files=tuple(sorted(deleted)),
            undone_entries=undone_entries,
        )
