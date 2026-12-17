"""Workspace notes, reviewed updates and expiration backed by a local RAG index."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from stratum.ai.types import LLMMessage
from stratum.memory_extraction import Suggestion, extract_suggestions
from stratum.rag.store import Embedder, KnowledgeStore

# A match on a common question word alone is poor evidence for injecting a note.
_QUERY_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "and",
        "on",
        "in",
        "for",
        "with",
        "how",
        "what",
        "which",
        "where",
        "can",
        "should",
        "do",
        "does",
        "i",
        "we",
        "you",
        "it",
        "this",
        "that",
        "my",
        "our",
        "your",
        "是什",
        "什么",
        "如何",
        "怎么",
        "是否",
        "这个",
        "那个",
        "我们",
        "请问",
    ]
)


@dataclass(frozen=True, slots=True)
class RankingPolicy:
    """Bounded feedback on RRF candidates. Mere retrieval earns no boost."""

    half_life_days: float = 90
    decay: float = 0.12
    usage_weight: float = 0.04
    verification_weight: float = 0.10
    min_vector_similarity: float = 0.7

    def __post_init__(self) -> None:
        if not math.isfinite(self.half_life_days) or self.half_life_days <= 0:
            raise ValueError("Use a positive half life.")
        if not all(
            0 <= w <= 1
            for w in (
                self.decay,
                self.usage_weight,
                self.verification_weight,
                self.min_vector_similarity,
            )
        ):
            raise ValueError("Memory ranking weights must be in [0, 1].")

    def factor(self, age: float, uses: int, checks: int) -> float:
        freshness = 0.5 ** (max(0, age) / (86400 * self.half_life_days))
        return (
            1
            - self.decay * (1 - freshness)
            + self.usage_weight * uses / (uses + 2)
            + self.verification_weight * checks / (checks + 1)
        )


@dataclass(frozen=True, slots=True)
class Note:
    key: str
    text: str
    source: str
    updated_at: str
    expires_at: float | None
    version: int = 0


@dataclass(frozen=True, slots=True)
class PendingNote:
    suggestion: Suggestion
    previous: Note | None
    revision: int = 0


@dataclass(frozen=True, slots=True)
class MemoryEvent:
    key: str
    version: int
    source: str
    text: str
    op: str = "add"
    replaces: int | None = None
    scope: str = "project"

    @classmethod
    def from_note(cls, note: Note, previous: MemoryEvent | None = None) -> MemoryEvent:
        return cls(
            note.key,
            note.version,
            note.source,
            note.text,
            "update" if previous else "add",
            previous.version if previous else None,
        )


class ProjectMemory:
    """One note per key. Suggestions are ephemeral and never enter the search index."""

    def __init__(
        self,
        cwd: Path,
        *,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.time,
        ranking: RankingPolicy = RankingPolicy(),
    ) -> None:
        self.cwd = cwd.resolve()
        path = self.cwd / ".stratum" / "memory.sqlite"
        if path.resolve() != path:
            raise ValueError("Project memory requires a local .stratum/memory.sqlite file.")
        self._store = KnowledgeStore(path, embedder=embedder)
        self._clock = clock
        self.ranking = ranking
        self._pending: dict[str, PendingNote] = {}
        with self._store.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS note_meta (
                key TEXT PRIMARY KEY, source TEXT NOT NULL, expires_at REAL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_note_expiry ON note_meta(expires_at)")
            # Keep revisions after deletion to reject delayed candidates, even for
            # absent -> saved -> forgotten keys. No old text is kept here.
            db.execute("""CREATE TABLE IF NOT EXISTS note_state (
                revision INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL,
                confirmed REAL NOT NULL, uses INTEGER DEFAULT 0, checks INTEGER DEFAULT 0
            )""")
            db.execute(
                """INSERT INTO note_state(key, confirmed)
                SELECT doc_path, COALESCE(unixepoch(indexed_at), ?) FROM documents
                WHERE doc_path NOT IN (SELECT key FROM note_state)""",
                (clock(),),
            )
            db.execute("""CREATE TABLE IF NOT EXISTS memory_projection (
                session TEXT, epoch TEXT, anchor TEXT, position INTEGER, key TEXT, event TEXT,
                PRIMARY KEY(session, epoch, anchor, position)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_projection_key ON memory_projection(key)")
            db.execute("""CREATE TABLE IF NOT EXISTS memory_redactions (
                size INTEGER, digest BLOB PRIMARY KEY
            )""")

    def close(self) -> None:
        self._store.close()
        self._pending.clear()

    def projection(
        self, session: str, epoch: str, anchors: Sequence[str]
    ) -> dict[str, list[MemoryEvent]]:
        result: dict[str, list[MemoryEvent]] = {}
        with self._store.transaction(write=False) as db:
            for anchor, event in db.execute(
                """SELECT anchor,event FROM memory_projection
                    WHERE session=? AND epoch=? AND anchor IN (SELECT value FROM json_each(?))
                    ORDER BY anchor,position""",
                (session, epoch, json.dumps(list(anchors))),
            ):
                result.setdefault(anchor, []).append(MemoryEvent(**json.loads(event)))
        return result

    def commit_projection(
        self, session: str, epoch: str, anchor: str, events: Sequence[MemoryEvent]
    ) -> None:
        with self._store.transaction() as db:
            for i, event in enumerate(events):
                # A concurrent forget must never be undone by a late request commit.
                if self.revision(event.key) != event.version:
                    continue
                db.execute(
                    "INSERT OR IGNORE INTO memory_projection VALUES (?,?,?,?,?,?)",
                    (
                        session,
                        epoch,
                        anchor,
                        i,
                        event.key,
                        json.dumps(asdict(event), ensure_ascii=False),
                    ),
                )

    def get(self, key: str) -> Note | None:
        with self._store.transaction(write=False) as db:
            row = db.execute(
                """SELECT d.doc_path, c.content, COALESCE(m.source, 'manual'), d.indexed_at, m.expires_at,s.revision
                FROM documents d JOIN chunks c ON d.doc_path=c.doc_path
                JOIN note_state s ON s.key=d.doc_path
                LEFT JOIN note_meta m ON m.key=d.doc_path
                WHERE d.doc_path=? AND (m.expires_at IS NULL OR m.expires_at>?)""",
                (key, self._clock()),
            ).fetchone()
            return Note(*row) if row else None

    def _put(
        self, db: sqlite3.Connection, key: str, text: str, source: str, expires: float | None
    ) -> None:
        if not re.fullmatch(r"[\w.-]{1,64}", key):
            raise ValueError("Use a key of 1-64 letters, digits, underscores, dots or hyphens.")
        text = text.strip()
        if not 1 <= len(text) <= 1000:
            raise ValueError("Provide a project note of 1-1000 characters.")
        self._store.index_text(key, text)
        db.execute(
            "INSERT OR REPLACE INTO note_state(key,confirmed) VALUES (?,?)", (key, self._clock())
        )
        db.execute(
            "INSERT OR REPLACE INTO note_meta(key,source,expires_at) VALUES(?,?,?)",
            (key, source, expires),
        )

    def _deadline(self, seconds: float) -> float:
        if not math.isfinite(seconds) or not 0 < seconds <= 36500 * 86400:
            raise ValueError("Use a positive lifetime of up to 36500 days.")
        return self._clock() + seconds

    def save(self, key: str, text: str, *, ttl_seconds: float | None = None) -> None:
        """Explicit upsert. A fresh save defaults to no expiration."""
        with self._store.transaction() as db:
            expires = self._deadline(ttl_seconds) if ttl_seconds is not None else None
            self._put(db, key, text, "manual", expires)
        self._pending.pop(key, None)

    def update(self, key: str, text: str) -> None:
        """Edit only an active note, preserving its deadline."""
        with self._store.transaction() as db:
            old = self.get(key)
            if old is None:
                raise ValueError("No active note with that key.")
            self._put(db, key, text, "manual", old.expires_at)
        self._pending.pop(key, None)

    def expire(self, key: str, ttl_seconds: float | None) -> None:
        with self._store.transaction() as db:
            old = self.get(key)
            if old is None:
                raise ValueError("No active note with that key.")
            expires = self._deadline(ttl_seconds) if ttl_seconds is not None else None
            db.execute(
                "INSERT OR REPLACE INTO note_meta(key,source,expires_at) VALUES(?,?,?)",
                (key, old.source, expires),
            )
        self._pending.pop(key, None)

    def _expired(self, db: sqlite3.Connection) -> set[str]:
        return {
            row[0]
            for row in db.execute("SELECT key FROM note_meta WHERE expires_at<=?", (self._clock(),))
        }

    def keys(self) -> list[str]:
        with self._store.transaction(write=False) as db:
            expired = self._expired(db)
            return [key for key, _ in self._store.list_documents() if key not in expired]

    def redactions(self) -> dict[int, set[bytes]]:
        fingerprints: dict[int, set[bytes]] = {}
        with self._store.transaction(write=False) as db:
            for size, digest in db.execute("SELECT size,digest FROM memory_redactions"):
                fingerprints.setdefault(size, set()).add(digest)
        return fingerprints

    def forget(self, key: str, *, sensitive: bool = False) -> bool:
        with self._store.transaction() as db:
            if sensitive:
                values = {
                    row[0]
                    for row in db.execute("SELECT content FROM chunks WHERE doc_path=?", (key,))
                }
                values.update(
                    json.loads(row[0])["text"]
                    for row in db.execute("SELECT event FROM memory_projection WHERE key=?", (key,))
                )
                if key in self._pending:
                    values.add(self._pending[key].suggestion.text)
                for text in values - {""}:
                    for value in {text, json.dumps(text, ensure_ascii=False)[1:-1]}:
                        db.execute(
                            "INSERT OR IGNORE INTO memory_redactions VALUES (?,?)",
                            (len(value), hashlib.sha256(value.encode()).digest()),
                        )
            removed = self._store.delete_document(key)
            db.execute("DELETE FROM note_meta WHERE key=?", (key,))
            db.execute("DELETE FROM memory_projection WHERE key=?", (key,))
            db.execute(
                "INSERT OR REPLACE INTO note_state(key,confirmed) VALUES (?,?)",
                (key, self._clock()),
            )
        return self._pending.pop(key, None) is not None or removed

    def prune(self) -> int:
        with self._store.transaction() as db:
            expired = self._expired(db)
            for key in expired:
                self.forget(key)
            return len(expired)

    def feedback(self, key: str, *, version: int, verified: bool = False) -> None:
        """Record effective use or independent verification of a specific version."""
        with self._store.transaction() as db:
            note = self.get(key)
            if not note or note.version != version:
                raise ValueError("No matching active note version.")
            if verified:
                db.execute(
                    "UPDATE note_state SET checks=checks+1, confirmed=? WHERE key=?",
                    (self._clock(), key),
                )
            else:
                db.execute("UPDATE note_state SET uses=uses+1 WHERE key=?", (key,))

    def search(self, query: str, *, top_k: int = 3, exclude: Sequence[str] = ()) -> dict[str, str]:
        """Filter expired notes before both BM25 and vector ranking."""
        if not query.strip() or top_k < 1:
            return {}
        with self._store.transaction(write=False) as db:
            hits = self._store.search(
                query,
                top_k=max(12, top_k * 3),
                min_vector_similarity=self.ranking.min_vector_similarity,
                exclude_paths=self._expired(db).union(exclude),
                stop_words=_QUERY_STOP_WORDS,
            )
            now = self._clock()
            ranked = []
            for hit in hits:
                state = db.execute(
                    "SELECT confirmed,uses,checks FROM note_state WHERE key=?", (hit.doc_path,)
                ).fetchone()
                if state and (note := self.get(hit.doc_path)):
                    factor = self.ranking.factor(now - state[0], state[1], state[2])
                    ranked.append((hit.score * factor, note))
            ranked.sort(key=lambda pair: -pair[0])
            return {note.key: note.text for _, note in ranked[:top_k]}

    def revalidate(self, notes: dict[str, str]) -> dict[str, str]:
        """Drop stale cached hits without paying for another embedding lookup."""
        with self._store.transaction(write=False):
            return {
                key: text
                for key, text in notes.items()
                if (note := self.get(key)) and note.text == text
            }

    def suggest(self, messages: Sequence[LLMMessage]) -> list[PendingNote]:
        """Stage new or changed facts. Only accept() can promote them to durable notes."""
        return self.stage(extract_suggestions(messages))

    def revision(self, key: str | None = None) -> int:
        with self._store.transaction(write=False) as db:
            if key is None:
                return db.execute("SELECT COALESCE(MAX(revision),0) FROM note_state").fetchone()[0]
            row = db.execute("SELECT revision FROM note_state WHERE key=?", (key,)).fetchone()
            return row[0] if row else 0

    def stage(
        self, suggestions: Sequence[Suggestion], *, as_of: int | None = None
    ) -> list[PendingNote]:
        staged = []
        with self._store.transaction(write=False):
            for item in suggestions:
                revision = self.revision(item.key)
                if as_of is not None and revision > as_of:
                    continue
                pending = self._pending.get(item.key)
                if pending and item.source != "user" and pending.suggestion.source == "user":
                    continue
                old = self.get(item.key)
                if old and old.text == item.text:
                    if item.source == "user":
                        self._pending.pop(item.key, None)
                    continue
                candidate = PendingNote(item, old, revision)
                if self._pending.get(item.key) != candidate:
                    self._pending[item.key] = candidate
                    staged.append(candidate)
        return staged

    def pending(self) -> list[PendingNote]:
        with self._store.transaction(write=False):
            for key, candidate in list(self._pending.items()):
                if self.get(key) != candidate.previous or self.revision(key) != candidate.revision:
                    del self._pending[key]
            return list(self._pending.values())

    def reject(self, key: str) -> bool:
        return self._pending.pop(key, None) is not None

    def accept(self, key: str) -> None:
        with self._store.transaction() as db:
            candidate = self._pending.get(key)
            if candidate is None:
                raise ValueError("No pending suggestion with that key.")
            old = self.get(key)
            if old != candidate.previous or self.revision(key) != candidate.revision:
                self.reject(key)
                raise ValueError("Project note changed or expired. Suggestion discarded.")
            item = candidate.suggestion
            self._put(db, key, item.text, item.source, old.expires_at if old else None)
        self.reject(key)
