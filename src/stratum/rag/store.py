"""Local SQLite FTS5 (BM25) + optional Vector RRF hybrid knowledge store."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import threading
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from stratum.context.token_counter import estimate_text_tokens

from .chunker import DocChunk, chunk_document

SUPPORTED_DOC_EXTENSIONS = {".md", ".txt", ".rst", ".pdf"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".stratum", "dist", "build"}
FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_\-\u4e00-\u9fff]+")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def normalize_for_fts(text: str) -> str:
    """
    Preserve ASCII technical identifiers verbatim (e.g. TIM2_CR1, 0x40000000) while expanding
    contiguous CJK runs into overlapping bigrams so SQLite FTS5 unicode61 recalls unspaced Chinese.
    """

    def _expand_cjk(match: re.Match[str]) -> str:
        run = match.group(0)
        if len(run) == 1:
            return f" {run} "
        bigrams = " ".join(run[i : i + 2] for i in range(len(run) - 1))
        return f" {bigrams} "

    return CJK_RUN_RE.sub(_expand_cjk, text)


class Embedder(Protocol):
    """Optional embedding provider for dense vector recall fused with BM25 via RRF."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    doc_path: str
    chunk_index: int
    page: int | None
    heading_path: str
    snippet: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None


@dataclass(frozen=True, slots=True)
class IndexStats:
    indexed_files: int
    skipped_unchanged: int
    total_chunks: int


def _pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> tuple[float, ...]:
    count = len(blob) // 4
    return struct.unpack(f"<{count}f", blob)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _build_fts_query(raw_query: str, stop_words: Collection[str] = ()) -> str:
    tokens = [token for token in FTS_TOKEN_RE.findall(normalize_for_fts(raw_query))
              if token.casefold() not in stop_words]
    if not tokens:
        return ""
    # Deduplicate while preserving order; join with OR so partial multi-term queries still rank cleanly
    unique_tokens = list(dict.fromkeys(tokens))[:24]
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


class KnowledgeStore:
    """
    Zero-external-server hybrid RAG store backed by a single SQLite file:
    - Exact technical-identifier BM25 via FTS5 (`tokenchars "_-"` preserves register names like TIM2_CR1)
    - Optional dense vector cosine similarity fused via Reciprocal Rank Fusion (RRF)
    - Incremental indexing keyed on file SHA-256
    """

    def __init__(self, db_path: Path, *, embedder: Embedder | None = None) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        """Group local metadata and index changes under a single SQLite commit."""
        with self._lock:
            if self._conn.in_transaction:
                yield self._conn
                return
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield self._conn

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page INTEGER,
                heading_path TEXT NOT NULL,
                content TEXT NOT NULL,
                token_estimate INTEGER NOT NULL,
                embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_order ON chunks(doc_path, chunk_index);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks(doc_path, page);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                heading_path,
                content,
                tokenize = "unicode61 tokenchars '_-'"
            );
            """
        )
        self._conn.commit()

    def index_file(self, abs_path: Path, *, root: Path | None = None, max_chars: int = 1_800) -> tuple[bool, int]:
        """Index or incrementally re-index a single document. Returns (was_indexed, chunk_count)."""
        resolved = abs_path.resolve()
        try:
            doc_path = resolved.relative_to(root.resolve()).as_posix() if root else resolved.name
        except ValueError:
            doc_path = resolved.as_posix()

        file_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()[:24]
        with self._lock:
            row = self._conn.execute("SELECT sha256, chunk_count FROM documents WHERE doc_path = ?", (doc_path,)).fetchone()
        if row is not None and row["sha256"] == file_sha:
            return False, int(row["chunk_count"])

        chunks = chunk_document(resolved, doc_path, max_chars=max_chars)
        self._replace_chunks(doc_path, file_sha, chunks)
        return True, len(chunks)

    def index_text(self, key: str, text: str) -> None:
        """Replace a short logical document, keeping its key and body searchable together."""
        digest = hashlib.sha256(text.encode()).hexdigest()[:24]
        chunk = DocChunk(
            chunk_id="text:" + hashlib.sha256(key.encode()).hexdigest(),
            doc_path=key, chunk_index=0, page=None, heading_path=key,
            content=text, token_estimate=estimate_text_tokens(text),
        )
        self._replace_chunks(key, digest, [chunk])

    def _replace_chunks(self, doc_path: str, file_sha: str, chunks: Sequence[DocChunk]) -> None:
        vectors: list[bytes | None] = [None] * len(chunks)
        if self.embedder is not None and chunks:
            raw_vecs = self.embedder.embed([f"{c.heading_path}\n{c.content}" for c in chunks])
            vectors = [_pack_vector(v) for v in raw_vecs]

        with self.transaction():
            old_ids = [
                r["chunk_id"]
                for r in self._conn.execute("SELECT chunk_id FROM chunks WHERE doc_path = ?", (doc_path,)).fetchall()
            ]
            if old_ids:
                self._conn.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", [(cid,) for cid in old_ids])
                self._conn.execute("DELETE FROM chunks WHERE doc_path = ?", (doc_path,))

            for chunk, vec_blob in zip(chunks, vectors, strict=True):
                self._conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_path, chunk_index, page, heading_path, content, token_estimate, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_path,
                        chunk.chunk_index,
                        chunk.page,
                        chunk.heading_path,
                        chunk.content,
                        chunk.token_estimate,
                        vec_blob,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, heading_path, content) VALUES (?, ?, ?)",
                    (
                        chunk.chunk_id,
                        normalize_for_fts(chunk.heading_path),
                        normalize_for_fts(chunk.content),
                    ),
                )

            self._conn.execute(
                """
                INSERT INTO documents (doc_path, sha256, chunk_count, indexed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    chunk_count = excluded.chunk_count,
                    indexed_at = excluded.indexed_at
                """,
                (doc_path, file_sha, len(chunks), datetime.now(UTC).isoformat()),
            )

    def index_path(self, target: Path, *, root: Path | None = None, max_chars: int = 1_800) -> IndexStats:
        """Index a single file or recursively index all supported docs (.md/.txt/.rst/.pdf) under a directory."""
        resolved = target.resolve()
        files: list[Path] = []
        if resolved.is_file():
            files.append(resolved)
        elif resolved.is_dir():
            for dirpath, dirs, filenames in os.walk(resolved):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for fname in sorted(filenames):
                    p = Path(dirpath) / fname
                    if p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS:
                        files.append(p)

        indexed = 0
        skipped = 0
        total_chunks = 0
        for f in files:
            changed, count = self.index_file(f, root=root or resolved.parent, max_chars=max_chars)
            if changed:
                indexed += 1
            else:
                skipped += 1
            total_chunks += count
        return IndexStats(indexed_files=indexed, skipped_unchanged=skipped, total_chunks=total_chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_filter: str | None = None,
        rrf_k: int = 60,
        min_vector_similarity: float | None = None,
        exclude_paths: Collection[str] = (),
        stop_words: Collection[str] = (),
    ) -> list[SearchHit]:
        """Hybrid search combining SQLite FTS5 BM25 and optional dense cosine similarity via RRF."""
        bm25_ranks: dict[str, int] = {}
        vector_ranks: dict[str, int] = {}
        candidate_limit = max(top_k * 4, 20)

        excluded = json.dumps(list(exclude_paths)) if exclude_paths else None
        fts_expr = _build_fts_query(query, stop_words)
        if fts_expr:
            sql = (
                "SELECT f.chunk_id, bm25(chunks_fts, 2.0, 1.0) AS rank_score "
                "FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id "
                "WHERE chunks_fts MATCH ? "
            )
            params: list[object] = [fts_expr]
            if doc_filter:
                sql += "AND c.doc_path LIKE ? "
                params.append(f"%{doc_filter}%")
            if excluded:
                sql += "AND c.doc_path NOT IN (SELECT value FROM json_each(?)) "
                params.append(excluded)
            sql += "ORDER BY rank_score ASC LIMIT ?"
            params.append(candidate_limit)
            rows = self._conn.execute(sql, params).fetchall()
            for rank_idx, row in enumerate(rows, start=1):
                bm25_ranks[str(row["chunk_id"])] = rank_idx

        if self.embedder is not None:
            q_vec = self.embedder.embed([query])[0]
            vec_sql = "SELECT chunk_id, embedding FROM chunks WHERE embedding IS NOT NULL"
            vec_params: list[object] = []
            if doc_filter:
                vec_sql += " AND doc_path LIKE ?"
                vec_params.append(f"%{doc_filter}%")
            if excluded:
                vec_sql += " AND doc_path NOT IN (SELECT value FROM json_each(?))"
                vec_params.append(excluded)
            scored: list[tuple[float, str]] = []
            for row in self._conn.execute(vec_sql, vec_params).fetchall():
                sim = _cosine_similarity(q_vec, _unpack_vector(row["embedding"]))
                if min_vector_similarity is not None and sim < min_vector_similarity:
                    continue
                scored.append((sim, str(row["chunk_id"])))
            scored.sort(key=lambda pair: -pair[0])
            for rank_idx, (_sim, cid) in enumerate(scored[:candidate_limit], start=1):
                vector_ranks[cid] = rank_idx

        all_ids = set(bm25_ranks) | set(vector_ranks)
        if not all_ids:
            return []

        fused: list[tuple[float, str]] = []
        for cid in all_ids:
            score = 0.0
            if cid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[cid])
            if cid in vector_ranks:
                score += 1.0 / (rrf_k + vector_ranks[cid])
            fused.append((score, cid))
        fused.sort(key=lambda pair: (-pair[0], pair[1]))

        top_entries = fused[:top_k]
        placeholders = ",".join("?" for _ in top_entries)
        meta_rows = {
            str(r["chunk_id"]): r
            for r in self._conn.execute(
                f"SELECT chunk_id, doc_path, chunk_index, page, heading_path, content FROM chunks WHERE chunk_id IN ({placeholders})",
                [cid for _, cid in top_entries],
            ).fetchall()
        }

        hits: list[SearchHit] = []
        for score, cid in top_entries:
            row = meta_rows.get(cid)
            if row is None:
                continue
            content = str(row["content"])
            snippet = content[:300].replace("\n", " ")
            if len(content) > 300:
                snippet += "..."
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    doc_path=str(row["doc_path"]),
                    chunk_index=int(row["chunk_index"]),
                    page=int(row["page"]) if row["page"] is not None else None,
                    heading_path=str(row["heading_path"]),
                    snippet=snippet,
                    score=score,
                    bm25_rank=bm25_ranks.get(cid),
                    vector_rank=vector_ranks.get(cid),
                )
            )
        return hits

    def read_chunk(self, chunk_id: str, *, neighbors: int = 0) -> list[DocChunk]:
        row = self._conn.execute(
            "SELECT doc_path, chunk_index FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return []
        doc_path = str(row["doc_path"])
        center = int(row["chunk_index"])
        lo = max(0, center - max(0, neighbors))
        hi = center + max(0, neighbors)
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_path, chunk_index, page, heading_path, content, token_estimate
            FROM chunks
            WHERE doc_path = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_path, lo, hi),
        ).fetchall()
        return [
            DocChunk(
                chunk_id=str(r["chunk_id"]),
                doc_path=str(r["doc_path"]),
                chunk_index=int(r["chunk_index"]),
                page=int(r["page"]) if r["page"] is not None else None,
                heading_path=str(r["heading_path"]),
                content=str(r["content"]),
                token_estimate=int(r["token_estimate"]),
            )
            for r in rows
        ]

    def read_page(self, doc_path: str, page: int) -> list[DocChunk]:
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_path, chunk_index, page, heading_path, content, token_estimate
            FROM chunks
            WHERE doc_path LIKE ? AND page = ?
            ORDER BY chunk_index ASC
            """,
            (f"%{doc_path}%", page),
        ).fetchall()
        return [
            DocChunk(
                chunk_id=str(r["chunk_id"]),
                doc_path=str(r["doc_path"]),
                chunk_index=int(r["chunk_index"]),
                page=int(r["page"]) if r["page"] is not None else None,
                heading_path=str(r["heading_path"]),
                content=str(r["content"]),
                token_estimate=int(r["token_estimate"]),
            )
            for r in rows
        ]

    def list_documents(self) -> list[tuple[str, int]]:
        with self._lock:
            rows = self._conn.execute("SELECT doc_path, chunk_count FROM documents ORDER BY doc_path ASC").fetchall()
        return [(str(r["doc_path"]), int(r["chunk_count"])) for r in rows]

    def delete_document(self, doc_path: str) -> bool:
        """Atomically delete a document and all of its chunks/FTS entries."""
        with self.transaction():
            row = self._conn.execute("SELECT 1 FROM documents WHERE doc_path = ?", (doc_path,)).fetchone()
            if row is None:
                return False
            old_ids = [
                r["chunk_id"]
                for r in self._conn.execute("SELECT chunk_id FROM chunks WHERE doc_path = ?", (doc_path,)).fetchall()
            ]
            if old_ids:
                self._conn.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", [(cid,) for cid in old_ids])
            self._conn.execute("DELETE FROM chunks WHERE doc_path = ?", (doc_path,))
            self._conn.execute("DELETE FROM documents WHERE doc_path = ?", (doc_path,))
        return True
