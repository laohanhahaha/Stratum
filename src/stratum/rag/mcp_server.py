"""Standalone Single-Writer Hybrid RAG MCP Server (JSON-RPC 2.0 over stdio).

Owns `<cwd>/.stratum/knowledge.sqlite` exclusively so both stratum (CLI & Web) and external
MCP clients (Cursor, Claude Desktop, etc.) can index, search, and read technical manuals
without SQLite cross-process lock contention.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from stratum.mcp.client import MCP_PROTOCOL_VERSION

from .embedder import OpenAICompatEmbedder
from .store import Embedder, KnowledgeStore


class RagMCPServer:
    """Spec-compliant stdio MCP server exposing hybrid SQLite FTS5 + RRF RAG tools."""

    TOOLS: tuple[dict[str, Any], ...] = (
        {
            "name": "docs_index",
            "description": (
                "Incrementally index Markdown (.md/.txt) or PDF (.pdf) technical manuals inside the workspace "
                "(skips unchanged files via sha256)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file or directory path to index (default '.').",
                    }
                },
                "required": ["path"],
            },
        },
        {
            "name": "docs_list",
            "description": "List all indexed technical manuals and their chunk counts.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "docs_search",
            "description": (
                "Search indexed technical manuals and datasheets (Markdown/PDF) using hybrid SQLite FTS5 BM25 "
                "(exact registers, error codes, CJK bigrams) + optional vector RRF. Returns concise snippets "
                "with chunk_id and heading breadcrumbs; call docs_read for full details."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (register name, error code, or concept)."},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Max hits (default 6)."},
                },
                "required": ["query"],
            },
        },
        {
            "name": "docs_read",
            "description": (
                "Read full content of a manual chunk (with optional adjacent neighbor chunks) or a specific PDF page."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string", "description": "Exact chunk_id returned by docs_search."},
                    "doc_path": {"type": "string", "description": "Document path/substring when reading by page."},
                    "page": {"type": "integer", "minimum": 1, "description": "1-based PDF page number."},
                    "neighbors": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 3,
                        "description": "Adjacent chunks before/after chunk_id to include (default 1).",
                    },
                },
            },
        },
        {
            "name": "docs_delete",
            "description": "Remove an indexed document and its chunks from the RAG knowledge base.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string", "description": "Document path as returned by docs_list."}
                },
                "required": ["doc_path"],
            },
        },
    )

    def __init__(
        self,
        cwd: str | Path,
        *,
        db_path: str | Path | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.cwd = Path(cwd).resolve()
        resolved_db = Path(db_path).resolve() if db_path is not None else (self.cwd / ".stratum" / "knowledge.sqlite")
        self.store = KnowledgeStore(resolved_db, embedder=embedder)

    def close(self) -> None:
        self.store.close()

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        raw_params = msg.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "stratum-rag-mcp", "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(self.TOOLS)}}
        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _ok(self, req_id: Any, text: str, structured: dict[str, Any]) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "structuredContent": structured,
                "isError": False,
            },
        }

    def _err(self, req_id: Any, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": True,
            },
        }

    def _documents_payload(self) -> list[dict[str, Any]]:
        return [{"path": p, "chunks": c} for p, c in self.store.list_documents()]

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tname = str(params.get("name", ""))
        raw_args = params.get("arguments")
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}

        try:
            if tname == "docs_index":
                raw_path = str(args.get("path", ".")).strip() or "."
                target = Path(raw_path)
                if not target.is_absolute():
                    target = (self.cwd / target).resolve()
                else:
                    target = target.resolve()
                try:
                    target.relative_to(self.cwd)
                except ValueError:
                    return self._err(req_id, f"Index path '{raw_path}' must stay inside workspace '{self.cwd}'.")
                if not target.exists():
                    return self._err(req_id, f"Path not found: {raw_path}")
                stats = self.store.index_path(target, root=self.cwd)
                docs = self._documents_payload()
                text = (
                    f"Indexed files={stats.indexed_files}, skipped_unchanged={stats.skipped_unchanged}, "
                    f"total_chunks={stats.total_chunks}."
                )
                return self._ok(
                    req_id,
                    text,
                    {
                        "indexed_files": stats.indexed_files,
                        "skipped_unchanged": stats.skipped_unchanged,
                        "total_chunks": stats.total_chunks,
                        "documents": docs,
                    },
                )

            if tname == "docs_list":
                docs = self._documents_payload()
                if not docs:
                    text = "(no indexed documents; call docs_index first)"
                else:
                    text = "\n".join(f"- {d['path']} ({d['chunks']} chunks)" for d in docs)
                return self._ok(req_id, text, {"documents": docs})

            if tname == "docs_search":
                query = str(args.get("query", "")).strip()
                if not query:
                    return self._err(req_id, "Missing required argument 'query'.")
                top_k = max(1, min(int(args.get("top_k") or 6), 20))
                hits = self.store.search(query, top_k=top_k)
                hit_dicts = [
                    {
                        "chunk_id": h.chunk_id,
                        "doc_path": h.doc_path,
                        "chunk_index": h.chunk_index,
                        "page": h.page,
                        "heading_path": h.heading_path,
                        "snippet": h.snippet,
                        "score": round(h.score, 6),
                        "bm25_rank": h.bm25_rank,
                        "vector_rank": h.vector_rank,
                    }
                    for h in hits
                ]
                if not hits:
                    return self._ok(req_id, f"No matches found for query: {query!r}", {"query": query, "hits": []})
                lines = [f"Found {len(hits)} match(es) for {query!r}:"]
                for idx, h in enumerate(hits, start=1):
                    page_info = f" p.{h.page}" if h.page is not None else ""
                    ranks: list[str] = []
                    if h.bm25_rank is not None:
                        ranks.append(f"bm25#{h.bm25_rank}")
                    if h.vector_rank is not None:
                        ranks.append(f"vec#{h.vector_rank}")
                    rank_str = f" ({', '.join(ranks)})" if ranks else ""
                    lines.append(
                        f"{idx}. [{h.chunk_id}] {h.doc_path}{page_info} | {h.heading_path}{rank_str}\n"
                        f"   {h.snippet}"
                    )
                return self._ok(req_id, "\n".join(lines), {"query": query, "hits": hit_dicts})

            if tname == "docs_read":
                chunk_id = str(args.get("chunk_id", "")).strip()
                doc_path = str(args.get("doc_path", "")).strip()
                page = args.get("page")
                neighbors = max(0, min(int(args.get("neighbors", 1)), 3))

                if chunk_id:
                    chunks = self.store.read_chunk(chunk_id, neighbors=neighbors)
                elif doc_path and page is not None:
                    chunks = self.store.read_page(doc_path, int(page))
                else:
                    return self._err(req_id, "Provide either 'chunk_id' or both 'doc_path' and 'page'.")

                if not chunks:
                    return self._err(req_id, "No matching document section found.")

                chunk_dicts = [
                    {
                        "chunk_id": c.chunk_id,
                        "doc_path": c.doc_path,
                        "page": c.page,
                        "heading_path": c.heading_path,
                        "content": c.content,
                        "token_estimate": c.token_estimate,
                    }
                    for c in chunks
                ]
                parts: list[str] = []
                for c in chunks:
                    page_tag = f" (page {c.page})" if c.page is not None else ""
                    parts.append(f"### [{c.chunk_id}] {c.heading_path}{page_tag}\n{c.content}")
                return self._ok(req_id, "\n\n".join(parts), {"chunks": chunk_dicts})

            if tname == "docs_delete":
                doc_path = str(args.get("doc_path", "")).strip()
                if not doc_path:
                    return self._err(req_id, "Missing required argument 'doc_path'.")
                deleted = self.store.delete_document(doc_path)
                docs = self._documents_payload()
                if not deleted:
                    return self._err(req_id, f"Document not found: {doc_path}")
                return self._ok(req_id, f"Deleted indexed document '{doc_path}'.", {"deleted": True, "documents": docs})

            return self._err(req_id, f"Unknown tool: {tname}")
        except Exception as exc:
            return self._err(req_id, str(exc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stratum-rag-mcp",
        description="Standalone Single-Writer Hybrid RAG MCP Server (stdio JSON-RPC 2.0)",
    )
    parser.add_argument("--cwd", default=".", help="Workspace root directory")
    parser.add_argument("--db", default=None, help="Optional SQLite DB path (default: <cwd>/.stratum/knowledge.sqlite)")
    parser.add_argument("--embed-model", default=None, help="Optional OpenAI-compatible embedding model")
    parser.add_argument("--embed-base-url", default=None, help="Optional base URL for /v1/embeddings")
    parser.add_argument("--embed-dim", type=int, default=None, help="Optional embedding output dimension")
    args = parser.parse_args(argv)

    embedder = (
        OpenAICompatEmbedder(
            model=args.embed_model,
            base_url=args.embed_base_url,
            dimensions=args.embed_dim,
        )
        if args.embed_model
        else None
    )
    server = RagMCPServer(args.cwd, db_path=args.db, embedder=embedder)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            resp = server.handle_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
