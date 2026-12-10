"""Structure-aware chunker for Markdown, plain text, and PDF technical manuals/datasheets."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from stratum.context.token_counter import estimate_text_tokens

MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
PDF_SECTION_RE = re.compile(r"^(\d+(?:\.\d+){0,3}\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9_]{3,}\s*\([^)]{1,40}\))\s*$")


@dataclass(frozen=True, slots=True)
class DocChunk:
    chunk_id: str
    doc_path: str
    chunk_index: int
    page: int | None
    heading_path: str
    content: str
    token_estimate: int


def _make_chunk_id(doc_path: str, index: int) -> str:
    prefix = hashlib.sha256(doc_path.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}:{index}"


def _split_preserving_blocks(text: str, *, max_chars: int) -> list[str]:
    """
    Split oversized section text into <= max_chars segments while keeping fenced code blocks
    and Markdown table blocks intact whenever possible.
    """
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []

    lines = text.splitlines()
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    in_table = False

    def _flush() -> None:
        if cur:
            block = "\n".join(cur).strip()
            if block:
                blocks.append(block)
            cur.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                _flush()
                in_fence = True
                cur.append(line)
            else:
                cur.append(line)
                in_fence = False
                _flush()
            continue

        if in_fence:
            cur.append(line)
            continue

        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        if is_table_line and not in_table:
            _flush()
            in_table = True
            cur.append(line)
            continue
        if not is_table_line and in_table:
            in_table = False
            _flush()

        if not stripped and not in_table:
            _flush()
            continue
        cur.append(line)

    _flush()

    merged: list[str] = []
    buf = ""
    for blk in blocks:
        if not buf:
            buf = blk
        elif len(buf) + 2 + len(blk) <= max_chars:
            buf = f"{buf}\n\n{blk}"
        else:
            merged.append(buf)
            buf = blk
    if buf:
        merged.append(buf)
    return merged


def chunk_markdown(source: str, doc_path: str, *, max_chars: int = 1_800) -> list[DocChunk]:
    """Split Markdown by heading hierarchy, preserving breadcrumb path and tables."""
    lines = source.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    current_heading = doc_path

    for line in lines:
        m = MD_HEADING_RE.match(line)
        if m is not None:
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading = " > ".join([doc_path, *(h for _, h in heading_stack)])
            current_lines.append(line)
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[DocChunk] = []
    idx = 0
    for heading_path, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        for piece in _split_preserving_blocks(body, max_chars=max_chars):
            chunks.append(
                DocChunk(
                    chunk_id=_make_chunk_id(doc_path, idx),
                    doc_path=doc_path,
                    chunk_index=idx,
                    page=None,
                    heading_path=heading_path,
                    content=piece,
                    token_estimate=estimate_text_tokens(piece),
                )
            )
            idx += 1
    return chunks


def chunk_pdf(abs_path: Path, doc_path: str, *, max_chars: int = 2_000) -> list[DocChunk]:
    """Extract PDF pages with pypdf, preserving page numbers and detected section headings."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF indexing requires optional dependency 'pypdf' (pip install -e '.[rag]').") from exc

    reader = PdfReader(str(abs_path))
    chunks: list[DocChunk] = []
    idx = 0
    last_heading = doc_path

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for line in text.splitlines()[:8]:
            if PDF_SECTION_RE.match(line.strip()):
                last_heading = line.strip()
                break

        heading_path = f"{doc_path} | p.{page_num} | {last_heading}" if last_heading != doc_path else f"{doc_path} | p.{page_num}"
        for piece in _split_preserving_blocks(text, max_chars=max_chars):
            chunks.append(
                DocChunk(
                    chunk_id=_make_chunk_id(doc_path, idx),
                    doc_path=doc_path,
                    chunk_index=idx,
                    page=page_num,
                    heading_path=heading_path,
                    content=piece,
                    token_estimate=estimate_text_tokens(piece),
                )
            )
            idx += 1
    return chunks


def chunk_document(abs_path: Path, doc_path: str, *, max_chars: int = 1_800) -> list[DocChunk]:
    suffix = abs_path.suffix.lower()
    if suffix == ".pdf":
        return chunk_pdf(abs_path, doc_path, max_chars=max_chars)
    text = abs_path.read_text(encoding="utf-8", errors="replace")
    return chunk_markdown(text, doc_path, max_chars=max_chars)
