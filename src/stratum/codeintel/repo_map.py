"""PageRank-ranked repository symbol map with strict token-budget trimming."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from stratum.context.token_counter import estimate_text_tokens

from .ast_parser import (
    SUPPORTED_EXTENSIONS,
    FileParseResult,
    SymbolDef,
    SymbolRef,
    parse_source_file,
)

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".stratum",
    "dist",
    "build",
    "target",
    "vendor",
    "egg-info",
}


@dataclass(frozen=True, slots=True)
class RankedFileEntry:
    path: str
    score: float
    definitions: tuple[SymbolDef, ...]


@dataclass(frozen=True, slots=True)
class RepoMapResult:
    text: str
    estimated_tokens: int
    files_indexed: int
    files_included: int
    ranked_files: tuple[RankedFileEntry, ...]


def scan_source_files(cwd: Path, *, max_files: int = 500) -> list[tuple[Path, str]]:
    """Scan all supported multi-language source files in `cwd`."""
    root = cwd.resolve()
    found: list[tuple[Path, str]] = []
    for dirpath, dirs, filenames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            abs_p = Path(dirpath) / fname
            rel_p = abs_p.relative_to(root).as_posix()
            found.append((abs_p, rel_p))
            if len(found) >= max_files:
                return found
    return found


def scan_python_files(cwd: Path, *, max_files: int = 500) -> list[tuple[Path, str]]:
    """Backward-compatible helper scanning Python files only."""
    return [(abs_p, rel_p) for abs_p, rel_p in scan_source_files(cwd, max_files=max_files) if rel_p.endswith(".py")]


def index_repository(cwd: Path, *, max_files: int = 500) -> dict[str, FileParseResult]:
    results: dict[str, FileParseResult] = {}
    for abs_p, rel_p in scan_source_files(cwd, max_files=max_files):
        parsed = parse_source_file(abs_p, rel_p)
        if parsed is not None:
            results[rel_p] = parsed
    return results


def _personalized_pagerank(
    nodes: list[str],
    edges: dict[str, dict[str, float]],
    *,
    focus_files: set[str],
    damping: float = 0.85,
    iterations: int = 20,
) -> dict[str, float]:
    n = len(nodes)
    if n == 0:
        return {}

    # Personalization vector boosts focus_files (currently read/modified files)
    personalization: dict[str, float] = {}
    focus_present = focus_files.intersection(nodes) if focus_files else set()

    if focus_present:
        base_weight = 1.0 / n
        focus_bonus = 3.0 / len(focus_present)
        raw = {node: base_weight + (focus_bonus if node in focus_present else 0.0) for node in nodes}
        norm = sum(raw.values())
        personalization = {k: v / norm for k, v in raw.items()}
    else:
        personalization = {node: 1.0 / n for node in nodes}

    scores = dict(personalization)
    out_totals = {u: sum(nbrs.values()) for u, nbrs in edges.items()}

    for _ in range(iterations):
        next_scores = {node: (1.0 - damping) * personalization[node] for node in nodes}
        dangling_mass = sum(scores[u] for u in nodes if out_totals.get(u, 0.0) <= 0.0)
        if dangling_mass > 0.0:
            for node in nodes:
                next_scores[node] += damping * dangling_mass * personalization[node]

        for u, nbrs in edges.items():
            total_w = out_totals.get(u, 0.0)
            if total_w <= 0.0:
                continue
            share = damping * scores[u] / total_w
            for v, w in nbrs.items():
                if v in next_scores:
                    next_scores[v] += share * w
        scores = next_scores

    return scores


def build_repo_map(
    cwd: Path,
    *,
    max_tokens: int = 1_500,
    focus_files: Sequence[str] = (),
    max_files: int = 500,
) -> RepoMapResult:
    """
    Build a compact, PageRank-ranked repository symbol map that strictly fits `max_tokens`.
    Cross-file identifier references induce directed dependency edges A -> B, so core
    shared modules rank higher than isolated leaf scripts.
    """
    parsed_files = index_repository(cwd, max_files=max_files)
    if not parsed_files:
        return RepoMapResult(
            text="# Repository Map\n(no supported source files found)",
            estimated_tokens=10,
            files_indexed=0,
            files_included=0,
            ranked_files=(),
        )

    # Map symbol names -> defining files
    symbol_to_files: dict[str, set[str]] = defaultdict(set)
    for rel_path, parsed in parsed_files.items():
        for sym in parsed.definitions:
            if not sym.name.startswith("_"):
                symbol_to_files[sym.name].add(rel_path)

    # Build weighted cross-file reference graph (file A references symbol defined in file B)
    edges: dict[str, dict[str, float]] = {p: defaultdict(float) for p in parsed_files}
    for src_path, parsed in parsed_files.items():
        for ref in parsed.references:
            targets = symbol_to_files.get(ref.name)
            if not targets:
                continue
            # Downweight overly common symbol names defined in many files
            weight = 1.0 / len(targets)
            for dst_path in targets:
                if dst_path != src_path:
                    edges[src_path][dst_path] += weight

    nodes = sorted(parsed_files.keys())
    scores = _personalized_pagerank(nodes, edges, focus_files=set(focus_files))

    ranked = [
        RankedFileEntry(path=p, score=scores.get(p, 0.0), definitions=parsed_files[p].definitions)
        for p in sorted(nodes, key=lambda p: (-scores.get(p, 0.0), p))
    ]

    header = "# Repository Map (ranked by cross-file symbol PageRank)"
    sections: list[str] = [header]
    used_tokens = estimate_text_tokens(header)
    files_included = 0

    for item in ranked:
        if not item.definitions:
            continue
        lines = [f"\n## {item.path}"]
        for sym in item.definitions:
            indent = "  " if sym.kind == "method" else ""
            lines.append(f"{indent}L{sym.start_line}: {sym.signature}")
        block = "\n".join(lines)
        block_tokens = estimate_text_tokens(block)

        if used_tokens + block_tokens <= max_tokens:
            sections.append(block)
            used_tokens += block_tokens
            files_included += 1
            continue

        # Try top-level definitions only (omit methods) if full file block exceeds remaining budget
        top_lines = [f"\n## {item.path}"]
        for sym in item.definitions:
            if sym.kind != "method":
                top_lines.append(f"L{sym.start_line}: {sym.signature}")
        if len(top_lines) > 1:
            compact_block = "\n".join(top_lines)
            compact_tokens = estimate_text_tokens(compact_block)
            if used_tokens + compact_tokens <= max_tokens:
                sections.append(compact_block)
                used_tokens += compact_tokens
                files_included += 1

    text = "\n".join(sections)
    return RepoMapResult(
        text=text,
        estimated_tokens=estimate_text_tokens(text),
        files_indexed=len(parsed_files),
        files_included=files_included,
        ranked_files=tuple(ranked),
    )


def get_symbol_outline(cwd: Path, rel_path: str) -> list[SymbolDef]:
    abs_path = (cwd / rel_path).resolve()
    parsed = parse_source_file(abs_path, rel_path)
    if parsed is None:
        return []
    return list(parsed.definitions)


def find_symbol_references(
    cwd: Path,
    symbol_name: str,
    *,
    max_results: int = 50,
) -> tuple[list[SymbolDef], list[SymbolRef]]:
    """Find all definitions and cross-file references for a symbol name across the repo."""
    parsed_files = index_repository(cwd)
    defs: list[SymbolDef] = []
    refs: list[SymbolRef] = []
    for parsed in parsed_files.values():
        for sym in parsed.definitions:
            if sym.name == symbol_name or sym.qualname == symbol_name:
                defs.append(sym)
        for ref in parsed.references:
            if ref.name == symbol_name and len(refs) < max_results:
                refs.append(ref)
    return defs, refs
