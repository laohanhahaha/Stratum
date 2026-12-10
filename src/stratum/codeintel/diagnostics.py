"""Post-edit incremental diagnostics (multi-language Tree-sitter syntax + Python ruff)."""

from __future__ import annotations

import asyncio
import difflib
import json
import shutil
import sys
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from .ast_parser import check_syntax_errors, detect_language


def compute_changed_lines(
    original: str,
    updated: str,
    *,
    context_margin: int = 1,
) -> set[int]:
    """
    Return 1-indexed line numbers in `updated` touched by replace/insert hunks relative to
    `original` (expanded by `context_margin` lines to catch adjacent import/indent errors).
    """
    orig_lines = original.splitlines()
    new_lines = updated.splitlines()
    max_line = len(new_lines)
    if max_line == 0:
        return set()

    changed: set[int] = set()
    sm = difflib.SequenceMatcher(a=orig_lines, b=new_lines)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        start = max(1, j1 + 1 - context_margin)
        end = min(max_line, max(j2, j1 + 1) + context_margin)
        changed.update(range(start, end + 1))
    return changed


@dataclass(frozen=True, slots=True)
class DiagnosticItem:
    path: str
    line: int
    col: int
    code: str
    message: str
    source: str


def _find_ruff_binary() -> str | None:
    exe_dir = Path(sys.executable).parent
    for name in ("ruff.exe", "ruff"):
        candidate = exe_dir / name
        if candidate.exists():
            return str(candidate)
    return shutil.which("ruff")


async def run_post_edit_diagnostics(
    cwd: Path,
    abs_path: Path,
    rel_path: str,
    *,
    changed_lines: AbstractSet[int] | None = None,
) -> list[DiagnosticItem]:
    """
    Run fast syntax and static lint checks on an edited source file (multi-language).
    Syntax errors are ALWAYS reported; when `changed_lines` is provided (diff-scoped mode),
    ruff lint findings are filtered to lines touched by the edit so pre-existing legacy debt
    never distracts the agent.
    """
    if not abs_path.exists():
        return []

    lang = detect_language(abs_path)
    if lang is None:
        return []

    try:
        source = abs_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []

    # Non-Python languages: zero-latency Tree-sitter syntax error check
    if lang != "python":
        ts_errors = check_syntax_errors(source, rel_path, language=lang)
        return [
            DiagnosticItem(
                path=rel_path,
                line=line,
                col=col,
                code="SYNTAX",
                message=msg,
                source=f"tree-sitter-{lang}",
            )
            for line, col, msg in ts_errors
        ]

    diagnostics: list[DiagnosticItem] = []

    # 1. Zero-latency Python syntax check
    try:
        compile(source, rel_path, "exec")
    except SyntaxError as exc:
        diagnostics.append(
            DiagnosticItem(
                path=rel_path,
                line=int(exc.lineno or 1),
                col=int(exc.offset or 1),
                code="SYNTAX",
                message=str(exc.msg),
                source="python",
            )
        )
        return diagnostics

    # 2. Fast ruff check if available
    ruff_bin = _find_ruff_binary()
    if ruff_bin is None:
        return diagnostics

    try:
        proc = await asyncio.create_subprocess_exec(
            ruff_bin,
            "check",
            "--output-format",
            "json",
            "--no-fix",
            str(abs_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        raw = stdout_b.decode("utf-8", errors="replace").strip()
        if raw:
            items = json.loads(raw)
            if isinstance(items, list):
                for item in items:
                    loc = item.get("location") or {}
                    row = int(loc.get("row", 1))
                    if changed_lines is not None and row not in changed_lines:
                        continue
                    diagnostics.append(
                        DiagnosticItem(
                            path=rel_path,
                            line=row,
                            col=int(loc.get("column", 1)),
                            code=str(item.get("code") or "RUFF"),
                            message=str(item.get("message") or ""),
                            source="ruff",
                        )
                    )
                    if len(diagnostics) >= 15:
                        break
    except Exception:
        pass

    return diagnostics


def format_diagnostics(items: list[DiagnosticItem]) -> str:
    if not items:
        return ""
    lines = ["<diagnostics>"]
    for d in items:
        lines.append(f"{d.path}:{d.line}:{d.col} [{d.source}:{d.code}] {d.message}")
    lines.append("</diagnostics>")
    return "\n".join(lines)
