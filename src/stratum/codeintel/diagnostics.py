"""Post-edit incremental diagnostics (multi-language Tree-sitter syntax + Python ruff)."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .ast_parser import check_syntax_errors, detect_language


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


async def run_post_edit_diagnostics(cwd: Path, abs_path: Path, rel_path: str) -> list[DiagnosticItem]:
    """Run fast syntax and static lint checks on an edited source file (multi-language)."""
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
                for item in items[:15]:
                    loc = item.get("location") or {}
                    diagnostics.append(
                        DiagnosticItem(
                            path=rel_path,
                            line=int(loc.get("row", 1)),
                            col=int(loc.get("column", 1)),
                            code=str(item.get("code") or "RUFF"),
                            message=str(item.get("message") or ""),
                            source="ruff",
                        )
                    )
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
