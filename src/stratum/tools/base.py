"""Shared utilities for built-in tools (path resolution, hashing, output truncation)."""

from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULT_MAX_OUTPUT_CHARS = 24_000
DEFAULT_MAX_OUTPUT_LINES = 400


def resolve_path(cwd: Path, raw_path: str) -> tuple[Path, str]:
    """Resolve raw_path against workspace cwd and return (absolute_path, normalized_display_path)."""
    candidate = Path(raw_path)
    abs_path = candidate.resolve() if candidate.is_absolute() else (cwd / candidate).resolve()
    try:
        rel = abs_path.relative_to(cwd.resolve()).as_posix()
    except ValueError:
        rel = abs_path.as_posix()
    return abs_path, rel


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def truncate_output(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    max_lines: int = DEFAULT_MAX_OUTPUT_LINES,
) -> tuple[str, bool]:
    """Truncate overly long tool output while preserving both head and tail context."""
    lines = text.splitlines()
    truncated = False

    if len(lines) > max_lines:
        head = max_lines // 2
        tail = max_lines - head
        omitted = len(lines) - max_lines
        lines = [*lines[:head], f"... ({omitted} lines truncated) ...", *lines[-tail:]]
        text = "\n".join(lines)
        truncated = True

    if len(text) > max_chars:
        head_c = max_chars // 2
        tail_c = max_chars - head_c
        omitted_c = len(text) - max_chars
        text = f"{text[:head_c]}\n... ({omitted_c} chars truncated) ...\n{text[-tail_c:]}"
        truncated = True

    return text, truncated
