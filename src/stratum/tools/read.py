"""Built-in file read tool with line numbers and content-hash metadata for stale-read tracking."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult

from .base import resolve_path, sha256_text, truncate_output


class ReadTool:
    name = "read"
    side_effect = "read_only"
    description = "Read UTF-8 text from a file with 1-based line numbers. Supports optional offset and limit."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative or absolute path to the file."},
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based start line number (default 1).",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum number of lines to read (default 250).",
            },
        },
        "required": ["path"],
    }

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        raw_path = str(args.get("path", "")).strip()
        if not raw_path:
            return AgentToolResult.text("Missing required argument 'path'.", is_error=True)

        offset = max(1, int(args.get("offset") or 1))
        limit = max(1, int(args.get("limit") or 250))

        abs_path, rel_path = resolve_path(self.cwd, raw_path)
        if not abs_path.exists():
            return AgentToolResult.text(f"File not found: {rel_path}", is_error=True)
        if abs_path.is_dir():
            return AgentToolResult.text(f"Path is a directory, not a file: {rel_path}", is_error=True)

        try:
            content = abs_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return AgentToolResult.text(f"Cannot read binary or non-UTF-8 file: {rel_path}", is_error=True)

        all_lines = content.splitlines()
        total_lines = len(all_lines)
        start_idx = offset - 1
        end_idx = min(total_lines, start_idx + limit)
        slice_lines = all_lines[start_idx:end_idx]

        formatted = "\n".join(f"{start_idx + i + 1}: {line}" for i, line in enumerate(slice_lines))
        header = f"# {rel_path} (lines {offset}-{max(offset, end_idx)} of {total_lines})"
        if end_idx < total_lines:
            footer = f"\n... ({total_lines - end_idx} more lines; use offset={end_idx + 1} to continue)"
        else:
            footer = ""

        output, truncated = truncate_output(f"{header}\n{formatted}{footer}")
        return AgentToolResult.text(
            output,
            details={
                "op": "read",
                "path": rel_path,
                "sha256": sha256_text(content),
                "total_lines": total_lines,
                "offset": offset,
                "end_line": end_idx,
                "truncated": truncated,
            },
        )
