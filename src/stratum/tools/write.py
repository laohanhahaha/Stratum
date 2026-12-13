"""Built-in file write tool."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.codeintel.diagnostics import (
    compute_changed_lines,
    format_diagnostics,
    run_post_edit_diagnostics,
)

from .base import resolve_path, sha256_text


class WriteTool:
    name = "write"
    side_effect = "mutating"
    description = "Create or overwrite a UTF-8 file with full content. Automatically creates parent directories."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative or absolute path to write."},
            "content": {"type": "string", "description": "Complete text content to write to the file."},
        },
        "required": ["path", "content"],
    }

    def __init__(self, cwd: Path, *, enable_diagnostics: bool = True) -> None:
        self.cwd = cwd.resolve()
        self.enable_diagnostics = enable_diagnostics

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        raw_path = str(args.get("path", "")).strip()
        if not raw_path:
            return AgentToolResult.text("Missing required argument 'path'.", is_error=True)
        if "content" not in args:
            return AgentToolResult.text("Missing required argument 'content'.", is_error=True)

        content = str(args["content"])
        abs_path, rel_path = resolve_path(self.cwd, raw_path)
        original: str | None = None
        if abs_path.exists():
            try:
                original = abs_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                original = None
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content, encoding="utf-8")

        line_count = len(content.splitlines())
        byte_count = len(content.encode("utf-8"))
        summary = f"Wrote {rel_path} ({line_count} lines, {byte_count} bytes)."
        diag_count = 0
        if self.enable_diagnostics:
            changed = compute_changed_lines(original, content) if original is not None else None
            diags = await run_post_edit_diagnostics(
                self.cwd,
                abs_path,
                rel_path,
                changed_lines=changed,
            )
            diag_count = len(diags)
            if diags:
                summary = f"{summary}\n\n{format_diagnostics(diags)}"
        return AgentToolResult.text(
            summary,
            details={
                "op": "write",
                "path": rel_path,
                "sha256": sha256_text(content),
                "lines": line_count,
                "bytes": byte_count,
                "diagnostics_count": diag_count,
                "diagnostics_checked": self.enable_diagnostics,
            },
        )
