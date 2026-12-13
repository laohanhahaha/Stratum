"""Built-in exact-match file edit tool with unified diff output."""

from __future__ import annotations

import asyncio
import difflib
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.codeintel.diagnostics import (
    compute_changed_lines,
    format_diagnostics,
    run_post_edit_diagnostics,
)

from .base import resolve_path, sha256_text, truncate_output


class EditTool:
    name = "edit"
    side_effect = "mutating"
    description = (
        "Replace an exact text snippet in an existing file. "
        "Fails if old_text is not found or matches multiple locations unless replace_all is true."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative or absolute path to the file."},
            "old_text": {"type": "string", "description": "Exact existing text to replace."},
            "new_text": {"type": "string", "description": "Replacement text."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring a unique match (default false).",
            },
        },
        "required": ["path", "old_text", "new_text"],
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
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not old_text:
            return AgentToolResult.text("Argument 'old_text' must be a non-empty string.", is_error=True)
        if not isinstance(new_text, str):
            return AgentToolResult.text("Argument 'new_text' must be a string.", is_error=True)
        replace_all = bool(args.get("replace_all", False))

        abs_path, rel_path = resolve_path(self.cwd, raw_path)
        if not abs_path.exists():
            return AgentToolResult.text(f"File not found: {rel_path}", is_error=True)

        original = abs_path.read_text(encoding="utf-8")
        occurrences = original.count(old_text)
        if occurrences == 0:
            return AgentToolResult.text(f"old_text not found in {rel_path}.", is_error=True)
        if occurrences > 1 and not replace_all:
            return AgentToolResult.text(
                f"old_text matched {occurrences} locations in {rel_path}; provide more context or set replace_all=true.",
                is_error=True,
            )

        updated = original.replace(old_text, new_text) if replace_all else original.replace(old_text, new_text, 1)
        abs_path.write_text(updated, encoding="utf-8")

        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=2,
            )
        )
        diff_text = "".join(diff_lines)
        body = f"Edited {rel_path} ({occurrences if replace_all else 1} replacement):\n{diff_text}"
        diag_count = 0
        if self.enable_diagnostics:
            changed = compute_changed_lines(original, updated)
            diags = await run_post_edit_diagnostics(
                self.cwd,
                abs_path,
                rel_path,
                changed_lines=changed,
            )
            diag_count = len(diags)
            if diags:
                body = f"{body}\n{format_diagnostics(diags)}"
        output, _ = truncate_output(body)
        return AgentToolResult.text(
            output,
            details={
                "op": "edit",
                "path": rel_path,
                "sha256": sha256_text(updated),
                "replacements": occurrences if replace_all else 1,
                "diff": diff_text,
                "diagnostics_count": diag_count,
                "diagnostics_checked": self.enable_diagnostics,
            },
        )
