"""Built-in grep tool (uses ripgrep when installed, falls back to pure-Python regex scan)."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult

from .base import resolve_path, truncate_output

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build"}


class GrepTool:
    name = "grep"
    side_effect = "read_only"
    description = "Search file contents by regex pattern. Returns file:line:text matches."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression pattern to search for."},
            "path": {"type": "string", "description": "Directory or file to search (default workspace root)."},
            "glob": {"type": "string", "description": "Optional filename glob filter, e.g. '*.py'."},
            "max_matches": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum number of matching lines to return (default 100).",
            },
        },
        "required": ["pattern"],
    }

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        pattern = str(args.get("pattern", ""))
        if not pattern:
            return AgentToolResult.text("Missing required argument 'pattern'.", is_error=True)

        raw_path = str(args.get("path") or ".")
        glob_filter = args.get("glob")
        max_matches = max(1, int(args.get("max_matches") or 100))

        target_path, rel_display = resolve_path(self.cwd, raw_path)
        if not target_path.exists():
            return AgentToolResult.text(f"Search path not found: {rel_display}", is_error=True)

        rg_bin = shutil.which("rg")
        if rg_bin is not None:
            return await self._run_rg(rg_bin, pattern, target_path, glob_filter, max_matches)
        return self._run_python_grep(pattern, target_path, glob_filter, max_matches)

    async def _run_rg(
        self,
        rg_bin: str,
        pattern: str,
        target_path: Path,
        glob_filter: Any,
        max_matches: int,
    ) -> AgentToolResult:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color=never"]
        if isinstance(glob_filter, str) and glob_filter:
            cmd.extend(["--glob", glob_filter])
        cmd.extend([pattern, str(target_path)])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.cwd),
        )
        stdout_b, stderr_b = await proc.communicate()
        if proc.returncode not in (0, 1):
            err = stderr_b.decode("utf-8", errors="replace").strip()
            return AgentToolResult.text(f"grep failed: {err}", is_error=True)

        lines = stdout_b.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        clipped = lines[:max_matches]
        if not clipped:
            return AgentToolResult.text("No matches found.", details={"op": "grep", "matches": 0})

        body = "\n".join(clipped)
        if total > max_matches:
            body += f"\n... ({total - max_matches} more matches omitted)"
        output, _ = truncate_output(body)
        return AgentToolResult.text(output, details={"op": "grep", "matches": total})

    def _run_python_grep(
        self,
        pattern: str,
        target_path: Path,
        glob_filter: Any,
        max_matches: int,
    ) -> AgentToolResult:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return AgentToolResult.text(f"Invalid regex pattern: {exc}", is_error=True)

        matches: list[str] = []
        total_found = 0

        files: list[Path] = []
        if target_path.is_file():
            files.append(target_path)
        else:
            for root, dirs, filenames in os.walk(target_path):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for fname in sorted(filenames):
                    if isinstance(glob_filter, str) and glob_filter and not fnmatch.fnmatch(fname, glob_filter):
                        continue
                    files.append(Path(root) / fname)

        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            try:
                rel = file_path.relative_to(self.cwd).as_posix()
            except ValueError:
                rel = file_path.as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    total_found += 1
                    if len(matches) < max_matches:
                        matches.append(f"{rel}:{lineno}:{line}")

        if not matches:
            return AgentToolResult.text("No matches found.", details={"op": "grep", "matches": 0})

        body = "\n".join(matches)
        if total_found > max_matches:
            body += f"\n... ({total_found - max_matches} more matches omitted)"
        output, _ = truncate_output(body)
        return AgentToolResult.text(output, details={"op": "grep", "matches": total_found})
