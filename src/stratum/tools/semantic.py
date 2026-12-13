"""Semantic code-intelligence tools backed by Tree-sitter AST and PageRank RepoMap."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.codeintel.repo_map import build_repo_map, find_symbol_references, get_symbol_outline

from .base import resolve_path, truncate_output


class RepoMapTool:
    name = "repo_map"
    side_effect = "read_only"
    description = (
        "Generate a compact PageRank-ranked repository symbol map within a token budget. "
        "Optionally pass focus_files to prioritize related modules."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "max_tokens": {
                "type": "integer",
                "minimum": 200,
                "maximum": 8000,
                "description": "Token budget for the rendered repository map (default 1500).",
            },
            "focus_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional relative file paths to boost in Personalized PageRank.",
            },
            "query_hints": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional symbol/module keywords to prioritize when scanning large repositories.",
            },
        },
    }

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        max_tokens = int(args.get("max_tokens") or 1500)
        raw_focus = args.get("focus_files")
        focus_files = [str(p) for p in raw_focus] if isinstance(raw_focus, list) else []
        raw_hints = args.get("query_hints")
        query_hints = [str(h) for h in raw_hints] if isinstance(raw_hints, list) else []
        res = build_repo_map(
            self.cwd,
            max_tokens=max_tokens,
            focus_files=focus_files,
            query_hints=query_hints,
        )
        return AgentToolResult.text(
            res.text,
            details={
                "op": "repo_map",
                "files_indexed": res.files_indexed,
                "files_included": res.files_included,
                "estimated_tokens": res.estimated_tokens,
            },
        )


class SymbolOutlineTool:
    name = "symbol_outline"
    side_effect = "read_only"
    description = (
        "List classes, interfaces, structs, traits, functions, and methods with line ranges "
        "in a supported source file (Python, TypeScript/JavaScript, Go, Rust, Java, C/C++)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative or absolute path to a supported source file."},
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
        abs_path, rel_path = resolve_path(self.cwd, raw_path)
        if not abs_path.exists():
            return AgentToolResult.text(f"File not found: {rel_path}", is_error=True)

        symbols = get_symbol_outline(self.cwd, rel_path)
        if not symbols:
            return AgentToolResult.text(f"No symbols found in {rel_path}.")
        lines = [f"# Symbol outline: {rel_path}"]
        for sym in symbols:
            indent = "  " if sym.kind == "method" else ""
            lines.append(f"{indent}L{sym.start_line}-L{sym.end_line} [{sym.kind}] {sym.signature}")
        return AgentToolResult.text(
            "\n".join(lines),
            details={"op": "symbol_outline", "path": rel_path, "symbol_count": len(symbols)},
        )


class FindReferencesTool:
    name = "find_references"
    side_effect = "read_only"
    description = (
        "Find definitions and cross-file references for a symbol name across the repository "
        "(Python, TypeScript/JavaScript, Go, Rust, Java, C/C++)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Class, function, or method name to locate."},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "description": "Maximum number of references to return (default 50).",
            },
        },
        "required": ["symbol"],
    }

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        symbol = str(args.get("symbol", "")).strip()
        if not symbol:
            return AgentToolResult.text("Missing required argument 'symbol'.", is_error=True)
        max_results = int(args.get("max_results") or 50)
        defs, refs = find_symbol_references(self.cwd, symbol, max_results=max_results)
        if not defs and not refs:
            return AgentToolResult.text(f"No definitions or references found for symbol '{symbol}'.")

        lines: list[str] = []
        if defs:
            lines.append("## Definitions")
            for d in defs:
                lines.append(f"- {d.path}:L{d.start_line}-L{d.end_line} ({d.kind}) `{d.signature}`")
        if refs:
            lines.append("## References")
            for r in refs:
                lines.append(f"- {r.path}:L{r.line}")
        output, _ = truncate_output("\n".join(lines))
        return AgentToolResult.text(
            output,
            details={"op": "find_references", "symbol": symbol, "defs": len(defs), "refs": len(refs)},
        )
