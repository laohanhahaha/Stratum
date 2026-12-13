"""Coding-domain post-edit diff-scoped diagnostics hook and plugin."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from stratum.agent.hooks import BaseHarnessHook, HarnessHook
from stratum.agent.types import AfterToolCallResult, AgentToolResult
from stratum.ai.types import AssistantMessage, TextContent, ToolCallContent
from stratum.codeintel.diagnostics import (
    compute_changed_lines,
    format_diagnostics,
    run_post_edit_diagnostics,
)

from .base import BasePlugin, PluginAssemblyContext


class DiffDiagnosticsHook(BaseHarnessHook):
    """
    Decoupled post-edit verifier: snapshots file contents before `edit`/`write` and appends
    diff-scoped syntax + lint diagnostics in `after_tool` (skips if tool already ran diagnostics).
    """

    name = "diff_diagnostics"
    priority = 50

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._pre_edit_text: dict[str, str | None] = {}

    def _resolve(self, raw_path: str) -> tuple[Path, str]:
        p = Path(raw_path)
        abs_path = p.resolve() if p.is_absolute() else (self.cwd / p).resolve()
        try:
            rel_path = abs_path.relative_to(self.cwd).as_posix()
        except ValueError:
            rel_path = abs_path.as_posix()
        return abs_path, rel_path

    async def on_tool_allowed(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> Callable[[], None] | None:
        del assistant_msg
        if tool_call.name not in ("edit", "write"):
            return None
        raw_path = tool_call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        abs_path, _ = self._resolve(raw_path.strip())
        original: str | None = None
        if abs_path.exists():
            try:
                original = abs_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                original = None
        self._pre_edit_text[tool_call.id] = original

        def discard() -> None:
            self._pre_edit_text.pop(tool_call.id, None)

        return discard

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        del assistant_msg
        original = self._pre_edit_text.pop(tool_call.id, None)
        if result.is_error or tool_call.name not in ("edit", "write"):
            return None
        if result.details.get("diagnostics_checked"):
            return None
        raw_path = tool_call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        abs_path, rel_path = self._resolve(raw_path.strip())
        if not abs_path.exists():
            return None
        try:
            updated = abs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        changed = compute_changed_lines(original, updated) if original is not None else None
        diags = await run_post_edit_diagnostics(
            self.cwd,
            abs_path,
            rel_path,
            changed_lines=changed,
        )
        new_details = dict(result.details)
        new_details["diagnostics_count"] = len(diags)
        new_details["diagnostics_checked"] = True
        if not diags:
            return AfterToolCallResult(details=new_details)
        base_text = "\n".join(c.text for c in result.content)
        sep = "\n\n" if tool_call.name == "write" else "\n"
        return AfterToolCallResult(
            content=(TextContent(text=f"{base_text}{sep}{format_diagnostics(diags)}"),),
            details=new_details,
        )


class DiffDiagnosticsPlugin(BasePlugin):
    """Installs per-session `DiffDiagnosticsHook` on both parent and mutating subagent roles."""

    name = "diff_diagnostics"

    def install(self, ctx: PluginAssemblyContext) -> None:
        root = ctx.cwd.resolve()
        ctx.add_hook(DiffDiagnosticsHook(root), skip_if_present=True)

        def _child_builder(spec: Any, _parent_anchor_id: str | None) -> list[HarnessHook]:
            if getattr(spec, "can_mutate_workspace", False):
                return [DiffDiagnosticsHook(root)]
            return []

        ctx.add_child_hook_builder(_child_builder)
