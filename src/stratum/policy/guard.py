"""Workspace access guard: path confinement, secret-file blocking, Plan Mode, and shell HITL approval."""

from __future__ import annotations

import fnmatch
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from stratum.agent.contracts import ApprovalCallback, ApprovalRequest
from stratum.agent.types import AgentTool, BeforeToolCallResult, is_read_only_tool
from stratum.ai.types import AssistantMessage, ToolCallContent

PolicyDecisionKind = Literal["allow", "confirm", "deny"]

DEFAULT_SECRET_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_ed25519",
    "*credentials*.json",
    "*secret*",
)

DENY_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("destructive recursive delete", re.compile(r"(?i)\brm\s+-[a-z]*r[a-z]*f\b|\brm\s+-[a-z]*f[a-z]*r\b")),
    ("Windows recursive force delete", re.compile(r"(?i)\bdel\s+/[sqf]+|\brd\s+/s\s+/q|\brmdir\s+/s\s+/q")),
    ("disk format or partition command", re.compile(r"(?i)\b(mkfs|format\s+[a-z]:|diskpart)\b")),
    ("destructive git reset/clean/force-push", re.compile(r"(?i)\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f|push\s+.*--force)\b")),
    ("system shutdown/reboot", re.compile(r"(?i)\b(shutdown|reboot|poweroff)\b")),
)

CONFIRM_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("file deletion or move", re.compile(r"(?i)\b(rm|del|rmdir|remove-item|mv|move)\s+")),
    ("network download or remote transfer", re.compile(r"(?i)\b(curl|wget|invoke-webrequest|scp|ssh)\b")),
    ("package installation", re.compile(r"(?i)\b(pip\s+install|npm\s+install|uv\s+add|winget\s+install)\b")),
    ("git state mutation", re.compile(r"(?i)\bgit\s+(commit|push|checkout|switch|rebase|merge)\b")),
)

_FALLBACK_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read", "grep", "glob", "repo_map", "symbol_outline", "find_references", "session_recall", "skill_load", "skill_read_resource"}
)
_FALLBACK_PLAN_BLOCKED_TOOLS: frozenset[str] = frozenset({"write", "edit", "bash"})
_PATH_CHECKED_TOOLS: frozenset[str] = frozenset({"read", "write", "edit", "grep", "symbol_outline"})


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    enabled: bool = True
    allow_outside_workspace: bool = False
    block_secret_files: bool = True
    secret_globs: tuple[str, ...] = DEFAULT_SECRET_GLOBS
    require_shell_confirmation: bool = True
    extra_denied_patterns: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    decision: PolicyDecisionKind
    reason: str = ""


class WorkspacePolicyGuard:
    """Evaluates tool calls for workspace path safety, Plan Mode, and shell risk, with optional HITL approval."""

    def __init__(
        self,
        cwd: Path,
        *,
        config: PolicyConfig | None = None,
        approval_callback: ApprovalCallback | None = None,
        plan_mode: bool = False,
    ) -> None:
        self.cwd = cwd.resolve()
        self.config = config or PolicyConfig()
        self.approval_callback = approval_callback
        self.plan_mode = plan_mode
        self._extra_denied = tuple(re.compile(p) for p in self.config.extra_denied_patterns)

    def _check_path(self, raw_path: str) -> PolicyEvaluation:
        candidate = Path(raw_path)
        abs_path = candidate.resolve() if candidate.is_absolute() else (self.cwd / candidate).resolve()

        if not self.config.allow_outside_workspace:
            try:
                abs_path.relative_to(self.cwd)
            except ValueError:
                return PolicyEvaluation(
                    "deny",
                    f"Path '{raw_path}' escapes workspace root '{self.cwd}'.",
                )

        if self.config.block_secret_files:
            name_lower = abs_path.name.lower()
            for pattern in self.config.secret_globs:
                if fnmatch.fnmatch(name_lower, pattern.lower()):
                    return PolicyEvaluation(
                        "deny",
                        f"Access to sensitive file '{abs_path.name}' is blocked by secret-file policy.",
                    )

        return PolicyEvaluation("allow")

    def _check_shell_command(self, command: str) -> PolicyEvaluation:
        for label, pat in DENY_SHELL_PATTERNS:
            if pat.search(command):
                return PolicyEvaluation("deny", f"Blocked dangerous shell command ({label}): {command!r}")

        for pat in self._extra_denied:
            if pat.search(command):
                return PolicyEvaluation("deny", f"Blocked shell command matching policy rule: {command!r}")

        if self.config.require_shell_confirmation:
            for label, pat in CONFIRM_SHELL_PATTERNS:
                if pat.search(command):
                    return PolicyEvaluation(
                        "confirm",
                        f"Shell command requires approval ({label}): {command!r}",
                    )

        return PolicyEvaluation("allow")

    @staticmethod
    def _is_mutating_role(role: str, role_registry: Any | None) -> bool:
        if role_registry is not None and hasattr(role_registry, "get"):
            spec = role_registry.get(role)
            if spec is not None:
                return bool(getattr(spec, "can_mutate_workspace", True))
        return role == "coder"

    def evaluate(
        self,
        tool_call: ToolCallContent,
        *,
        tool: AgentTool | None = None,
        role_registry: Any | None = None,
    ) -> PolicyEvaluation:
        if not self.config.enabled:
            return PolicyEvaluation("allow")

        if self.plan_mode:
            if tool_call.name == "delegate_task":
                role = str(tool_call.arguments.get("role", ""))
                if self._is_mutating_role(role, role_registry):
                    return PolicyEvaluation(
                        "deny",
                        f"Delegating to mutating '{role}' subagent is blocked in Plan Mode (read-only).",
                    )
            elif tool_call.name == "delegate_parallel":
                raw_tasks = tool_call.arguments.get("tasks")
                if isinstance(raw_tasks, list):
                    for item in raw_tasks:
                        if isinstance(item, dict):
                            role = str(item.get("role", ""))
                            if self._is_mutating_role(role, role_registry):
                                return PolicyEvaluation(
                                    "deny",
                                    f"Delegating to mutating '{role}' subagent is blocked in Plan Mode (read-only).",
                                )
            elif tool_call.name == "update_plan":
                pass
            elif tool is not None:
                if not is_read_only_tool(tool):
                    return PolicyEvaluation(
                        "deny",
                        f"Tool '{tool_call.name}' is blocked in Plan Mode (read-only). "
                        "Inspect state, call update_plan, and wait for user approval to switch to Build Mode.",
                    )
            elif tool_call.name in _FALLBACK_PLAN_BLOCKED_TOOLS:
                return PolicyEvaluation(
                    "deny",
                    f"Tool '{tool_call.name}' is blocked in Plan Mode (read-only). "
                    "Inspect code, call update_plan, and wait for user approval to switch to Build Mode.",
                )

        if tool_call.name in _PATH_CHECKED_TOOLS:
            raw_path = tool_call.arguments.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._check_path(raw_path.strip())
            return PolicyEvaluation("allow")

        if tool_call.name == "bash":
            command = str(tool_call.arguments.get("command", "")).strip()
            if command:
                return self._check_shell_command(command)

        return PolicyEvaluation("allow")

    async def review_interrupted(
        self,
        tool_call: ToolCallContent,
        *,
        tool: AgentTool | None = None,
    ) -> BeforeToolCallResult | None:
        if tool is not None:
            if is_read_only_tool(tool):
                return None
        elif tool_call.name in _FALLBACK_READ_ONLY_TOOLS:
            return None
        if self.evaluate(tool_call, tool=tool).decision != "allow":
            return None
        return await self._confirm(
            tool_call,
            "Previous operation interrupted. Verify its effects before approving another call.",
        )

    async def before_tool_call(
        self,
        _assistant_message: AssistantMessage,
        tool_call: ToolCallContent,
        *,
        tool: AgentTool | None = None,
        role_registry: Any | None = None,
    ) -> BeforeToolCallResult | None:
        ev = self.evaluate(tool_call, tool=tool, role_registry=role_registry)
        if ev.decision == "allow":
            return None
        if ev.decision == "deny":
            return BeforeToolCallResult.deny(ev.reason)

        return await self._confirm(tool_call, ev.reason)

    async def _confirm(self, tool_call: ToolCallContent, reason: str) -> BeforeToolCallResult | None:
        if self.approval_callback is None:
            return BeforeToolCallResult.require_approval(
                f"{reason} (no approval handler configured)"
            )

        req = ApprovalRequest(
            tool_name=tool_call.name,
            arguments=dict(tool_call.arguments),
            reason=reason,
        )
        approved = self.approval_callback(req)
        if inspect.isawaitable(approved):
            approved = await approved
        if approved:
            return None
        return BeforeToolCallResult.deny(f"User denied tool call: {reason}")
