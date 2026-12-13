"""Built-in shell command execution tool backed by pluggable SandboxBackend."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.policy.sandbox import LocalRestrictedSandbox, SandboxBackend

from .base import truncate_output


class BashTool:
    name = "bash"
    side_effect = "external"
    description = (
        "Execute a non-interactive shell command inside the configured sandbox (workspace directory) "
        "and return exit code, stdout, and stderr. Do not pipe into interactive pagers like 'more' or 'less'; "
        "output is truncated automatically."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to run."},
            "timeout_seconds": {
                "type": "number",
                "minimum": 1,
                "maximum": 300,
                "description": "Timeout in seconds (default 30).",
            },
        },
        "required": ["command"],
    }

    def __init__(
        self,
        cwd: Path,
        *,
        default_timeout: float = 30.0,
        sandbox: SandboxBackend | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.default_timeout = default_timeout
        self.sandbox: SandboxBackend = sandbox or LocalRestrictedSandbox(self.cwd)

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        command = str(args.get("command", "")).strip()
        if not command:
            return AgentToolResult.text("Missing required argument 'command'.", is_error=True)

        timeout = float(args.get("timeout_seconds") or self.default_timeout)
        res = await self.sandbox.execute(command, timeout=timeout, cancel_event=cancel_event)

        if res.cancelled:
            return AgentToolResult.text(
                f"Command cancelled: {command}",
                is_error=True,
                details={
                    "op": "bash",
                    "command": command,
                    "cancelled": True,
                    "sandbox": res.backend,
                    "isolated": res.isolated,
                },
            )
        if res.timed_out:
            return AgentToolResult.text(
                f"Command timed out after {timeout:.1f}s: {command}",
                is_error=True,
                details={
                    "op": "bash",
                    "command": command,
                    "timed_out": True,
                    "sandbox": res.backend,
                    "isolated": res.isolated,
                },
            )

        parts: list[str] = [f"exit_code: {res.exit_code}"]
        if res.stdout.strip():
            parts.append(f"stdout:\n{res.stdout.rstrip()}")
        if res.stderr.strip():
            parts.append(f"stderr:\n{res.stderr.rstrip()}")

        output, truncated = truncate_output("\n\n".join(parts))
        return AgentToolResult.text(
            output,
            is_error=(res.exit_code != 0),
            details={
                "op": "bash",
                "command": command,
                "exit_code": res.exit_code,
                "truncated": truncated,
                "sandbox": res.backend,
                "isolated": res.isolated,
            },
        )
