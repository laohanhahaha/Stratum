"""Shell execution capability plugin backed by pluggable SandboxBackend."""

from __future__ import annotations

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.policy.sandbox import SandboxBackend
from stratum.tools.bash import BashTool

from .base import BasePlugin, PluginAssemblyContext


class ShellPlugin(BasePlugin):
    """Installs BashTool bound to the session workspace and optional SandboxBackend."""

    name = "shell"

    def __init__(
        self,
        *,
        sandbox: SandboxBackend | None = None,
        owner: str = DEFAULT_RESOURCE_OWNER,
    ) -> None:
        self.sandbox = sandbox
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.add_tool(BashTool(ctx.cwd.resolve(), sandbox=self.sandbox), owner=self.owner)
