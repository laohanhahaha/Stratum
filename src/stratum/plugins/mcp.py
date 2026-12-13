"""Reusable MCP tool capability plugin registered under the dedicated 'mcp' resource owner."""

from __future__ import annotations

from collections.abc import Sequence

from stratum.agent.types import AgentTool

from .base import BasePlugin, PluginAssemblyContext


class MCPPlugin(BasePlugin):
    """Registers MCP server tools under the dedicated `'mcp'` owner for safe live refresh."""

    name = "mcp"

    def __init__(self, tools: Sequence[AgentTool], *, owner: str = "mcp") -> None:
        self.tools = tuple(tools)
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        if self.tools:
            ctx.add_tools(self.tools, owner=self.owner)
