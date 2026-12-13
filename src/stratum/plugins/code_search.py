"""Code search & Tree-sitter semantic intelligence capability plugin."""

from __future__ import annotations

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.tools.grep import GrepTool
from stratum.tools.semantic import FindReferencesTool, RepoMapTool, SymbolOutlineTool

from .base import BasePlugin, PluginAssemblyContext


class CodeSearchPlugin(BasePlugin):
    """Installs GrepTool and optional Tree-sitter semantic navigation tools."""

    name = "code_search"

    def __init__(
        self,
        *,
        include_semantic: bool = True,
        owner: str = DEFAULT_RESOURCE_OWNER,
    ) -> None:
        self.include_semantic = include_semantic
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        root = ctx.cwd.resolve()
        ctx.add_tool(GrepTool(root), owner=self.owner)
        if self.include_semantic:
            ctx.add_tools(
                [
                    RepoMapTool(root),
                    SymbolOutlineTool(root),
                    FindReferencesTool(root),
                ],
                owner=self.owner,
            )
