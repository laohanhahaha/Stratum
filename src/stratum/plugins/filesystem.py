"""Reusable file access plugin with optional write capabilities."""

from __future__ import annotations

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.tools.edit import EditTool
from stratum.tools.read import ReadTool
from stratum.tools.write import WriteTool

from .base import BasePlugin, PluginAssemblyContext


class FileSystemPlugin(BasePlugin):
    """Installs workspace file read tools and optionally file mutation tools."""

    name = "filesystem"

    def __init__(
        self,
        *,
        allow_write: bool = True,
        enable_inline_diagnostics: bool = False,
        owner: str = DEFAULT_RESOURCE_OWNER,
    ) -> None:
        self.allow_write = allow_write
        self.enable_inline_diagnostics = enable_inline_diagnostics
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        root = ctx.cwd.resolve()
        ctx.add_tool(ReadTool(root), owner=self.owner)
        if self.allow_write:
            ctx.add_tool(WriteTool(root, enable_diagnostics=self.enable_inline_diagnostics), owner=self.owner)
            ctx.add_tool(EditTool(root, enable_diagnostics=self.enable_inline_diagnostics), owner=self.owner)
