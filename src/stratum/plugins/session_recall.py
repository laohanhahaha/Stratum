"""Reusable SessionRecall capability plugin for verbatim history & compacted-turn retrieval."""

from __future__ import annotations

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.tools.session_recall import SessionRecallTool

from .base import BasePlugin, PluginAssemblyContext


class SessionRecallPlugin(BasePlugin):
    """Installs SessionRecallTool bound to the active SessionManager."""

    name = "session_recall"

    def __init__(self, *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.add_tool(SessionRecallTool(ctx.session), owner=self.owner)
