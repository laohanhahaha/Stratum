"""Workspace access policy plugin (path confinement, secret blocking, Plan Mode, shell HITL)."""

from __future__ import annotations

from stratum.agent.hooks import PolicyHook
from stratum.policy.guard import WorkspacePolicyGuard

from .base import BasePlugin, PluginAssemblyContext


class WorkspaceAccessPlugin(BasePlugin):
    """Attaches a WorkspacePolicyGuard and PolicyHook to the assembled AgentSession."""

    name = "workspace_access"

    def __init__(self, guard: WorkspacePolicyGuard) -> None:
        self.guard = guard

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.policy_guard = self.guard
        ctx.add_hook(PolicyHook(self.guard), skip_if_present=True)
