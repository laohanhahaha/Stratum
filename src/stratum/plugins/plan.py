"""Optional structured planning for any profile."""

from __future__ import annotations

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.tools.plan import PlanTracker, UpdatePlanTool

from .base import BasePlugin, PluginAssemblyContext


class PlanPlugin(BasePlugin):
    """Installs PlanTracker, UpdatePlanTool, and branch/rollback restoration."""

    name = "plan"

    def __init__(
        self,
        tracker: PlanTracker | None = None,
        *,
        owner: str = DEFAULT_RESOURCE_OWNER,
    ) -> None:
        self.tracker = tracker
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        tracker = self.tracker or PlanTracker()
        ctx.plan_tracker = tracker
        ctx.add_tool(UpdatePlanTool(tracker), owner=self.owner)
        ctx.add_hook(tracker.create_hook())
