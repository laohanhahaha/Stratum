"""Progressive Skills catalog contributor & plugin (reusable across all domains)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.context.policies import BaseContextContributor
from stratum.session.store import SessionManager
from stratum.skills.loader import SkillRegistry
from stratum.tools.skills import SkillLoadTool, SkillReadResourceTool

from .base import BasePlugin, PluginAssemblyContext


class SkillCatalogContributor(BaseContextContributor):
    """Freezes L1 skill metadata in Zone B and reports discovered skill count."""

    name = "skill_catalog"

    def __init__(self, skill_registry: SkillRegistry) -> None:
        self.skill_registry = skill_registry
        self._frozen_catalog = skill_registry.render_catalog()

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        del session, query_hints
        if force_refresh:
            self._frozen_catalog = self.skill_registry.render_catalog()
        return [self._frozen_catalog] if self._frozen_catalog else []

    def refresh(self, session: SessionManager) -> None:
        del session
        self._frozen_catalog = self.skill_registry.render_catalog()

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        del session
        return {"skills_discovered": len(self.skill_registry)}


class SkillsPlugin(BasePlugin):
    """Installs progressive L1 Zone B skill catalog and L2/L3 skill loading tools."""

    name = "skills"

    def __init__(
        self,
        skill_registry: SkillRegistry,
        *,
        owner: str = DEFAULT_RESOURCE_OWNER,
    ) -> None:
        self.skill_registry = skill_registry
        self.owner = owner

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.skill_registry = self.skill_registry
        ctx.add_context_contributor(SkillCatalogContributor(self.skill_registry), replace=True)
        if len(self.skill_registry) > 0:
            ctx.add_tools(
                [SkillLoadTool(self.skill_registry), SkillReadResourceTool(self.skill_registry)],
                owner=self.owner,
            )
