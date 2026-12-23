"""Session-scoped explicit expert lifecycle controller (activate, switch, exit, restore)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from stratum.agent.hooks import BaseHarnessHook
from stratum.agent.runtime import AgentSession
from stratum.plugins.capabilities import (
    CapabilityRegistry,
    LazyCapability,
    LazyMCPServerSpec,
)
from stratum.resources.manager import ResourceManager
from stratum.resources.models import DependencyReport
from stratum.session.entries import ExtensionEntry
from stratum.skills.loader import SkillRegistry
from stratum.text_search import CapabilityMetadata
from stratum.tools.skills import SkillLoadTool, SkillReadResourceTool

from .manager import ExpertManager
from .models import ExpertActivationResult, ExpertManifest

EXPERT_EXTENSION_NAMESPACE = "expert"


def _render_expert_guidance(
    manifest: ExpertManifest,
    instructions_body: str,
    report: DependencyReport,
    *,
    has_discovery: bool = False,
    has_direct_skill_tools: bool = False,
) -> str:
    """Render concise Zone A expert guidance without stuffing Skill bodies or tool schemas."""
    lines: list[str] = [
        f"# Active Expert: {manifest.name} (`{manifest.id}` v{manifest.version})",
        f"Role summary: {manifest.description}",
    ]
    if manifest.deliverables:
        lines.append("Deliverables:")
        for item in manifest.deliverables:
            lines.append(f"- {item}")
    if has_discovery:
        lines.append(
            "Runtime capability access: use `search_capabilities` and `invoke_capability` "
            "(for `skill_load`, `skill_read_resource`, and configured MCP tools)."
        )
    elif has_direct_skill_tools:
        lines.append(
            "Runtime capability access: call `skill_load` and `skill_read_resource` directly "
            "(this session runs in static tool mode without `search_capabilities`)."
        )
    if instructions_body.strip():
        lines.extend(["", instructions_body.strip()])
    unavailable_notes = [
        f"- {w.spec.feature or w.spec.id} ({w.spec.level}): {w.status} — {w.impact}"
        for w in report.warnings
    ]
    if unavailable_notes:
        lines.extend(
            [
                "",
                "Optional/Recommended dependency status (do not escalate permissions or fabricate unavailable integrations):",
                *unavailable_notes,
            ]
        )
    return "\n".join(lines)


class _ExpertStateHook(BaseHarnessHook):
    """Synchronizes active expert guidance and scope after branch switches or rollbacks."""

    name = "expert_state"
    priority = 85

    def __init__(self, controller: ExpertSessionController) -> None:
        self._controller = controller

    def on_state_restored(self, session: AgentSession) -> None:
        del session
        self._controller.sync_from_branch()


class ExpertSessionController:
    """
    Coordinates explicit expert identity switching on a single `AgentSession`:
    - At most one active expert per session; neutral general assistant by default.
    - Pre-switch dependency check: missing `required` dependencies keep previous state intact
      and return an actionable install plan.
    - Never expands host permissions, never spawns subagents, never deletes user history.
    - Records branch-local `ExtensionEntry(namespace='expert')` so reload, branch switching,
      and compaction never reactivate an exited expert or retain its exclusive permissions.
    """

    def __init__(
        self,
        session: AgentSession,
        expert_manager: ExpertManager,
        resource_manager: ResourceManager,
        *,
        capability_registry: CapabilityRegistry | None = None,
        mcp_spec_provider: Callable[[], Sequence[LazyMCPServerSpec]] | None = None,
        allow_runtime_skill_tools: bool = True,
        on_change: Callable[[ExpertManifest | None], None] | None = None,
    ) -> None:
        self.session = session
        self.expert_manager = expert_manager
        self.resource_manager = resource_manager
        router = capability_registry if capability_registry is not None else session.tool_router
        self.capability_registry: CapabilityRegistry | None = (
            router if isinstance(router, CapabilityRegistry) else None
        )
        self._mcp_spec_provider = mcp_spec_provider
        self._allow_runtime_skill_tools = allow_runtime_skill_tools and not resource_manager.policy.is_disabled(
            "plugin", "skills"
        )
        self._on_change = on_change
        self._active_expert: ExpertManifest | None = None
        self._owned_guidance_tags: set[str] = set()
        self._owned_tool_owners: set[str] = set()

        if self.session.hooks.get(_ExpertStateHook.name) is None:
            self.session.add_hook(_ExpertStateHook(self))
        self.sync_from_branch()

    @property
    def active_expert(self) -> ExpertManifest | None:
        return self._active_expert

    def _scope_filter_for(self, manifest: ExpertManifest | None) -> Callable[[str | None, str], bool]:
        active_owner = manifest.owner_tag if manifest is not None else None

        def _allow_scope(scope_tag: str | None, _name: str) -> bool:
            if scope_tag is None:
                return True
            return active_owner is not None and scope_tag == active_owner

        return _allow_scope

    def _apply_scope(self, manifest: ExpertManifest | None) -> None:
        if self.capability_registry is not None:
            self.capability_registry.set_scope_filter(self._scope_filter_for(manifest))

    def _ensure_skill_registry(self) -> SkillRegistry:
        fresh = SkillRegistry.discover(
            self.resource_manager.cwd,
            user_skills_dir=self.resource_manager.user_skills_dir,
        )
        existing = self.session.skill_registry
        if isinstance(existing, SkillRegistry):
            existing.refresh_from(fresh)
            return existing
        self.session.skill_registry = fresh
        return fresh

    def _ensure_deferred_skill_tools(self, skill_reg: SkillRegistry) -> None:
        if self.capability_registry is None or not self._allow_runtime_skill_tools:
            return
        if self.capability_registry.lookup("skill_load") is None and self.session.get_tool("skill_load") is None:
            self.capability_registry.register_lazy(
                LazyCapability(
                    name="skill_load",
                    description=SkillLoadTool.description,
                    parameters=dict(SkillLoadTool.parameters),
                    factory=lambda r=skill_reg: SkillLoadTool(r),
                    kind="plugin",
                    side_effect="read_only",
                    metadata=CapabilityMetadata(
                        name="skill_load",
                        description=SkillLoadTool.description,
                        aliases=("load_skill", "加载技能"),
                        keywords=("skill", "instructions", "workflow", "技能"),
                    ),
                    owner="skills",
                )
            )
        if (
            self.capability_registry.lookup("skill_read_resource") is None
            and self.session.get_tool("skill_read_resource") is None
        ):
            self.capability_registry.register_lazy(
                LazyCapability(
                    name="skill_read_resource",
                    description=SkillReadResourceTool.description,
                    parameters=dict(SkillReadResourceTool.parameters),
                    factory=lambda r=skill_reg: SkillReadResourceTool(r),
                    kind="plugin",
                    side_effect="read_only",
                    metadata=CapabilityMetadata(
                        name="skill_read_resource",
                        description=SkillReadResourceTool.description,
                        aliases=("read_skill_resource", "读取技能资源"),
                        keywords=("skill", "resource", "reference", "模板"),
                    ),
                    owner="skills",
                )
            )

    def _refresh_skills(self, *, mount_static_for_owner: str | None = None) -> None:
        if not self._allow_runtime_skill_tools:
            return
        skill_reg = self._ensure_skill_registry()
        if self.capability_registry is not None:
            self.capability_registry.sync_skills(skill_reg, owner="skills", scope_tag=None)
            self._ensure_deferred_skill_tools(skill_reg)
        elif (
            mount_static_for_owner is not None
            and self._allow_runtime_skill_tools
            and not self.session.is_running
        ):
            to_mount: list[Any] = []
            if self.session.get_tool("skill_load") is None:
                to_mount.append(SkillLoadTool(skill_reg))
            if self.session.get_tool("skill_read_resource") is None:
                to_mount.append(SkillReadResourceTool(skill_reg))
            if to_mount:
                self.session.replace_tools_for_owner(mount_static_for_owner, to_mount)
                self._owned_tool_owners.add(mount_static_for_owner)
        elif (
            self._allow_runtime_skill_tools
            and not self.session.is_running
            and len(skill_reg) > 0
            and self.session.context_engine.get_contributor("skill_catalog") is not None
        ):
            # Static session with SkillsPlugin enabled on an initially empty workspace: mount tools once skills arrive.
            if self.session.get_tool("skill_load") is None:
                self.session.register_tool(SkillLoadTool(skill_reg), owner="skills")
            if self.session.get_tool("skill_read_resource") is None:
                self.session.register_tool(SkillReadResourceTool(skill_reg), owner="skills")
        self.session.refresh_context()

    def _refresh_mcp_specs(self) -> None:
        if self.capability_registry is None or self._mcp_spec_provider is None:
            return
        specs = self._mcp_spec_provider()
        self.capability_registry.sync_lazy_mcp_servers(specs)

    def refresh_runtime_capabilities(self) -> None:
        """Refresh live skill registry and lazy MCP catalog in-place for the current session."""
        mount_owner = (
            self._active_expert.owner_tag
            if self._active_expert is not None
            and any(d.kind == "skill" for d in self._active_expert.dependencies)
            else None
        )
        self._refresh_skills(mount_static_for_owner=mount_owner)
        self._refresh_mcp_specs()

    def _clear_expert_guidance(self) -> None:
        for entry in list(self.session.guidance_entries()):
            if entry.owner.startswith("expert:"):
                self._owned_guidance_tags.add(entry.owner)
        for owner in list(self._owned_guidance_tags):
            self.session.remove_static_guidance_for_owner(owner)
        self._owned_guidance_tags.clear()
        for entry in list(self.session.tool_entries()):
            if entry.owner.startswith("expert:"):
                self._owned_tool_owners.add(entry.owner)
        for owner in list(self._owned_tool_owners):
            self.session.replace_tools_for_owner(owner, ())
        self._owned_tool_owners.clear()

    def _apply_manifest_state(
        self,
        manifest: ExpertManifest,
        instructions_body: str,
        report: DependencyReport,
    ) -> None:
        prev_expert = self._active_expert
        prev_guidance = [
            (e.owner, e.text)
            for e in self.session.guidance_entries()
            if e.owner.startswith("expert:")
        ]
        prev_tools_by_owner: dict[str, list[Any]] = {}
        for entry in self.session.tool_entries():
            if entry.owner.startswith("expert:"):
                prev_tools_by_owner.setdefault(entry.owner, []).append(entry.tool)
        try:
            self._clear_expert_guidance()
            needs_skills = any(dep.kind == "skill" for dep in manifest.dependencies)
            self._refresh_skills(
                mount_static_for_owner=manifest.owner_tag if needs_skills else None
            )
            self._refresh_mcp_specs()
            has_discovery = self.capability_registry is not None
            has_direct_skill_tools = self.session.get_tool("skill_load") is not None
            guidance = _render_expert_guidance(
                manifest,
                instructions_body,
                report,
                has_discovery=has_discovery,
                has_direct_skill_tools=has_direct_skill_tools,
            )
            self.session.append_static_guidance(guidance, owner=manifest.owner_tag)
            self._owned_guidance_tags.add(manifest.owner_tag)
            self._active_expert = manifest
            self._apply_scope(manifest)
            self.session.background_compaction.invalidate()
        except Exception:
            # Atomic rollback on switch failure: preserve prior expert state.
            self._clear_expert_guidance()
            for owner, text in prev_guidance:
                self.session.append_static_guidance(text, owner=owner)
                self._owned_guidance_tags.add(owner)
            for owner, tools in prev_tools_by_owner.items():
                self.session.replace_tools_for_owner(owner, tools)
                self._owned_tool_owners.add(owner)
            self._active_expert = prev_expert
            self._apply_scope(prev_expert)
            raise

    def _readiness(self, manifest: ExpertManifest) -> DependencyReport:
        return self.resource_manager.check_dependencies(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
            skill_load_available=self._allow_runtime_skill_tools or self.session.get_tool("skill_load") is not None,
        )

    def activate(
        self,
        expert_ref: str,
        *,
        include_recommended: bool = True,
        include_optional: bool = False,
    ) -> ExpertActivationResult:
        """
        Explicitly activate or switch to an expert profile by id or unambiguous display name.
        Must only be invoked from trusted host/user entry points while the session is idle.
        """
        if self.session.is_running:
            raise RuntimeError("Cannot switch expert while a prompt or tool call is running.")

        self.expert_manager.refresh()
        manifest, ambiguous = self.expert_manager.resolve_explicit_ref(expert_ref)
        if ambiguous:
            choices = tuple(f"{m.id} ({m.name}, {m.source_scope} v{m.version})" for m in ambiguous)
            return ExpertActivationResult(
                ok=False,
                active_expert=self._active_expert,
                message=(
                    f"Ambiguous expert name '{expert_ref}'. Specify an explicit ID: "
                    + ", ".join(m.id for m in ambiguous)
                ),
                disambiguation_choices=choices,
            )
        if manifest is None:
            return ExpertActivationResult(
                ok=False,
                active_expert=self._active_expert,
                message=f"Unknown expert '{expert_ref}'.",
            )

        report = self._readiness(manifest)
        if not report.can_activate:
            plan = self.resource_manager.plan_install(
                manifest.dependencies,
                consumer_id=manifest.consumer_id,
                include_recommended=include_recommended,
                include_optional=include_optional,
            )
            missing_names = ", ".join(
                b.detail if b.status == "disabled_by_policy" else b.spec.key for b in report.blocking_issues
            )
            return ExpertActivationResult(
                ok=False,
                active_expert=self._active_expert,
                report=report,
                plan=plan,
                message=(
                    f"Cannot activate expert '{manifest.name}' ({manifest.id}): "
                    f"missing or blocked required dependencies ({missing_names})."
                ),
            )

        instructions_body = self.expert_manager.load_instructions(manifest.id)
        self._apply_manifest_state(manifest, instructions_body, report)
        # Register reused shared-resource references so pruning never deletes resources still needed by this expert.
        self.resource_manager.register_consumer(manifest.consumer_id, manifest.dependencies)
        self.session.session.append_extension(
            EXPERT_EXTENSION_NAMESPACE,
            {
                "action": "activate",
                "expert_id": manifest.id,
                "name": manifest.name,
                "version": manifest.version,
            },
        )
        if self._on_change is not None:
            self._on_change(manifest)
        warnings = tuple(w.impact for w in report.warnings)
        return ExpertActivationResult(
            ok=True,
            active_expert=manifest,
            report=report,
            message=f"Activated expert '{manifest.name}' ({manifest.id} v{manifest.version}).",
            warnings=warnings,
        )

    def exit_expert(self) -> ExpertActivationResult:
        """Explicitly return to the neutral general assistant without deleting user history."""
        if self.session.is_running:
            raise RuntimeError("Cannot exit expert while a prompt or tool call is running.")
        previous = self._active_expert
        self._clear_expert_guidance()
        self._active_expert = None
        self._apply_scope(None)
        self.session.background_compaction.invalidate()
        if previous is not None:
            self.session.session.append_extension(
                EXPERT_EXTENSION_NAMESPACE,
                {
                    "action": "exit",
                    "expert_id": None,
                    "previous_expert_id": previous.id,
                },
            )
            if self._on_change is not None:
                self._on_change(None)
            return ExpertActivationResult(
                ok=True,
                active_expert=None,
                message=f"Exited expert '{previous.name}' ({previous.id}). Returned to general mode.",
            )
        return ExpertActivationResult(
            ok=True,
            active_expert=None,
            message="Already in general mode.",
        )

    def sync_from_branch(self) -> ExpertManifest | None:
        """
        Restore active expert strictly from the latest branch-local ExtensionEntry.
        If the branch exited an expert (or never activated one), ensures neutral scope with zero residue.
        """
        if self.session.is_running:
            return self._active_expert

        latest_data: dict[str, Any] | None = None
        for entry in reversed(self.session.session.get_branch()):
            if isinstance(entry, ExtensionEntry) and entry.namespace == EXPERT_EXTENSION_NAMESPACE:
                latest_data = entry.data
                break

        self._clear_expert_guidance()
        self._active_expert = None
        self._apply_scope(None)

        if not latest_data or latest_data.get("action") != "activate":
            self.session.background_compaction.invalidate()
            if self._on_change is not None:
                self._on_change(None)
            return None

        expert_id = str(latest_data.get("expert_id") or "").strip()
        if not expert_id:
            return None
        self.expert_manager.refresh()
        manifest = self.expert_manager.get(expert_id)
        if manifest is None:
            return None
        report = self._readiness(manifest)
        if not report.can_activate:
            # Fail closed if required dependencies were removed or disabled since last run.
            return None
        instructions_body = self.expert_manager.load_instructions(manifest.id)
        self._apply_manifest_state(manifest, instructions_body, report)
        self.resource_manager.register_consumer(manifest.consumer_id, manifest.dependencies)
        if self._on_change is not None:
            self._on_change(manifest)
        return manifest
