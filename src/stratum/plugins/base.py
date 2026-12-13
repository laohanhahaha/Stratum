"""Explicit Python capability plugin contracts and Profile assembly builder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.agent.contracts import ApprovalCallback, RecoveryVerifier, RollbackProvider
from stratum.agent.hooks import HarnessHook
from stratum.agent.types import AgentTool, ToolRouter
from stratum.context.policies import ContextContributor, SummaryPolicy
from stratum.session.store import SessionManager


@dataclass
class PluginAssemblyContext:
    """
    Mutable builder populated sequentially by explicit `CapabilityPlugin.install()` calls
    before constructing an immutable `AgentSession`.
    """

    cwd: Path
    session: SessionManager
    tools_by_owner: dict[str, list[AgentTool]] = field(default_factory=dict)
    tool_router: ToolRouter | None = None
    hooks: list[HarnessHook] = field(default_factory=list)
    static_guidance: list[tuple[str, str]] = field(default_factory=list)
    context_contributors: list[ContextContributor] = field(default_factory=list)
    recovery_verifiers: list[RecoveryVerifier] = field(default_factory=list)
    rollback_provider: RollbackProvider | None = None
    summary_policy: SummaryPolicy | None = None
    policy_guard: Any | None = None
    approval_callback: ApprovalCallback | None = None
    checkpoint_manager: Any | None = None
    skill_registry: Any | None = None
    plan_tracker: Any | None = None
    child_hook_builders: list[Callable[[Any, str | None], Sequence[HarnessHook]]] = field(default_factory=list)
    installed_plugins: list[str] = field(default_factory=list)

    def add_tool(self, tool: AgentTool, *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        self.tools_by_owner.setdefault(owner, []).append(tool)

    def add_tools(self, tools: Sequence[AgentTool], *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        if tools:
            self.tools_by_owner.setdefault(owner, []).extend(tools)

    def add_hook(self, hook: HarnessHook, *, skip_if_present: bool = False) -> None:
        if any(existing.name == hook.name for existing in self.hooks):
            if skip_if_present:
                return
            raise ValueError(f"Duplicate hook '{hook.name}' during profile assembly.")
        self.hooks.append(hook)

    def add_guidance(self, text: str, *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        if text.strip():
            self.static_guidance.append((owner, text))

    def add_context_contributor(self, contributor: ContextContributor, *, replace: bool = False) -> None:
        for idx, existing in enumerate(self.context_contributors):
            if existing.name == contributor.name:
                if replace:
                    self.context_contributors[idx] = contributor
                    return
                return
        self.context_contributors.append(contributor)

    def add_recovery_verifier(self, verifier: RecoveryVerifier) -> None:
        self.recovery_verifiers = [v for v in self.recovery_verifiers if v.name != verifier.name]
        self.recovery_verifiers.append(verifier)

    def set_rollback_provider(self, provider: RollbackProvider) -> None:
        self.rollback_provider = provider

    def set_summary_policy(self, policy: SummaryPolicy) -> None:
        self.summary_policy = policy

    def add_child_hook_builder(self, builder: Callable[[Any, str | None], Sequence[HarnessHook]]) -> None:
        self.child_hook_builders.append(builder)


class CapabilityPlugin(Protocol):
    """Explicit, self-contained Python capability plugin composable into any AgentProfile."""

    name: str

    def install(self, ctx: PluginAssemblyContext) -> None: ...


class BasePlugin:
    """Convenience base class for capability plugins."""

    name: str = "unnamed_plugin"

    def install(self, ctx: PluginAssemblyContext) -> None:
        del ctx
