"""Reusable domain-agnostic Multi-Agent collaboration plugin."""

from __future__ import annotations

from collections.abc import Mapping

from stratum.agent.multi_agent import (
    ChildHooksFactory,
    RoleRegistry,
    SubagentEventSink,
    SubagentRole,
)
from stratum.agent.supervisor import SupervisionConfig
from stratum.ai.types import ModelSpec
from stratum.tools.multi_agent import MultiAgentHook

from .base import BasePlugin, PluginAssemblyContext


class MultiAgentPlugin(BasePlugin):
    """
    Attaches RoleRegistry-driven subagent orchestration (`delegate_task` / `delegate_parallel`)
    and optional coordinator guidance to any profile.
    """

    name = "multi_agent"

    def __init__(
        self,
        *,
        role_registry: RoleRegistry,
        max_concurrency: int = 3,
        max_parallel_tasks: int = 4,
        event_sink: SubagentEventSink | None = None,
        model_override: ModelSpec | None = None,
        role_models: Mapping[SubagentRole, ModelSpec] | None = None,
        auto_heterogeneous_routing: bool = False,
        inject_guidance: bool = True,
        coordinator_guidance: str | None = None,
        child_hooks_factory: ChildHooksFactory | None = None,
        supervision: SupervisionConfig | None = None,
        default_blocked_timeout_sec: float | None = None,
    ) -> None:
        self.role_registry = role_registry
        self.max_concurrency = max_concurrency
        self.max_parallel_tasks = max_parallel_tasks
        self.event_sink = event_sink
        self.model_override = model_override
        self.role_models = role_models
        self.auto_heterogeneous_routing = auto_heterogeneous_routing
        self.inject_guidance = inject_guidance
        self.coordinator_guidance = coordinator_guidance
        self.child_hooks_factory = child_hooks_factory
        self.supervision = supervision
        self.default_blocked_timeout_sec = default_blocked_timeout_sec

    def install(self, ctx: PluginAssemblyContext) -> None:
        hook = MultiAgentHook(
            max_concurrency=self.max_concurrency,
            max_parallel_tasks=self.max_parallel_tasks,
            event_sink=self.event_sink,
            model_override=self.model_override,
            role_models=self.role_models,
            auto_heterogeneous_routing=self.auto_heterogeneous_routing,
            role_registry=self.role_registry,
            inject_guidance=self.inject_guidance,
            coordinator_guidance=self.coordinator_guidance,
            child_hooks_factory=self.child_hooks_factory,
            supervision=self.supervision,
            default_blocked_timeout_sec=self.default_blocked_timeout_sec,
        )
        ctx.add_hook(hook, skip_if_present=True)
