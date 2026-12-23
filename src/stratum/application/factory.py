"""Shared AgentFactory converting WorkspaceResources and AgentOptions into an AgentSession."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratum.agent.assembly import AssembledCodingAgent, CodingAgentConfig, build_coding_agent
from stratum.agent.multi_agent import RoleRegistry, SubagentEventSink
from stratum.agent.runtime import AgentSession
from stratum.agent.trace import TraceRecorder
from stratum.agent.types import AgentTool
from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.types import ModelSpec
from stratum.context.compaction import CompactionSettings
from stratum.experts import ExpertManager, ExpertSessionController
from stratum.memory import ProjectMemory
from stratum.memory_semantic import SemanticBatch
from stratum.plugins.base import CapabilityPlugin
from stratum.plugins.capabilities import CapabilityRegistry, LazyCapability, LazyMCPServerSpec
from stratum.plugins.memory import MemoryPlugin
from stratum.plugins.workflow import WorkflowPlugin
from stratum.policy import (
    ApprovalCallback,
    SandboxBackend,
    SandboxConfig,
    WorkspacePolicyGuard,
    create_sandbox,
)
from stratum.profiles.coding_roles import CODING_ROLE_SPECS
from stratum.profiles.general import AssembledGeneralAgent, GeneralAgentConfig, build_general_agent
from stratum.recovery import CheckpointManager
from stratum.resources import ResourceManager
from stratum.session.store import SessionManager
from stratum.skills import SkillRegistry
from stratum.text_search import CapabilityMetadata
from stratum.tools import PlanTracker

from .capabilities import ResolvedCapabilities, resolve_capabilities
from .options import COMPACTION_POLICIES, AgentOptions
from .resources import WorkspaceResources

CodingAgentBuilder = Callable[[CodingAgentConfig], AssembledCodingAgent]


@dataclass(frozen=True, slots=True)
class BuiltAgent:
    """Result of assembling a coding AgentSession via the shared AgentFactory."""

    assembled: AssembledCodingAgent
    capabilities: ResolvedCapabilities
    plan_tracker: PlanTracker
    memory: ProjectMemory | None = None
    semantic: SemanticBatch | None = None
    skill_registry: SkillRegistry | None = None
    sandbox_name: str = "local"
    sandbox_isolated: bool = False
    mcp_failures: dict[str, str] | None = None
    rag_error: str | None = None

    @property
    def session(self) -> AgentSession:
        return self.assembled.session

    @property
    def orchestrator(self) -> Any:
        return self.assembled.orchestrator


@dataclass(frozen=True, slots=True)
class BuiltGeneralAgent:
    """Result of assembling the minimal, on-demand General Agent via AgentFactory.build_general()."""

    assembled: AssembledGeneralAgent
    plan_tracker: PlanTracker
    memory: ProjectMemory | None = None
    semantic: SemanticBatch | None = None
    skill_registry: SkillRegistry | None = None
    sandbox_name: str = "local"
    sandbox_isolated: bool = False
    mcp_failures: dict[str, str] | None = None
    rag_error: str | None = None
    conflicts: tuple[str, ...] = ()
    expert_controller: ExpertSessionController | None = None
    expert_manager: ExpertManager | None = None
    resource_manager: ResourceManager | None = None

    @property
    def session(self) -> AgentSession:
        return self.assembled.session

    @property
    def capability_registry(self) -> CapabilityRegistry:
        return self.assembled.capability_registry

    @property
    def orchestrator(self) -> Any:
        return self.assembled.orchestrator


def build_coding_config(
    *,
    cwd: Path,
    model: ModelSpec,
    session: SessionManager,
    options: AgentOptions,
    capabilities: ResolvedCapabilities,
    sandbox: SandboxBackend | None = None,
    skill_registry: SkillRegistry | None = None,
    policy_guard: WorkspacePolicyGuard | None = None,
    approval_callback: ApprovalCallback | None = None,
    checkpoint_manager: CheckpointManager | None = None,
    plan_tracker: PlanTracker | None = None,
    api_key: str | None = None,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
    extra_tools: Sequence[AgentTool] = (),
    subagent_event_sink: SubagentEventSink | None = None,
    trace: TraceRecorder | None = None,
) -> CodingAgentConfig:
    """Purely convert resolved resources, capabilities, and AgentOptions into CodingAgentConfig."""
    resolved_guard = (
        policy_guard
        if policy_guard is not None
        else WorkspacePolicyGuard(
            cwd,
            approval_callback=approval_callback,
            plan_mode=options.plan_mode,
        )
    )
    resolved_checkpoints = (
        checkpoint_manager if checkpoint_manager is not None else CheckpointManager(cwd)
    )
    resolved_tracker = plan_tracker if plan_tracker is not None else PlanTracker()
    return CodingAgentConfig(
        cwd=cwd,
        model=model,
        session=session,
        registry=registry,
        api_key=api_key,
        thinking_level=options.thinking_level,
        tool_execution_mode=options.tool_execution_mode,
        max_turns=options.max_turns,
        retry_config=options.build_retry_config(),
        context_policy=COMPACTION_POLICIES[options.compaction_policy],
        compaction_settings=CompactionSettings(
            max_context_tokens=options.max_context_tokens,
            target_ratio=options.target_ratio,
            guard_window=options.guard_window,
        ),
        policy_guard=resolved_guard,
        checkpoint_manager=resolved_checkpoints,
        sandbox=sandbox,
        skill_registry=skill_registry,
        plan_tracker=resolved_tracker,
        extra_tools=extra_tools,
        mcp_tools=capabilities.static_mcp_tools,
        inject_repo_map=options.inject_repo_map,
        enable_diagnostics=options.enable_diagnostics,
        enable_session_recall=options.enable_session_recall,
        enable_multi_agent=options.enable_multi_agent,
        inject_multi_agent_guidance=not options.workflow.enabled,
        extra_plugins=capabilities.plugins,
        subagent_event_sink=subagent_event_sink,
        trace=trace,
    )


class AgentFactory:
    """Canonical host-facing factory that pairs WorkspaceResources with per-session assembly."""

    @staticmethod
    async def build(
        *,
        resources: WorkspaceResources,
        model: ModelSpec,
        session: SessionManager,
        options: AgentOptions,
        api_key: str | None = None,
        registry: ProviderRegistry = DEFAULT_REGISTRY,
        policy_guard: WorkspacePolicyGuard | None = None,
        approval_callback: ApprovalCallback | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        plan_tracker: PlanTracker | None = None,
        subagent_event_sink: SubagentEventSink | None = None,
        extra_tools: Sequence[AgentTool] = (),
        extra_plugins: Sequence[CapabilityPlugin] = (),
        capability_metadata: Mapping[str, CapabilityMetadata] | None = None,
        allowed_capabilities: Callable[[str], bool] | None = None,
        trace: TraceRecorder | None = None,
        strict_rag: bool = True,
        refresh_skills: bool = False,
        agent_builder: CodingAgentBuilder | None = None,
    ) -> BuiltAgent:
        mcp_failures: dict[str, str] = {}
        if options.load_external_mcp:
            mcp_failures = await resources.ensure_external_mcp()

        rag_error: str | None = None
        if options.rag.active:
            try:
                await resources.ensure_rag(options.rag)
            except Exception as exc:
                if strict_rag:
                    raise
                rag_error = str(exc)

        sandbox = await asyncio.to_thread(
            create_sandbox,
            resources.cwd,
            SandboxConfig(
                mode=options.sandbox_mode,
                docker_image=options.docker_image,
                allow_network=options.sandbox_network,
            ),
        )

        skills = (
            await asyncio.to_thread(resources.skills, refresh=refresh_skills)
            if options.skills_enabled
            else None
        )

        plugins: list[CapabilityPlugin] = list(extra_plugins)
        memory: ProjectMemory | None = None
        semantic: SemanticBatch | None = None
        if options.memory_mode != "off":
            memory = resources.notes()
            if options.memory_mode == "semantic":
                semantic = SemanticBatch(memory, batch_size=options.memory_batch_size)
            plugins.append(MemoryPlugin(memory))

        if options.workflow.enabled:
            roles = RoleRegistry.from_specs([CODING_ROLE_SPECS["explorer"]])
            plugins.append(
                WorkflowPlugin(
                    roles=roles,
                    event_sink=subagent_event_sink,
                    max_nodes=options.workflow.max_nodes,
                    max_concurrency=options.workflow.concurrency,
                )
            )

        mcp_tools, conflicts = resources.get_mcp_tools(
            include_builtin_rag=options.rag.active,
            rag_read_only_only=options.rag.read_only_only,
            include_external=options.load_external_mcp,
        )
        capabilities = resolve_capabilities(
            mcp_tools,
            loading=options.mcp_loading,
            pinned=options.mcp_pin,
            metadata=capability_metadata,
            allowed=allowed_capabilities,
            extra_plugins=plugins,
            conflicts=conflicts,
        )

        tracker = plan_tracker if plan_tracker is not None else PlanTracker()
        config = build_coding_config(
            cwd=resources.cwd,
            model=model,
            session=session,
            options=options,
            capabilities=capabilities,
            sandbox=sandbox,
            skill_registry=skills,
            policy_guard=policy_guard,
            approval_callback=approval_callback,
            checkpoint_manager=checkpoint_manager,
            plan_tracker=tracker,
            api_key=api_key,
            registry=registry,
            extra_tools=extra_tools,
            subagent_event_sink=subagent_event_sink,
            trace=trace,
        )
        builder = build_coding_agent if agent_builder is None else agent_builder
        assembled = builder(config)
        return BuiltAgent(
            assembled=assembled,
            capabilities=capabilities,
            plan_tracker=tracker,
            memory=memory,
            semantic=semantic,
            skill_registry=skills,
            sandbox_name=sandbox.name,
            sandbox_isolated=sandbox.isolated,
            mcp_failures=mcp_failures,
            rag_error=rag_error,
        )

    @staticmethod
    async def build_general(
        *,
        resources: WorkspaceResources,
        model: ModelSpec,
        session: SessionManager,
        options: AgentOptions | None = None,
        api_key: str | None = None,
        registry: ProviderRegistry = DEFAULT_REGISTRY,
        policy_guard: WorkspacePolicyGuard | None = None,
        approval_callback: ApprovalCallback | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        plan_tracker: PlanTracker | None = None,
        subagent_event_sink: SubagentEventSink | None = None,
        pinned_tools: Sequence[str] = (),
        extra_tools: Sequence[AgentTool] = (),
        extra_plugins: Sequence[CapabilityPlugin] = (),
        lazy_capabilities: Sequence[LazyCapability] = (),
        extra_lazy_mcp_servers: Sequence[LazyMCPServerSpec] = (),
        capability_metadata: Mapping[str, CapabilityMetadata] | None = None,
        allowed_capabilities: Callable[[str], bool] | None = None,
        trace: TraceRecorder | None = None,
        strict_rag: bool = True,
        refresh_skills: bool = False,
        expert_id: str | None = None,
        expert_manager: ExpertManager | None = None,
        resource_manager: ResourceManager | None = None,
    ) -> BuiltGeneralAgent:
        """
        Assemble the minimal, general-purpose AgentSession with on-demand discovery as default.

        - External and built-in RAG MCP servers are registered lazily (zero subprocess launch at
          startup) unless the caller explicitly selects `mcp_loading='static'` or pins MCP tools.
        - Governance (`WorkspacePolicyGuard`, `CheckpointManager`, sandbox, compaction, retries,
          tracing) is always wired and enforced by the runtime.
        """
        resolved_opts = (
            options
            if options is not None
            else AgentOptions(mcp_loading="deferred", enable_multi_agent=False)
        )
        sandbox = await asyncio.to_thread(
            create_sandbox,
            resources.cwd,
            SandboxConfig(
                mode=resolved_opts.sandbox_mode,
                docker_image=resolved_opts.docker_image,
                allow_network=resolved_opts.sandbox_network,
            ),
        )
        skills = (
            await asyncio.to_thread(resources.skills, refresh=refresh_skills)
            if resolved_opts.skills_enabled and not (resource_manager and resource_manager.policy.is_disabled("plugin", "skills"))
            else None
        )

        plugins: list[CapabilityPlugin] = list(extra_plugins)
        memory: ProjectMemory | None = None
        semantic: SemanticBatch | None = None
        if resolved_opts.memory_mode != "off":
            memory = resources.notes()
            if resolved_opts.memory_mode == "semantic":
                semantic = SemanticBatch(memory, batch_size=resolved_opts.memory_batch_size)
            plugins.append(MemoryPlugin(memory))

        mcp_failures: dict[str, str] = {}
        rag_error: str | None = None
        conflicts: list[str] = []
        static_mcp_tools: list[AgentTool] = []
        deferred_mcp_tools: list[AgentTool] = []
        lazy_mcp_specs: list[LazyMCPServerSpec] = list(extra_lazy_mcp_servers)

        if resolved_opts.mcp_loading == "static" or resolved_opts.mcp_pin:
            # Explicit user override: connect eagerly so static/pinned MCP tools enter the prefix.
            if resolved_opts.load_external_mcp:
                mcp_failures = await resources.ensure_external_mcp()
            if resolved_opts.rag.active:
                try:
                    await resources.ensure_rag(resolved_opts.rag)
                except Exception as exc:
                    if strict_rag:
                        raise
                    rag_error = str(exc)
            all_mcp_tools, conflicts = resources.get_mcp_tools(
                include_builtin_rag=resolved_opts.rag.active,
                rag_read_only_only=resolved_opts.rag.read_only_only,
                include_external=resolved_opts.load_external_mcp,
            )
            if resolved_opts.mcp_loading == "static":
                static_mcp_tools = all_mcp_tools
            else:
                pinned_mcp = set(resolved_opts.mcp_pin)
                static_mcp_tools = [t for t in all_mcp_tools if t.name in pinned_mcp]
                deferred_mcp_tools = [t for t in all_mcp_tools if t.name not in pinned_mcp]
        else:
            # Default general-agent path: register MCP servers lazily with zero upfront spawns.
            try:
                discovered_specs, conflicts = resources.lazy_mcp_specs(
                    include_external=resolved_opts.load_external_mcp,
                    include_builtin_rag=resolved_opts.rag.active,
                    rag_options=resolved_opts.rag,
                )
                lazy_mcp_specs.extend(discovered_specs)
            except Exception as exc:
                if strict_rag:
                    raise
                rag_error = str(exc)

        tracker = plan_tracker if plan_tracker is not None else PlanTracker()
        config = GeneralAgentConfig(
            cwd=resources.cwd,
            model=model,
            session=session,
            registry=registry,
            api_key=api_key,
            thinking_level=resolved_opts.thinking_level,
            tool_execution_mode=resolved_opts.tool_execution_mode,
            max_turns=resolved_opts.max_turns,
            retry_config=resolved_opts.build_retry_config(),
            context_policy=COMPACTION_POLICIES[resolved_opts.compaction_policy],
            compaction_settings=CompactionSettings(
                max_context_tokens=resolved_opts.max_context_tokens,
                target_ratio=resolved_opts.target_ratio,
                guard_window=resolved_opts.guard_window,
            ),
            policy_guard=policy_guard,
            approval_callback=approval_callback,
            plan_mode=resolved_opts.plan_mode,
            checkpoint_manager=checkpoint_manager,
            sandbox=sandbox,
            enable_diagnostics=resolved_opts.enable_diagnostics,
            skill_registry=skills,
            plan_tracker=tracker,
            pinned_tools=tuple(pinned_tools),
            extra_tools=[*static_mcp_tools, *extra_tools],
            extra_plugins=plugins,
            deferred_tools=deferred_mcp_tools,
            lazy_capabilities=lazy_capabilities,
            lazy_mcp_servers=lazy_mcp_specs,
            capability_metadata=capability_metadata,
            allowed_capabilities=allowed_capabilities,
            enable_session_recall=resolved_opts.enable_session_recall,
            enable_multi_agent=resolved_opts.enable_multi_agent,
            role_registry=RoleRegistry.from_specs(list(CODING_ROLE_SPECS.values()))
            if resolved_opts.enable_multi_agent
            else None,
            subagent_event_sink=subagent_event_sink,
            trace=trace,
        )
        assembled = build_general_agent(config)
        if resource_manager and resource_manager.policy.is_disabled("plugin", "skills"):
            assembled.capability_registry.remove_owner("skills")
        res_mgr = (
            resource_manager
            if resource_manager is not None
            else ResourceManager(resources.cwd, user_home=resources.user_home)
        )
        exp_mgr = (
            expert_manager
            if expert_manager is not None
            else ExpertManager(resources.cwd, user_home=resources.user_home)
        )
        def _provide_lazy_mcp_specs() -> Sequence[LazyMCPServerSpec]:
            if resolved_opts.mcp_loading == "static":
                return list(extra_lazy_mcp_servers)
            discovered, _ = resources.lazy_mcp_specs(
                include_external=resolved_opts.load_external_mcp,
                include_builtin_rag=resolved_opts.rag.active,
                rag_options=resolved_opts.rag,
            )
            return [*extra_lazy_mcp_servers, *discovered]

        controller = ExpertSessionController(
            assembled.session,
            exp_mgr,
            res_mgr,
            capability_registry=assembled.capability_registry,
            mcp_spec_provider=_provide_lazy_mcp_specs,
            allow_runtime_skill_tools=not res_mgr.policy.is_disabled("plugin", "skills"),
        )
        if expert_id is not None:
            activation = controller.activate(expert_id)
            if not activation.ok:
                await assembled.session.aclose()
                raise ValueError(activation.message)
        return BuiltGeneralAgent(
            assembled=assembled,
            plan_tracker=tracker,
            memory=memory,
            semantic=semantic,
            skill_registry=skills,
            sandbox_name=sandbox.name,
            sandbox_isolated=sandbox.isolated,
            mcp_failures=mcp_failures,
            rag_error=rag_error,
            conflicts=tuple(conflicts),
            expert_controller=controller,
            expert_manager=exp_mgr,
            resource_manager=res_mgr,
        )
