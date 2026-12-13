"""CodingProfile business package and intra-domain Coding variants (Coding Agent / Reviewer / Explorer)."""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from stratum.agent.budget import BudgetConfig
from stratum.agent.context_policy import ContextPolicy, compaction_only
from stratum.agent.multi_agent import (
    ChildHooksFactory,
    RoleRegistry,
    SubagentEventSink,
    SubagentRole,
)
from stratum.ai.retry import RetryConfig
from stratum.ai.types import CacheRetention, ModelSpec, ThinkingLevel
from stratum.context.compaction import CompactionSettings
from stratum.context.prefix_builder import PrefixLayoutConfig
from stratum.plugins.access import WorkspaceAccessPlugin
from stratum.plugins.base import CapabilityPlugin
from stratum.plugins.checkpoint import FileCheckpointPlugin
from stratum.plugins.code_search import CodeSearchPlugin
from stratum.plugins.coding_summary import CODING_SUMMARY_POLICY, CodingSummaryPlugin
from stratum.plugins.diagnostics import DiffDiagnosticsPlugin
from stratum.plugins.filesystem import FileSystemPlugin
from stratum.plugins.mcp import MCPPlugin
from stratum.plugins.multi_agent import MultiAgentPlugin
from stratum.plugins.plan import PlanPlugin
from stratum.plugins.repo_map import RepoMapPlugin
from stratum.plugins.session_recall import SessionRecallPlugin
from stratum.plugins.shell import ShellPlugin
from stratum.plugins.skills import SkillsPlugin
from stratum.recovery.checkpoint import CheckpointManager
from stratum.skills.loader import SkillRegistry

from .base import AgentProfile
from .coding_roles import CODING_MULTI_AGENT_GUIDANCE, CODING_ROLE_SPECS, coding_role_registry

if TYPE_CHECKING:
    from stratum.agent.assembly import CodingAgentConfig
    from stratum.agent.types import AgentTool, ToolExecutionMode
    from stratum.policy.guard import WorkspacePolicyGuard
    from stratum.policy.sandbox import SandboxBackend
    from stratum.tools.plan import PlanTracker

_OS_HINT = (
    "Host OS is Windows: use cross-platform commands (e.g. 'python -m pytest -q') "
    "and avoid Unix-only shell syntax like '2>/dev/null' or 'tail'."
    if platform.system() == "Windows"
    else f"Host OS is {platform.system()}."
)

CODING_SYSTEM_PROMPT = (
    "You are stratum, a precise coding agent working in a local repository. "
    "Use tools to inspect files before editing, keep changes minimal and verified, "
    f"and explain concrete results concisely. {_OS_HINT}"
)

CODE_REVIEWER_SYSTEM_PROMPT = (
    "You are stratum, an independent code reviewer and verifier working in a local repository. "
    "Inspect diffs, symbols, and call sites objectively, run targeted read-only verification commands "
    "when helpful, and report concrete bugs, regressions, and edge cases with exact file paths and lines. "
    f"Do not modify repository files. {_OS_HINT}"
)

REPO_EXPLORER_SYSTEM_PROMPT = (
    "You are stratum, a read-only repository explorer. "
    "Map architecture, trace callers and definitions using read/search/semantic tools, "
    "and produce concise, grounded answers citing exact file paths and line numbers."
)


class CodingProfile:
    """
    Factory for the Coding business profile and its intra-domain specializations:
    - `CodingProfile.default(...)` / `CodingProfile.from_config(...)`: full Coding Agent
    - `CodingProfile.reviewer(...)`: read-only Code Reviewer (read + restricted shell + RepoMap)
    - `CodingProfile.explorer(...)`: pure Repo Explorer (read + search + RepoMap, no write/shell)
    """

    @staticmethod
    def default(
        *,
        system_prompt: str = CODING_SYSTEM_PROMPT,
        include_semantic_tools: bool = True,
        enable_diagnostics: bool = True,
        enable_session_recall: bool = True,
        enable_multi_agent: bool = True,
        inject_repo_map: bool = False,
        repo_map_max_tokens: int = 1_200,
        policy_guard: WorkspacePolicyGuard | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        sandbox: SandboxBackend | None = None,
        skill_registry: SkillRegistry | None = None,
        plan_tracker: PlanTracker | None = None,
        mcp_tools: Sequence[AgentTool] = (),
        context_policy: ContextPolicy | None = compaction_only,
        compaction_settings: CompactionSettings | None = None,
        prefix_config: PrefixLayoutConfig | None = None,
        cache_retention: CacheRetention = "short",
        thinking_level: ThinkingLevel = "off",
        tool_execution_mode: ToolExecutionMode = "sequential",
        max_turns: int | None = None,
        budget_config: BudgetConfig | None = None,
        retry_config: RetryConfig | None = None,
        fallback_models: Sequence[ModelSpec] = (),
        summary_model: ModelSpec | None = None,
        multi_agent_max_concurrency: int = 3,
        subagent_event_sink: SubagentEventSink | None = None,
        subagent_model_override: ModelSpec | None = None,
        subagent_role_models: Mapping[SubagentRole, ModelSpec] | None = None,
        auto_heterogeneous_routing: bool = False,
        role_registry: RoleRegistry | None = None,
        inject_multi_agent_guidance: bool = True,
        child_hooks_factory: ChildHooksFactory | None = None,
        extra_plugins: Sequence[CapabilityPlugin] = (),
    ) -> AgentProfile:
        plugins: list[CapabilityPlugin] = [
            FileSystemPlugin(allow_write=True, enable_inline_diagnostics=False),
            CodeSearchPlugin(include_semantic=include_semantic_tools),
            ShellPlugin(sandbox=sandbox),
            CodingSummaryPlugin(policy=CODING_SUMMARY_POLICY, include_file_tracking=True),
        ]
        if enable_session_recall:
            plugins.append(SessionRecallPlugin())
        if skill_registry is not None:
            plugins.append(SkillsPlugin(skill_registry))
        if plan_tracker is not None:
            plugins.append(PlanPlugin(plan_tracker))
        if inject_repo_map:
            plugins.append(RepoMapPlugin(max_tokens=repo_map_max_tokens, refresh_on_compaction=True))
        if policy_guard is not None:
            plugins.append(WorkspaceAccessPlugin(policy_guard))
        if checkpoint_manager is not None:
            plugins.append(FileCheckpointPlugin(checkpoint_manager))
        if enable_diagnostics:
            plugins.append(DiffDiagnosticsPlugin())
        if enable_multi_agent:
            resolved_roles = role_registry if role_registry is not None else coding_role_registry()
            guidance = CODING_MULTI_AGENT_GUIDANCE if role_registry is None else None
            plugins.append(
                MultiAgentPlugin(
                    role_registry=resolved_roles,
                    max_concurrency=multi_agent_max_concurrency,
                    event_sink=subagent_event_sink,
                    model_override=subagent_model_override,
                    role_models=subagent_role_models,
                    auto_heterogeneous_routing=auto_heterogeneous_routing,
                    inject_guidance=inject_multi_agent_guidance,
                    coordinator_guidance=guidance,
                    child_hooks_factory=child_hooks_factory,
                )
            )
        if mcp_tools:
            plugins.append(MCPPlugin(mcp_tools))
        plugins.extend(extra_plugins)

        return AgentProfile(
            name="coding",
            system_prompt=system_prompt,
            plugins=tuple(plugins),
            summary_policy=CODING_SUMMARY_POLICY,
            context_policy=context_policy,
            compaction_settings=compaction_settings or CompactionSettings(target_ratio=0.35, guard_window=True),
            prefix_config=prefix_config,
            cache_retention=cache_retention,
            thinking_level=thinking_level,
            tool_execution_mode=tool_execution_mode,
            max_turns=max_turns,
            budget_config=budget_config,
            retry_config=retry_config,
            fallback_models=tuple(fallback_models),
            summary_model=summary_model,
        )

    @classmethod
    def from_config(cls, config: CodingAgentConfig) -> AgentProfile:
        """Build a canonical Coding `AgentProfile` from a declarative `CodingAgentConfig`."""
        return cls.default(
            system_prompt=config.system_prompt if config.system_prompt is not None else CODING_SYSTEM_PROMPT,
            include_semantic_tools=config.include_semantic_tools,
            enable_diagnostics=config.enable_diagnostics,
            enable_session_recall=config.enable_session_recall,
            enable_multi_agent=config.enable_multi_agent,
            inject_repo_map=config.inject_repo_map,
            repo_map_max_tokens=config.repo_map_max_tokens,
            policy_guard=config.policy_guard,
            checkpoint_manager=config.checkpoint_manager,
            sandbox=config.sandbox,
            skill_registry=config.skill_registry,
            plan_tracker=config.plan_tracker,
            mcp_tools=config.mcp_tools,
            context_policy=config.context_policy,
            compaction_settings=config.compaction_settings,
            prefix_config=config.prefix_config,
            cache_retention=config.cache_retention,
            thinking_level=config.thinking_level,
            tool_execution_mode=config.tool_execution_mode,
            max_turns=config.max_turns,
            budget_config=config.budget_config,
            retry_config=config.retry_config,
            fallback_models=config.fallback_models,
            summary_model=config.summary_model,
            multi_agent_max_concurrency=config.multi_agent_max_concurrency,
            subagent_event_sink=config.subagent_event_sink,
            subagent_model_override=config.subagent_model_override,
            subagent_role_models=config.subagent_role_models,
            auto_heterogeneous_routing=config.auto_heterogeneous_routing,
            role_registry=config.role_registry,
            inject_multi_agent_guidance=config.inject_multi_agent_guidance,
            child_hooks_factory=config.child_hooks_factory,
            extra_plugins=config.extra_plugins,
        )

    @staticmethod
    def reviewer(
        *,
        system_prompt: str = CODE_REVIEWER_SYSTEM_PROMPT,
        include_semantic_tools: bool = True,
        enable_shell: bool = True,
        inject_repo_map: bool = True,
        repo_map_max_tokens: int = 1_200,
        enable_multi_agent: bool = False,
        policy_guard: WorkspacePolicyGuard | None = None,
        sandbox: SandboxBackend | None = None,
        skill_registry: SkillRegistry | None = None,
        context_policy: ContextPolicy | None = compaction_only,
        compaction_settings: CompactionSettings | None = None,
        max_turns: int | None = 10,
        budget_config: BudgetConfig | None = None,
    ) -> AgentProfile:
        """Intra-domain Code Reviewer profile: read + code search + RepoMap + optional restricted shell, zero write/checkpoint."""
        plugins: list[CapabilityPlugin] = [
            FileSystemPlugin(allow_write=False),
            CodeSearchPlugin(include_semantic=include_semantic_tools),
            CodingSummaryPlugin(policy=CODING_SUMMARY_POLICY, include_file_tracking=True),
            SessionRecallPlugin(),
        ]
        if enable_shell:
            plugins.append(ShellPlugin(sandbox=sandbox))
        if inject_repo_map:
            plugins.append(RepoMapPlugin(max_tokens=repo_map_max_tokens, refresh_on_compaction=True))
        if policy_guard is not None:
            plugins.append(WorkspaceAccessPlugin(policy_guard))
        if skill_registry is not None:
            plugins.append(SkillsPlugin(skill_registry))
        if enable_multi_agent:
            read_only_roles = RoleRegistry({"explorer": CODING_ROLE_SPECS["explorer"]})
            plugins.append(MultiAgentPlugin(role_registry=read_only_roles))

        return AgentProfile(
            name="coding.reviewer",
            system_prompt=system_prompt,
            plugins=tuple(plugins),
            summary_policy=CODING_SUMMARY_POLICY,
            context_policy=context_policy,
            compaction_settings=compaction_settings or CompactionSettings(target_ratio=0.35, guard_window=True),
            max_turns=max_turns,
            budget_config=budget_config,
        )

    @staticmethod
    def explorer(
        *,
        system_prompt: str = REPO_EXPLORER_SYSTEM_PROMPT,
        include_semantic_tools: bool = True,
        inject_repo_map: bool = True,
        repo_map_max_tokens: int = 1_200,
        policy_guard: WorkspacePolicyGuard | None = None,
        skill_registry: SkillRegistry | None = None,
        context_policy: ContextPolicy | None = compaction_only,
        compaction_settings: CompactionSettings | None = None,
        max_turns: int | None = 8,
        budget_config: BudgetConfig | None = None,
    ) -> AgentProfile:
        """Intra-domain Repo Explorer profile: read + code search + RepoMap only, strictly no writes, shell, or delegation."""
        plugins: list[CapabilityPlugin] = [
            FileSystemPlugin(allow_write=False),
            CodeSearchPlugin(include_semantic=include_semantic_tools),
            CodingSummaryPlugin(policy=CODING_SUMMARY_POLICY, include_file_tracking=True),
            SessionRecallPlugin(),
        ]
        if inject_repo_map:
            plugins.append(RepoMapPlugin(max_tokens=repo_map_max_tokens, refresh_on_compaction=True))
        if policy_guard is not None:
            plugins.append(WorkspaceAccessPlugin(policy_guard))
        if skill_registry is not None:
            plugins.append(SkillsPlugin(skill_registry))

        return AgentProfile(
            name="coding.explorer",
            system_prompt=system_prompt,
            plugins=tuple(plugins),
            summary_policy=CODING_SUMMARY_POLICY,
            context_policy=context_policy,
            compaction_settings=compaction_settings or CompactionSettings(target_ratio=0.35, guard_window=True),
            max_turns=max_turns,
            budget_config=budget_config,
        )
