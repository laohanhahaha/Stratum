"""Coding profile assembly shared by the CLI and evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.types import CacheRetention, ModelSpec, ThinkingLevel
from stratum.context.compaction import CompactionSettings
from stratum.context.engine import ContextEngine
from stratum.context.prefix_builder import PrefixLayoutConfig
from stratum.session.store import SessionManager

from .budget import BudgetConfig
from .context_policy import ContextPolicy, compaction_only
from .hooks import HarnessHook, UsageLedger
from .multi_agent import (
    ChildHooksFactory,
    RoleRegistry,
    SubagentEventSink,
    SubagentOrchestrator,
    SubagentRole,
)
from .runtime import AgentSession
from .trace import TraceRecorder
from .types import (
    AfterToolCallHook,
    AgentTool,
    BeforeToolCallHook,
    BuildRequestHook,
    ToolExecutionMode,
)

if TYPE_CHECKING:
    from stratum.plugins.base import CapabilityPlugin
    from stratum.policy.guard import WorkspacePolicyGuard
    from stratum.policy.sandbox import SandboxBackend
    from stratum.recovery.checkpoint import CheckpointManager
    from stratum.skills.loader import SkillRegistry
    from stratum.tools.plan import PlanTracker


@dataclass(frozen=True, slots=True)
class CodingAgentConfig:
    """Declarative assembly spec for the coding profile."""

    cwd: Path
    model: ModelSpec
    session: SessionManager | None = None
    system_prompt: str | None = None
    registry: ProviderRegistry = DEFAULT_REGISTRY
    api_key: str | None = None
    cache_retention: CacheRetention = "short"
    thinking_level: ThinkingLevel = "off"
    tool_execution_mode: ToolExecutionMode = "sequential"
    max_turns: int | None = None
    budget_config: BudgetConfig | None = None
    retry_config: RetryConfig | None = None
    fallback_models: Sequence[ModelSpec] = ()
    # Coding capability & harness switches
    include_semantic_tools: bool = True
    enable_diagnostics: bool = True
    enable_session_recall: bool = True
    enable_multi_agent: bool = True
    policy_guard: WorkspacePolicyGuard | None = None
    checkpoint_manager: CheckpointManager | None = None
    sandbox: SandboxBackend | None = None
    skill_registry: SkillRegistry | None = None
    plan_tracker: PlanTracker | None = None
    extra_tools: Sequence[AgentTool] = ()
    mcp_tools: Sequence[AgentTool] = ()
    # Context engineering strategy & settings
    context_engine: ContextEngine | None = None
    context_policy: ContextPolicy | None = compaction_only
    compaction_settings: CompactionSettings | None = field(
        default_factory=lambda: CompactionSettings(target_ratio=0.35, guard_window=True)
    )
    prefix_config: PrefixLayoutConfig | None = None
    inject_repo_map: bool = False
    repo_map_max_tokens: int = 1_200
    summary_model: ModelSpec | None = None
    # Multi-agent orchestration options
    multi_agent_max_concurrency: int = 3
    subagent_event_sink: SubagentEventSink | None = None
    subagent_model_override: ModelSpec | None = None
    subagent_role_models: Mapping[SubagentRole, ModelSpec] | None = None
    auto_heterogeneous_routing: bool = False
    role_registry: RoleRegistry | None = None
    inject_multi_agent_guidance: bool = True
    # Custom hooks & observability
    hooks: Sequence[HarnessHook] = ()
    child_hooks_factory: ChildHooksFactory | None = None
    build_request: BuildRequestHook | None = None
    before_tool_call: BeforeToolCallHook | None = None
    after_tool_call: AfterToolCallHook | None = None
    usage_ledger: UsageLedger | None = None
    trace: TraceRecorder | None = None
    extra_plugins: Sequence[CapabilityPlugin] = ()


@dataclass(frozen=True, slots=True)
class AssembledCodingAgent:
    """Result of assembling the CodingProfile onto the Stratum Kernel."""

    session: AgentSession
    orchestrator: SubagentOrchestrator | None = None
    profile_name: str = "coding"
    plugins: tuple[str, ...] = ()


def build_coding_agent(config: CodingAgentConfig) -> AssembledCodingAgent:
    """
    Canonical CodingProfile assembly entry point shared by the CLI and evaluations.

    Delegates directly to `CodingProfile.from_config(config)` + `assemble_agent(...)`, preserving:
    - File editing tools disable inline diagnostics; post-edit diagnostics run exclusively via
      per-session `DiffDiagnosticsHook` instances (for parent and mutating subagent roles).
    - Coding summary policy, file tracking, RepoMap, checkpoints, and Coding subagent roles are
      wired cleanly as composable plugins rather than baked into the Kernel.
    - MCP tools are registered under the dedicated `"mcp"` resource owner for safe live refresh.
    """
    from stratum.profiles.base import assemble_agent
    from stratum.profiles.coding import CodingProfile

    profile = CodingProfile.from_config(config)
    assembled = assemble_agent(
        profile,
        cwd=config.cwd,
        model=config.model,
        session=config.session,
        registry=config.registry,
        api_key=config.api_key,
        context_engine=config.context_engine,
        extra_tools=config.extra_tools,
        extra_hooks=config.hooks,
        build_request=config.build_request,
        before_tool_call=config.before_tool_call,
        after_tool_call=config.after_tool_call,
        usage_ledger=config.usage_ledger,
        trace=config.trace,
    )
    return AssembledCodingAgent(
        session=assembled.session,
        orchestrator=assembled.orchestrator,
        profile_name=assembled.profile_name,
        plugins=assembled.plugins,
    )
