"""Domain-agnostic AgentProfile contract and canonical `assemble_agent()` runtime builder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratum.agent.budget import BudgetConfig
from stratum.agent.catalog import DEFAULT_RESOURCE_OWNER
from stratum.agent.context_policy import ContextPolicy, compaction_only
from stratum.agent.contracts import ApprovalCallback
from stratum.agent.hooks import HarnessHook, UsageLedger
from stratum.agent.multi_agent import SubagentOrchestrator
from stratum.agent.runtime import AgentSession
from stratum.agent.trace import TraceRecorder
from stratum.agent.types import (
    AfterToolCallHook,
    AgentTool,
    BeforeToolCallHook,
    BuildRequestHook,
    ToolExecutionMode,
)
from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.types import CacheRetention, ModelSpec, ThinkingLevel
from stratum.context.compaction import CompactionSettings
from stratum.context.engine import ContextEngine
from stratum.context.policies import SummaryPolicy
from stratum.context.prefix_builder import PrefixLayoutConfig
from stratum.plugins.base import CapabilityPlugin, PluginAssemblyContext
from stratum.session.store import SessionManager


@dataclass(frozen=True, slots=True)
class AgentProfile:
    """
    Declarative business package composing Identity + CapabilityPlugins + Default Policies.
    Sits between host applications and the runtime.
    """

    name: str
    system_prompt: str
    plugins: tuple[CapabilityPlugin, ...] = ()
    summary_policy: SummaryPolicy | None = None
    context_policy: ContextPolicy | None = compaction_only
    compaction_settings: CompactionSettings | None = None
    prefix_config: PrefixLayoutConfig | None = None
    cache_retention: CacheRetention = "short"
    thinking_level: ThinkingLevel = "off"
    tool_execution_mode: ToolExecutionMode = "sequential"
    max_turns: int | None = None
    budget_config: BudgetConfig | None = None
    retry_config: RetryConfig | None = None
    fallback_models: tuple[ModelSpec, ...] = ()
    summary_model: ModelSpec | None = None


@dataclass(frozen=True, slots=True)
class AssembledAgent:
    """Result of assembling an AgentProfile onto the Stratum Kernel."""

    session: AgentSession
    profile_name: str
    plugins: tuple[str, ...]
    orchestrator: SubagentOrchestrator | None = None


def assemble_agent(
    profile: AgentProfile,
    *,
    cwd: Path | str,
    model: ModelSpec,
    session: SessionManager | None = None,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
    api_key: str | None = None,
    context_engine: ContextEngine | None = None,
    extra_tools: Sequence[AgentTool] = (),
    extra_hooks: Sequence[HarnessHook] = (),
    approval_callback: ApprovalCallback | None = None,
    build_request: BuildRequestHook | None = None,
    before_tool_call: BeforeToolCallHook | None = None,
    after_tool_call: AfterToolCallHook | None = None,
    usage_ledger: UsageLedger | None = None,
    trace: TraceRecorder | None = None,
) -> AssembledAgent:
    """Assemble any `AgentProfile` into a ready-to-run Kernel `AgentSession` via explicit plugin installation."""
    root = Path(cwd).resolve()
    session_mgr = session or SessionManager.in_memory(cwd=str(root))

    ctx = PluginAssemblyContext(
        cwd=root,
        session=session_mgr,
        summary_policy=profile.summary_policy,
        approval_callback=approval_callback,
    )

    # Extra caller hooks are added first so explicit user hooks take precedence when plugins use skip_if_present=True
    for hook in extra_hooks:
        ctx.add_hook(hook)

    for plugin in profile.plugins:
        plugin.install(ctx)
        ctx.installed_plugins.append(plugin.name)

    if extra_tools:
        ctx.add_tools(extra_tools, owner=DEFAULT_RESOURCE_OWNER)

    host_tools = ctx.tools_by_owner.get(DEFAULT_RESOURCE_OWNER, [])

    agent = AgentSession(
        model=model,
        session=session_mgr,
        tools=host_tools,
        tool_router=ctx.tool_router,
        system_prompt=profile.system_prompt,
        registry=registry,
        api_key=api_key,
        cache_retention=profile.cache_retention,
        thinking_level=profile.thinking_level,
        tool_execution_mode=profile.tool_execution_mode,
        max_turns=profile.max_turns,
        budget_config=profile.budget_config,
        retry_config=profile.retry_config,
        fallback_models=profile.fallback_models,
        policy_guard=ctx.policy_guard,
        approval_callback=ctx.approval_callback,
        checkpoint_manager=ctx.checkpoint_manager,
        recovery_verifiers=ctx.recovery_verifiers,
        rollback_provider=ctx.rollback_provider,
        skill_registry=ctx.skill_registry,
        plan_tracker=ctx.plan_tracker,
        context_engine=context_engine,
        context_policy=profile.context_policy,
        compaction_settings=profile.compaction_settings,
        prefix_config=profile.prefix_config,
        summary_model=profile.summary_model,
        summary_policy=ctx.summary_policy,
        context_contributors=ctx.context_contributors,
        build_request=build_request,
        before_tool_call=before_tool_call,
        after_tool_call=after_tool_call,
        hooks=ctx.hooks,
        child_hook_builders=ctx.child_hook_builders,
        usage_ledger=usage_ledger,
        trace=trace,
    )

    for owner, owned_tools in ctx.tools_by_owner.items():
        if owner == DEFAULT_RESOURCE_OWNER:
            continue
        if owned_tools:
            agent.replace_tools_for_owner(owner, owned_tools)

    for owner, text in ctx.static_guidance:
        agent.append_static_guidance(text, owner=owner)

    orchestrator: SubagentOrchestrator | None = None
    ma_hook: Any = agent.hooks.get("multi_agent")
    if ma_hook is not None:
        candidate = getattr(ma_hook, "orchestrator", None)
        if isinstance(candidate, SubagentOrchestrator):
            orchestrator = candidate

    return AssembledAgent(
        session=agent,
        profile_name=profile.name,
        plugins=tuple(ctx.installed_plugins),
        orchestrator=orchestrator,
    )
