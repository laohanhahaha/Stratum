"""General-purpose agent entry point with minimal resident tools and lazy on-demand discovery."""

from __future__ import annotations

import platform
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stratum.agent.budget import BudgetConfig
from stratum.agent.context_policy import ContextPolicy, compaction_only
from stratum.agent.contracts import ApprovalCallback
from stratum.agent.hooks import HarnessHook, UsageLedger
from stratum.agent.multi_agent import RoleRegistry, SubagentEventSink, SubagentOrchestrator
from stratum.agent.runtime import AgentSession
from stratum.agent.trace import TraceRecorder
from stratum.agent.types import (
    AfterToolCallHook,
    AgentTool,
    BeforeToolCallHook,
    BuildRequestHook,
    ToolExecutionMode,
)
from stratum.ai.deferred import INVOKE, SEARCH
from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.retry import RetryConfig
from stratum.ai.types import CacheRetention, ModelSpec, ThinkingLevel
from stratum.context.compaction import CompactionSettings
from stratum.context.engine import ContextEngine
from stratum.context.prefix_builder import PrefixLayoutConfig
from stratum.plugins.access import WorkspaceAccessPlugin
from stratum.plugins.base import CapabilityPlugin
from stratum.plugins.capabilities import (
    CapabilityDiscoveryPlugin,
    CapabilityRegistry,
    LazyCapability,
    LazyMCPServerSpec,
    ScopeFilter,
    SkillCapabilityEntry,
)
from stratum.plugins.checkpoint import FileCheckpointPlugin
from stratum.plugins.diagnostics import DiffDiagnosticsPlugin
from stratum.plugins.filesystem import FileSystemPlugin
from stratum.plugins.multi_agent import MultiAgentPlugin
from stratum.policy.guard import WorkspacePolicyGuard
from stratum.recovery.checkpoint import CheckpointManager
from stratum.session.store import SessionManager
from stratum.skills.loader import SkillRegistry
from stratum.text_search import CapabilityMetadata
from stratum.tools.bash import BashTool
from stratum.tools.edit import EditTool
from stratum.tools.grep import GrepTool
from stratum.tools.plan import PlanTracker, UpdatePlanTool
from stratum.tools.semantic import FindReferencesTool, RepoMapTool, SymbolOutlineTool
from stratum.tools.session_recall import SessionRecallTool
from stratum.tools.skills import SkillLoadTool, SkillReadResourceTool
from stratum.tools.write import WriteTool

from .base import AgentProfile, assemble_agent

if TYPE_CHECKING:
    from stratum.policy.sandbox import SandboxBackend

_OS_HINT = (
    "Host OS is Windows: use cross-platform commands (e.g. 'python -m pytest -q') "
    "and avoid Unix-only shell syntax like '2>/dev/null' or 'tail'."
    if platform.system() == "Windows"
    else f"Host OS is {platform.system()}."
)

GENERAL_SYSTEM_PROMPT = (
    "You are stratum, a general-purpose autonomous assistant working in a local workspace. "
    "You start with a minimal resident toolset. Whenever a task requires additional workspace, "
    "search, editing, shell, planning, skill, or MCP capabilities, call `search_capabilities` "
    "to discover them on demand and then invoke them cleanly. "
    f"Keep actions minimal, safe, and verified, and report concrete results concisely. {_OS_HINT}"
)

# Minimal resident toolset for the general entry point:
# - `read`: baseline read-only inspection (governed by WorkspacePolicyGuard)
# - `search_capabilities` / `invoke_capability`: fixed on-demand discovery gateway
GENERAL_RESIDENT_TOOLS: tuple[str, ...] = ("read", SEARCH, INVOKE)

BUILTIN_CAPABILITY_METADATA: dict[str, CapabilityMetadata] = {
    "write": CapabilityMetadata(
        name="write",
        description=WriteTool.description,
        aliases=("write_file", "create_file", "保存文件", "写入文件"),
        keywords=("write", "create", "save", "file", "overwrite", "写入", "创建", "保存", "文件"),
        examples=("write a new file", "create markdown document", "写入新文件"),
    ),
    "edit": CapabilityMetadata(
        name="edit",
        description=EditTool.description,
        aliases=("edit_file", "replace_text", "修改文件", "编辑文件"),
        keywords=("edit", "replace", "patch", "modify", "file", "编辑", "修改", "替换"),
        examples=("edit existing file", "replace snippet in code", "修改文件内容"),
    ),
    "grep": CapabilityMetadata(
        name="grep",
        description=GrepTool.description,
        aliases=("search_files", "find_text", "正则搜索", "内容搜索"),
        keywords=("grep", "regex", "search", "pattern", "match", "搜索", "查找", "正则", "匹配"),
        examples=("search text across workspace", "find occurrences of symbol", "全文搜索关键字"),
    ),
    "bash": CapabilityMetadata(
        name="bash",
        description=BashTool.description,
        aliases=("shell", "run_command", "terminal", "执行命令", "终端"),
        keywords=("bash", "shell", "command", "run", "pytest", "test", "git", "命令", "运行", "测试"),
        examples=("run unit tests", "execute shell command", "运行测试命令"),
    ),
    "repo_map": CapabilityMetadata(
        name="repo_map",
        description=RepoMapTool.description,
        aliases=("repository_map", "code_map", "仓库地图", "代码结构"),
        keywords=("repo", "map", "architecture", "symbols", "overview", "仓库", "结构", "索引"),
        examples=("generate repository map", "查看代码结构概览"),
    ),
    "symbol_outline": CapabilityMetadata(
        name="symbol_outline",
        description=SymbolOutlineTool.description,
        aliases=("outline", "list_symbols", "符号大纲"),
        keywords=("symbol", "outline", "class", "function", "ast", "符号", "大纲", "函数"),
        examples=("list functions in file", "查看文件符号列表"),
    ),
    "find_references": CapabilityMetadata(
        name="find_references",
        description=FindReferencesTool.description,
        aliases=("references", "callers", "查找引用"),
        keywords=("references", "definition", "usage", "symbol", "callers", "引用", "定义", "调用方"),
        examples=("find callers of function", "查找函数被哪里调用"),
    ),
    "update_plan": CapabilityMetadata(
        name="update_plan",
        description=UpdatePlanTool.description,
        aliases=("plan", "set_plan", "更新计划", "任务计划"),
        keywords=("plan", "steps", "roadmap", "checklist", "计划", "步骤", "规划"),
        examples=("publish execution plan", "制定分步执行计划"),
    ),
    "session_recall": CapabilityMetadata(
        name="session_recall",
        description=SessionRecallTool.description,
        aliases=("recall", "history_search", "会话回忆", "历史检索"),
        keywords=("recall", "history", "compacted", "truncated", "entry_id", "历史", "回忆", "原文"),
        examples=("recall truncated output", "检索压缩前的历史记录"),
    ),
    "skill_load": CapabilityMetadata(
        name="skill_load",
        description=SkillLoadTool.description,
        aliases=("load_skill", "加载技能", "读取技能"),
        keywords=("skill", "instructions", "guide", "playbook", "技能", "指南", "规范"),
        examples=("load skill instructions", "加载技能正文"),
    ),
    "skill_read_resource": CapabilityMetadata(
        name="skill_read_resource",
        description=SkillReadResourceTool.description,
        aliases=("read_skill_resource", "技能资源", "读取技能附件"),
        keywords=("skill", "resource", "reference", "template", "技能", "参考", "模板"),
        examples=("read skill template", "读取技能参考文件"),
    ),
}


@dataclass(frozen=True, slots=True)
class GeneralAgentConfig:
    """Declarative assembly config for the minimal, on-demand General Agent."""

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
    # Always-on governance
    policy_guard: WorkspacePolicyGuard | None = None
    approval_callback: ApprovalCallback | None = None
    plan_mode: bool = False
    checkpoint_manager: CheckpointManager | None = None
    sandbox: SandboxBackend | None = None
    enable_diagnostics: bool = True
    # Optional capabilities (deferred by default unless listed in `pinned_tools`)
    skill_registry: SkillRegistry | None = None
    plan_tracker: PlanTracker | None = None
    pinned_tools: Collection[str] = ()
    extra_tools: Sequence[AgentTool] = ()
    extra_plugins: Sequence[CapabilityPlugin] = ()
    deferred_tools: Sequence[AgentTool] = ()
    lazy_capabilities: Sequence[LazyCapability] = ()
    lazy_mcp_servers: Sequence[LazyMCPServerSpec] = ()
    extra_skills: Sequence[SkillCapabilityEntry] = ()
    capability_metadata: Mapping[str, CapabilityMetadata] | None = None
    allowed_capabilities: Callable[[str], bool] | None = None
    scope_filter: ScopeFilter | None = None
    enable_write_tools: bool = True
    enable_search_tools: bool = True
    enable_semantic_tools: bool = True
    enable_shell: bool = True
    enable_plan_tool: bool = True
    enable_session_recall: bool = True
    enable_multi_agent: bool = False
    role_registry: RoleRegistry | None = None
    subagent_event_sink: SubagentEventSink | None = None
    # Context & hooks
    context_engine: ContextEngine | None = None
    context_policy: ContextPolicy | None = compaction_only
    compaction_settings: CompactionSettings | None = field(
        default_factory=lambda: CompactionSettings(target_ratio=0.35, guard_window=True)
    )
    prefix_config: PrefixLayoutConfig | None = None
    summary_model: ModelSpec | None = None
    hooks: Sequence[HarnessHook] = ()
    build_request: BuildRequestHook | None = None
    before_tool_call: BeforeToolCallHook | None = None
    after_tool_call: AfterToolCallHook | None = None
    usage_ledger: UsageLedger | None = None
    trace: TraceRecorder | None = None


@dataclass(frozen=True, slots=True)
class AssembledGeneralAgent:
    """Result of assembling the general-purpose on-demand AgentSession."""

    session: AgentSession
    capability_registry: CapabilityRegistry
    plan_tracker: PlanTracker
    policy_guard: WorkspacePolicyGuard
    checkpoint_manager: CheckpointManager
    profile_name: str = "general"
    plugins: tuple[str, ...] = ()
    resident_tools: tuple[str, ...] = ()
    orchestrator: SubagentOrchestrator | None = None
    builtin_init_counts: dict[str, int] = field(default_factory=dict)


def build_general_agent(config: GeneralAgentConfig) -> AssembledGeneralAgent:
    """
    Assemble a domain-neutral general agent with minimal resident tools (`read`,
    `search_capabilities`, `invoke_capability`, plus explicit host pins/`extra_tools`).

    Governance (`WorkspacePolicyGuard`, `CheckpointManager`, `DiffDiagnosticsPlugin`,
    compaction, budgets, tracing, and recovery) is always enforced by the runtime.
    """
    root = Path(config.cwd).resolve()
    session_mgr = config.session or SessionManager.in_memory(cwd=str(root))
    policy_guard = (
        config.policy_guard
        if config.policy_guard is not None
        else WorkspacePolicyGuard(
            root,
            approval_callback=config.approval_callback,
            plan_mode=config.plan_mode,
        )
    )
    checkpoint_mgr = (
        config.checkpoint_manager if config.checkpoint_manager is not None else CheckpointManager(root)
    )
    tracker = config.plan_tracker if config.plan_tracker is not None else PlanTracker()

    pinned = set(config.pinned_tools)
    extra_tool_names = {t.name for t in config.extra_tools}
    explicit_deferred_names = {t.name for t in config.deferred_tools} | {c.name for c in config.lazy_capabilities}
    init_counts: dict[str, int] = {}

    def _counted(name: str, builder: Callable[[], AgentTool]) -> Callable[[], AgentTool]:
        def _factory() -> AgentTool:
            init_counts[name] = init_counts.get(name, 0) + 1
            return builder()

        return _factory

    # Build candidate built-in lazy specs; pinned ones move to resident_extra.
    resident_extra: list[AgentTool] = []
    lazy_specs: list[LazyCapability] = []

    def _add_builtin(
        name: str,
        description: str,
        parameters: dict[str, Any],
        side_effect: Any,
        builder: Callable[[], AgentTool],
        *,
        owner: str = "builtin",
    ) -> None:
        if name in extra_tool_names or name in explicit_deferred_names:
            return
        if name in pinned:
            resident_extra.append(_counted(name, builder)())
            return
        lazy_specs.append(
            LazyCapability(
                name=name,
                description=description,
                parameters=dict(parameters),
                factory=_counted(name, builder),
                kind="plugin",
                side_effect=side_effect,
                metadata=BUILTIN_CAPABILITY_METADATA.get(name),
                owner=owner,
            )
        )

    if config.enable_write_tools:
        _add_builtin(
            WriteTool.name,
            WriteTool.description,
            WriteTool.parameters,
            WriteTool.side_effect,
            lambda: WriteTool(root, enable_diagnostics=False),
            owner="filesystem",
        )
        _add_builtin(
            EditTool.name,
            EditTool.description,
            EditTool.parameters,
            EditTool.side_effect,
            lambda: EditTool(root, enable_diagnostics=False),
            owner="filesystem",
        )
    if config.enable_search_tools:
        _add_builtin(
            GrepTool.name,
            GrepTool.description,
            GrepTool.parameters,
            GrepTool.side_effect,
            lambda: GrepTool(root),
            owner="code_search",
        )
    if config.enable_semantic_tools:
        _add_builtin(
            RepoMapTool.name,
            RepoMapTool.description,
            RepoMapTool.parameters,
            RepoMapTool.side_effect,
            lambda: RepoMapTool(root),
            owner="code_search",
        )
        _add_builtin(
            SymbolOutlineTool.name,
            SymbolOutlineTool.description,
            SymbolOutlineTool.parameters,
            SymbolOutlineTool.side_effect,
            lambda: SymbolOutlineTool(root),
            owner="code_search",
        )
        _add_builtin(
            FindReferencesTool.name,
            FindReferencesTool.description,
            FindReferencesTool.parameters,
            FindReferencesTool.side_effect,
            lambda: FindReferencesTool(root),
            owner="code_search",
        )
    if config.enable_shell:
        _add_builtin(
            BashTool.name,
            BashTool.description,
            BashTool.parameters,
            BashTool.side_effect,
            lambda: BashTool(root, sandbox=config.sandbox),
            owner="shell",
        )
    if config.enable_plan_tool:
        _add_builtin(
            UpdatePlanTool.name,
            UpdatePlanTool.description,
            UpdatePlanTool.parameters,
            UpdatePlanTool.side_effect,
            lambda: UpdatePlanTool(tracker),
            owner="plan",
        )
    if config.enable_session_recall:
        _add_builtin(
            SessionRecallTool.name,
            SessionRecallTool.description,
            SessionRecallTool.parameters,
            SessionRecallTool.side_effect,
            lambda: SessionRecallTool(session_mgr),
            owner="session_recall",
        )
    resolved_skill_registry = config.skill_registry if config.skill_registry is not None else SkillRegistry()
    _add_builtin(
        SkillLoadTool.name,
        SkillLoadTool.description,
        SkillLoadTool.parameters,
        SkillLoadTool.side_effect,
        lambda _sr=resolved_skill_registry: SkillLoadTool(_sr),
        owner="skills",
    )
    _add_builtin(
        SkillReadResourceTool.name,
        SkillReadResourceTool.description,
        SkillReadResourceTool.parameters,
        SkillReadResourceTool.side_effect,
        lambda _sr=resolved_skill_registry: SkillReadResourceTool(_sr),
        owner="skills",
    )

    lazy_specs.extend(config.lazy_capabilities)

    merged_meta: dict[str, CapabilityMetadata] = dict(BUILTIN_CAPABILITY_METADATA)
    if config.capability_metadata:
        merged_meta.update(config.capability_metadata)

    plugins: list[CapabilityPlugin] = [
        FileSystemPlugin(allow_write=False, enable_inline_diagnostics=False),
        WorkspaceAccessPlugin(policy_guard),
        FileCheckpointPlugin(checkpoint_mgr),
    ]
    if config.enable_diagnostics:
        plugins.append(DiffDiagnosticsPlugin())
    if config.enable_multi_agent and config.role_registry is not None:
        plugins.append(
            MultiAgentPlugin(
                role_registry=config.role_registry,
                event_sink=config.subagent_event_sink,
            )
        )

    has_external_discovery = any(isinstance(p, CapabilityDiscoveryPlugin) for p in config.extra_plugins)
    if not has_external_discovery:
        plugins.append(
            CapabilityDiscoveryPlugin(
                config.deferred_tools,
                allowed=config.allowed_capabilities,
                metadata=merged_meta,
                lazy_capabilities=lazy_specs,
                skills=config.extra_skills,
                skill_registry=resolved_skill_registry,
                lazy_mcp_servers=config.lazy_mcp_servers,
                scope_filter=config.scope_filter,
            )
        )
    plugins.extend(config.extra_plugins)

    extra_hooks: list[HarnessHook] = list(config.hooks)
    if not any(h.name == "plan_restore" for h in extra_hooks):
        extra_hooks.append(tracker.create_hook())

    profile = AgentProfile(
        name="general",
        system_prompt=config.system_prompt if config.system_prompt is not None else GENERAL_SYSTEM_PROMPT,
        plugins=tuple(plugins),
        context_policy=config.context_policy,
        compaction_settings=config.compaction_settings
        or CompactionSettings(target_ratio=0.35, guard_window=True),
        prefix_config=config.prefix_config,
        cache_retention=config.cache_retention,
        thinking_level=config.thinking_level,
        tool_execution_mode=config.tool_execution_mode,
        max_turns=config.max_turns,
        budget_config=config.budget_config,
        retry_config=config.retry_config,
        fallback_models=tuple(config.fallback_models),
        summary_model=config.summary_model,
    )

    assembled = assemble_agent(
        profile,
        cwd=root,
        model=config.model,
        session=session_mgr,
        registry=config.registry,
        api_key=config.api_key,
        context_engine=config.context_engine,
        extra_tools=[*resident_extra, *config.extra_tools],
        extra_hooks=extra_hooks,
        approval_callback=config.approval_callback,
        build_request=config.build_request,
        before_tool_call=config.before_tool_call,
        after_tool_call=config.after_tool_call,
        usage_ledger=config.usage_ledger,
        trace=config.trace,
    )
    assembled.session.plan_tracker = tracker
    assembled.session.skill_registry = resolved_skill_registry

    router = assembled.session.tool_router
    if not isinstance(router, CapabilityRegistry):
        raise RuntimeError("General agent requires a CapabilityRegistry tool router.")

    return AssembledGeneralAgent(
        session=assembled.session,
        capability_registry=router,
        plan_tracker=tracker,
        policy_guard=policy_guard,
        checkpoint_manager=checkpoint_mgr,
        profile_name=assembled.profile_name,
        plugins=assembled.plugins,
        resident_tools=tuple(t.name for t in assembled.session.tools),
        orchestrator=assembled.orchestrator,
        builtin_init_counts=init_counts,
    )
