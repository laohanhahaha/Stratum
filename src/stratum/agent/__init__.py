"""Stratum Kernel agent execution package (domain-agnostic runtime, loop, hooks, and multi-agent core)."""

from __future__ import annotations

from typing import Any

from .assembly import AssembledCodingAgent, CodingAgentConfig, build_coding_agent
from .budget import BudgetCheckResult, BudgetConfig, BudgetStopReason, BudgetTracker
from .catalog import (
    DEFAULT_RESOURCE_OWNER,
    GuidanceCatalog,
    GuidanceEntry,
    ToolCatalog,
    ToolEntry,
)
from .child_channel import (
    ChannelMessage,
    ChildBinding,
    ChildLifecycleState,
    ChildReportKind,
    ParentChildChannel,
    ParentDirectiveKind,
    ReportParentTool,
)
from .context_policy import (
    ContextPolicy,
    ContextTurn,
    async_compaction,
    compaction_only,
    session_async_compaction,
)
from .contracts import (
    AccessPolicy,
    ApprovalCallback,
    ApprovalRequest,
    RecoveryCheckResult,
    RecoveryVerifier,
    RollbackProvider,
)
from .hooks import (
    BaseHarnessHook,
    CallbackHook,
    ContextGovernanceHook,
    HarnessHook,
    HookExecutionError,
    HookPipeline,
    PolicyHook,
    UsageLedger,
    hook_resource_owner,
)
from .jobs import Job, JobContext, JobExecutor, JobManager, JobStatus
from .loop import agent_loop, run_agent_loop
from .multi_agent import (
    DEFAULT_SCOUT_MODEL_MAP,
    DELEGATION_TOOL_NAMES,
    AgentRoleSpec,
    ChildHooksFactory,
    ChildStatusSnapshot,
    RoleContributorsFactory,
    RoleHooksFactory,
    RoleRegistry,
    SubagentEventSink,
    SubagentOrchestrator,
    SubagentRole,
    SubagentRunRecord,
    SubagentStatus,
    SubagentTaskSpec,
    default_scout_model_for,
)
from .runtime import (
    DEFAULT_KERNEL_SYSTEM_PROMPT,
    AgentSession,
    ContextDiagnosticsSnapshot,
    RuntimeContext,
)
from .supervisor import (
    ManagedProcessRunner,
    ProcessRunResult,
    ProgressTracker,
    SupervisedOutcome,
    SupervisionConfig,
    SupervisionState,
    TaskSupervisor,
    UncertainSideEffectError,
)
from .trace import (
    ActiveSpan,
    BlameCategory,
    SpanKind,
    SpanLayer,
    SpanStatus,
    TraceRecorder,
    TraceSpan,
    TraceSummary,
    analyze_trace,
    format_trace_timeline,
)
from .types import (
    AfterToolCallHook,
    AfterToolCallResult,
    AgentEndEvent,
    AgentEvent,
    AgentEventSink,
    AgentLoopConfig,
    AgentStartEvent,
    AgentTool,
    AgentToolResult,
    AssistantStreamForwardEvent,
    BeforeToolCallHook,
    BeforeToolCallResult,
    BudgetExceededEvent,
    BuildRequestHook,
    MessageEndEvent,
    OnMessageCompleteHook,
    PrepareNextTurnHook,
    ToolDecisionKind,
    ToolExecutionEndEvent,
    ToolExecutionMode,
    ToolExecutionStartEvent,
    ToolSideEffect,
    TurnEndEvent,
    TurnStartEvent,
    is_read_only_tool,
    tool_side_effect,
    tool_to_schema,
)


def __getattr__(name: str) -> Any:
    """Lazy compatibility lookups for symbols moved to `stratum.plugins` and `stratum.profiles`."""
    if name == "DEFAULT_SYSTEM_PROMPT":
        from stratum.profiles.coding import CODING_SYSTEM_PROMPT

        return CODING_SYSTEM_PROMPT
    if name == "DiffDiagnosticsHook":
        from stratum.plugins.diagnostics import DiffDiagnosticsHook

        return DiffDiagnosticsHook
    if name == "CheckpointHook":
        from stratum.plugins.checkpoint import CheckpointHook

        return CheckpointHook
    if name in ("ROLE_SPECS", "READ_ONLY_TOOL_NAMES", "BuiltInSubagentRole"):
        from stratum.profiles import coding_roles

        mapping = {
            "ROLE_SPECS": coding_roles.CODING_ROLE_SPECS,
            "READ_ONLY_TOOL_NAMES": coding_roles.CODING_READ_ONLY_TOOL_NAMES,
            "BuiltInSubagentRole": coding_roles.BuiltInSubagentRole,
        }
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_KERNEL_SYSTEM_PROMPT",
    "DEFAULT_RESOURCE_OWNER",
    "DEFAULT_SCOUT_MODEL_MAP",
    "DELEGATION_TOOL_NAMES",
    "AccessPolicy",
    "ActiveSpan",
    "AfterToolCallHook",
    "AfterToolCallResult",
    "AgentEndEvent",
    "AgentEvent",
    "AgentEventSink",
    "AgentLoopConfig",
    "AgentRoleSpec",
    "AgentSession",
    "AgentStartEvent",
    "AgentTool",
    "AgentToolResult",
    "ApprovalCallback",
    "ApprovalRequest",
    "AssembledCodingAgent",
    "AssistantStreamForwardEvent",
    "BaseHarnessHook",
    "BeforeToolCallHook",
    "BeforeToolCallResult",
    "BlameCategory",
    "BudgetCheckResult",
    "BudgetConfig",
    "BudgetExceededEvent",
    "BudgetStopReason",
    "BudgetTracker",
    "BuildRequestHook",
    "CallbackHook",
    "ChannelMessage",
    "ChildBinding",
    "ChildHooksFactory",
    "ChildLifecycleState",
    "ChildReportKind",
    "ChildStatusSnapshot",
    "CodingAgentConfig",
    "ContextDiagnosticsSnapshot",
    "ContextGovernanceHook",
    "ContextPolicy",
    "ContextTurn",
    "GuidanceCatalog",
    "GuidanceEntry",
    "HarnessHook",
    "HookExecutionError",
    "HookPipeline",
    "Job",
    "JobContext",
    "JobExecutor",
    "JobManager",
    "JobStatus",
    "ManagedProcessRunner",
    "MessageEndEvent",
    "OnMessageCompleteHook",
    "ParentChildChannel",
    "ParentDirectiveKind",
    "PolicyHook",
    "PrepareNextTurnHook",
    "ProcessRunResult",
    "ProgressTracker",
    "RecoveryCheckResult",
    "RecoveryVerifier",
    "ReportParentTool",
    "RoleContributorsFactory",
    "RoleHooksFactory",
    "RoleRegistry",
    "RollbackProvider",
    "RuntimeContext",
    "SpanKind",
    "SpanLayer",
    "SpanStatus",
    "SubagentEventSink",
    "SubagentOrchestrator",
    "SubagentRole",
    "SubagentRunRecord",
    "SubagentStatus",
    "SubagentTaskSpec",
    "SupervisedOutcome",
    "SupervisionConfig",
    "SupervisionState",
    "TaskSupervisor",
    "ToolCatalog",
    "ToolDecisionKind",
    "ToolEntry",
    "ToolExecutionEndEvent",
    "ToolExecutionMode",
    "ToolExecutionStartEvent",
    "ToolSideEffect",
    "TraceRecorder",
    "TraceSpan",
    "TraceSummary",
    "TurnEndEvent",
    "TurnStartEvent",
    "UncertainSideEffectError",
    "UsageLedger",
    "agent_loop",
    "analyze_trace",
    "async_compaction",
    "build_coding_agent",
    "compaction_only",
    "default_scout_model_for",
    "format_trace_timeline",
    "hook_resource_owner",
    "is_read_only_tool",
    "run_agent_loop",
    "session_async_compaction",
    "tool_side_effect",
    "tool_to_schema",
]
