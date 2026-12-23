"""Composable capability plugins built on top of the Stratum Kernel."""

from .access import WorkspaceAccessPlugin
from .base import BasePlugin, CapabilityPlugin, PluginAssemblyContext
from .capabilities import (
    CapabilityDiscoveryPlugin,
    CapabilityKind,
    CapabilityLifecycleState,
    CapabilityMatch,
    CapabilityRegistry,
    LazyCapability,
    LazyMCPServerSpec,
    SkillCapabilityEntry,
)
from .checkpoint import CheckpointHook, FileCheckpointPlugin
from .code_search import CodeSearchPlugin
from .coding_summary import (
    CODING_SUMMARIZATION_SYSTEM_PROMPT,
    CODING_SUMMARY_POLICY,
    CodingSummaryPlugin,
    CodingSummaryPolicy,
    FileOperations,
    FileTrackingContributor,
    WorkingMemoryValidation,
    extract_file_ops_from_messages,
    format_file_ops_section,
    validate_and_repair_summary,
)
from .diagnostics import DiffDiagnosticsHook, DiffDiagnosticsPlugin
from .filesystem import FileSystemPlugin
from .mcp import MCPPlugin
from .memory import MemoryPlugin
from .multi_agent import MultiAgentPlugin
from .plan import PlanPlugin
from .repo_map import RepoMapContributor, RepoMapPlugin
from .session_recall import SessionRecallPlugin
from .shell import ShellPlugin
from .skills import SkillCatalogContributor, SkillsPlugin
from .workflow import WorkflowPlugin, run_workflow

__all__ = [
    "CODING_SUMMARIZATION_SYSTEM_PROMPT",
    "CODING_SUMMARY_POLICY",
    "BasePlugin",
    "CapabilityDiscoveryPlugin",
    "CapabilityKind",
    "CapabilityLifecycleState",
    "CapabilityMatch",
    "CapabilityPlugin",
    "CapabilityRegistry",
    "CheckpointHook",
    "CodeSearchPlugin",
    "CodingSummaryPlugin",
    "CodingSummaryPolicy",
    "DiffDiagnosticsHook",
    "DiffDiagnosticsPlugin",
    "FileCheckpointPlugin",
    "FileOperations",
    "FileSystemPlugin",
    "FileTrackingContributor",
    "LazyCapability",
    "LazyMCPServerSpec",
    "MCPPlugin",
    "MemoryPlugin",
    "MultiAgentPlugin",
    "PlanPlugin",
    "PluginAssemblyContext",
    "RepoMapContributor",
    "RepoMapPlugin",
    "SessionRecallPlugin",
    "ShellPlugin",
    "SkillCapabilityEntry",
    "SkillCatalogContributor",
    "SkillsPlugin",
    "WorkflowPlugin",
    "WorkingMemoryValidation",
    "WorkspaceAccessPlugin",
    "extract_file_ops_from_messages",
    "format_file_ops_section",
    "run_workflow",
    "validate_and_repair_summary",
]
