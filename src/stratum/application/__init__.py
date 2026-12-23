"""Shared application assembly layer for Stratum hosts (CLI, Web, Desktop)."""

from .capabilities import ResolvedCapabilities, resolve_capabilities
from .factory import (
    AgentFactory,
    BuiltAgent,
    BuiltGeneralAgent,
    CodingAgentBuilder,
    build_coding_config,
)
from .options import (
    BUILTIN_RAG_CAPABILITY_METADATA,
    BUILTIN_RAG_READ_ONLY_TOOL_NAMES,
    BUILTIN_RAG_READ_ONLY_TOOLS,
    BUILTIN_RAG_SERVER_NAME,
    COMPACTION_POLICIES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MCP_LOADING,
    AgentOptions,
    CompactionPolicyName,
    MCPLoadingMode,
    MemoryMode,
    RagOptions,
    SandboxMode,
    WorkflowOptions,
)
from .resources import WorkspaceResources

__all__ = [
    "BUILTIN_RAG_CAPABILITY_METADATA",
    "BUILTIN_RAG_READ_ONLY_TOOLS",
    "BUILTIN_RAG_READ_ONLY_TOOL_NAMES",
    "BUILTIN_RAG_SERVER_NAME",
    "COMPACTION_POLICIES",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MCP_LOADING",
    "AgentFactory",
    "AgentOptions",
    "BuiltAgent",
    "BuiltGeneralAgent",
    "CodingAgentBuilder",
    "CompactionPolicyName",
    "MCPLoadingMode",
    "MemoryMode",
    "RagOptions",
    "ResolvedCapabilities",
    "SandboxMode",
    "WorkflowOptions",
    "WorkspaceResources",
    "build_coding_config",
    "resolve_capabilities",
]
