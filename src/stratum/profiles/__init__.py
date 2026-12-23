"""Business profiles composing Stratum Plugins onto the domain-agnostic Stratum Kernel."""

from .base import AgentProfile, AssembledAgent, assemble_agent
from .coding import (
    CODE_REVIEWER_SYSTEM_PROMPT,
    CODING_SYSTEM_PROMPT,
    REPO_EXPLORER_SYSTEM_PROMPT,
    CodingProfile,
)
from .coding_roles import (
    CODING_MULTI_AGENT_GUIDANCE,
    CODING_READ_ONLY_TOOL_NAMES,
    CODING_ROLE_SPECS,
    BuiltInSubagentRole,
    coding_role_registry,
)
from .general import (
    BUILTIN_CAPABILITY_METADATA,
    GENERAL_RESIDENT_TOOLS,
    GENERAL_SYSTEM_PROMPT,
    AssembledGeneralAgent,
    GeneralAgentConfig,
    build_general_agent,
)

__all__ = [
    "BUILTIN_CAPABILITY_METADATA",
    "CODE_REVIEWER_SYSTEM_PROMPT",
    "CODING_MULTI_AGENT_GUIDANCE",
    "CODING_READ_ONLY_TOOL_NAMES",
    "CODING_ROLE_SPECS",
    "CODING_SYSTEM_PROMPT",
    "GENERAL_RESIDENT_TOOLS",
    "GENERAL_SYSTEM_PROMPT",
    "REPO_EXPLORER_SYSTEM_PROMPT",
    "AgentProfile",
    "AssembledAgent",
    "AssembledGeneralAgent",
    "BuiltInSubagentRole",
    "CodingProfile",
    "GeneralAgentConfig",
    "assemble_agent",
    "build_general_agent",
    "coding_role_registry",
]
