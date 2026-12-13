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

__all__ = [
    "CODE_REVIEWER_SYSTEM_PROMPT",
    "CODING_MULTI_AGENT_GUIDANCE",
    "CODING_READ_ONLY_TOOL_NAMES",
    "CODING_ROLE_SPECS",
    "CODING_SYSTEM_PROMPT",
    "REPO_EXPLORER_SYSTEM_PROMPT",
    "AgentProfile",
    "AssembledAgent",
    "BuiltInSubagentRole",
    "CodingProfile",
    "assemble_agent",
    "coding_role_registry",
]
