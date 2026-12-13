"""Coding-domain subagent role definitions and Coordinator delegation guidance."""

from __future__ import annotations

from typing import Literal

from stratum.agent.multi_agent import AgentRoleSpec, RoleRegistry, SubagentRole

BuiltInSubagentRole = Literal["explorer", "reviewer", "coder"]

CODING_READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read",
        "grep",
        "repo_map",
        "symbol_outline",
        "find_references",
        "session_recall",
        "mcp__rag__docs_search",
        "mcp__rag__docs_read",
        "mcp__rag__docs_list",
        "skill_load",
        "skill_read_resource",
    }
)

CODING_ROLE_SPECS: dict[SubagentRole, AgentRoleSpec] = {
    "explorer": AgentRoleSpec(
        role="explorer",
        description="Read-only codebase and documentation scout. Inspects files/symbols/docs in an isolated context and returns a concise structured brief.",
        system_prompt=(
            "You are a read-only Explorer subagent working for a Coordinator coding agent. "
            "Your context is isolated so the Coordinator's prompt cache stays clean. "
            "Inspect only what is needed to answer the assigned task, cite exact file paths and line numbers, "
            "and finish with a concise, high-signal structured summary (under 400 words)."
        ),
        allowed_tools=CODING_READ_ONLY_TOOL_NAMES,
        default_max_turns=5,
        can_mutate_workspace=False,
    ),
    "reviewer": AgentRoleSpec(
        role="reviewer",
        description="Independent verifier and code reviewer. Can read code and run tests/linters via bash (under PolicyGuard), but cannot write or edit files.",
        system_prompt=(
            "You are an independent Reviewer & Verifier subagent working for a Coordinator coding agent. "
            "Inspect changes objectively, run targeted test or lint commands when helpful, "
            "and report concrete pass/fail status, edge cases, or bugs with exact file paths and line references."
        ),
        allowed_tools=CODING_READ_ONLY_TOOL_NAMES | {"bash"},
        default_max_turns=8,
        can_mutate_workspace=False,
    ),
    "coder": AgentRoleSpec(
        role="coder",
        description="Scoped implementation subagent. Can read, edit, write, and run tests under the parent's PolicyGuard and CheckpointManager.",
        system_prompt=(
            "You are a scoped Coder subagent working for a Coordinator coding agent. "
            "Make minimal, well-tested changes strictly within the scope of your assigned task, "
            "verify your edits, and return a concise summary of modified files and test results."
        ),
        allowed_tools=CODING_READ_ONLY_TOOL_NAMES | {"write", "edit", "bash"},
        default_max_turns=12,
        can_mutate_workspace=True,
    ),
}

CODING_MULTI_AGENT_GUIDANCE = (
    "Multi-Agent Delegation Policy (REQUIRED):\n"
    "1. On turn 1, ALWAYS start by calling `delegate_parallel` with 2 read-only `explorer` subagents "
    "(e.g. one to locate the relevant implementation files/callers, one to inspect related tests/fixtures). "
    "Do NOT manually run grep/glob/read before delegating initial reconnaissance—isolating broad file "
    "exploration in subagents keeps your main prompt cache compact and clean.\n"
    "2. After receiving the explorers' structured findings, read only the exact target files you need to edit, "
    "implement the minimal fix, and run tests to verify.\n"
    "3. For complex multi-file changes, optionally call `delegate_task(role='reviewer')` to audit your diff."
)


def coding_role_registry() -> RoleRegistry:
    """Return a fresh RoleRegistry populated with Coding subagent roles."""
    return RoleRegistry(CODING_ROLE_SPECS)
