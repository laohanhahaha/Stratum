"""Tests for CodingProfile variants (full Coding Agent, Code Reviewer, Repo Explorer) and dynamic RoleRegistry schemas."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import AgentRoleSpec, CodingAgentConfig, build_coding_agent
from stratum.ai import ModelSpec
from stratum.plugins import CODING_SUMMARY_POLICY, DiffDiagnosticsHook
from stratum.profiles import CodingProfile, assemble_agent, coding_role_registry
from stratum.recovery import CheckpointManager


def _model() -> ModelSpec:
    return ModelSpec("faux", "coding-profile-test", "faux", context_window=64_000, max_output_tokens=2_048)


def test_coding_profile_intra_domain_capability_matrix(tmp_path: Path) -> None:
    """Same Coding capability set composes cleanly into Coding Agent, Code Reviewer, and Repo Explorer."""
    (tmp_path / "main.py").write_text("def hello() -> str:\n    return 'world'\n", encoding="utf-8")

    # 1. Full Coding Agent via canonical facade
    full = build_coding_agent(
        CodingAgentConfig(
            cwd=tmp_path,
            model=_model(),
            inject_repo_map=True,
            enable_diagnostics=True,
            enable_multi_agent=True,
            checkpoint_manager=CheckpointManager(tmp_path),
        )
    )
    full_tools = {t.name for t in full.session.tools}
    assert {"read", "write", "edit", "bash", "grep", "repo_map", "symbol_outline", "find_references", "session_recall", "delegate_task", "delegate_parallel"}.issubset(full_tools)
    assert full.session.inject_repo_map is True
    assert full.session.context_engine.summary_policy == CODING_SUMMARY_POLICY
    assert isinstance(full.session.hooks.get("diff_diagnostics"), DiffDiagnosticsHook)
    assert full.session.hooks.get("checkpoint") is not None
    assert full.orchestrator is not None
    assert full.profile_name == "coding"

    # 2. Code Reviewer variant: read + search + shell + RepoMap, NO write/edit, NO checkpoint, NO diagnostics
    reviewer_assembled = assemble_agent(
        CodingProfile.reviewer(inject_repo_map=True, enable_shell=True, enable_multi_agent=False),
        cwd=tmp_path,
        model=_model(),
    )
    reviewer_tools = {t.name for t in reviewer_assembled.session.tools}
    assert {"read", "grep", "repo_map", "symbol_outline", "find_references", "bash", "session_recall"}.issubset(reviewer_tools)
    assert {"write", "edit", "delegate_task", "delegate_parallel"}.isdisjoint(reviewer_tools)
    assert reviewer_assembled.session.inject_repo_map is True
    assert reviewer_assembled.session.hooks.get("checkpoint") is None
    assert reviewer_assembled.session.hooks.get("diff_diagnostics") is None
    assert reviewer_assembled.profile_name == "coding.reviewer"

    # 3. Repo Explorer variant: read + search + RepoMap ONLY, NO write/edit/bash/delegation
    explorer_assembled = assemble_agent(
        CodingProfile.explorer(inject_repo_map=True),
        cwd=tmp_path,
        model=_model(),
    )
    explorer_tools = {t.name for t in explorer_assembled.session.tools}
    assert {"read", "grep", "repo_map", "symbol_outline", "find_references", "session_recall"}.issubset(explorer_tools)
    assert {"write", "edit", "bash", "delegate_task", "delegate_parallel"}.isdisjoint(explorer_tools)
    assert explorer_assembled.session.inject_repo_map is True
    assert explorer_assembled.session.hooks.get("checkpoint") is None
    assert explorer_assembled.session.hooks.get("diff_diagnostics") is None
    assert explorer_assembled.profile_name == "coding.explorer"


def test_configured_roles_drive_delegation_tool_schemas(tmp_path: Path) -> None:
    """Both delegation tools advertise custom roles registered before assembly."""
    registry = coding_role_registry()
    registry.register(
        AgentRoleSpec(
            role="perf_profiler",
            description="Profiles hot paths without mutating repository files.",
            system_prompt="You are a read-only Performance Profiler subagent.",
            allowed_tools=frozenset({"read", "grep", "bash"}),
            default_max_turns=4,
            can_mutate_workspace=False,
        )
    )
    assembled = build_coding_agent(
        CodingAgentConfig(
            cwd=tmp_path,
            model=_model(),
            enable_multi_agent=True,
            role_registry=registry,
        )
    )
    schemas = {s.name: s for s in assembled.session.tool_schemas()}
    task_enum = schemas["delegate_task"].parameters["properties"]["role"]["enum"]
    parallel_enum = schemas["delegate_parallel"].parameters["properties"]["tasks"]["items"]["properties"]["role"]["enum"]

    assert task_enum == ["explorer", "reviewer", "coder", "perf_profiler"]
    assert parallel_enum == ["explorer", "reviewer", "coder", "perf_profiler"]
    assert "perf_profiler (read-only)" in schemas["delegate_task"].description


async def test_role_changes_apply_only_to_new_assemblies(tmp_path: Path) -> None:
    registry = coding_role_registry()
    config = CodingAgentConfig(cwd=tmp_path, model=_model(), role_registry=registry)
    original = build_coding_agent(config)
    assert original.orchestrator is not None
    active = original.orchestrator.role_registry
    assert original.session.active_role_registry() is active
    custom = AgentRoleSpec(role="editorial", description="Reviews prose.", system_prompt="Review prose.")
    registry.register(custom)
    registry.unregister("coder")
    rebuilt = build_coding_agent(config)
    assert rebuilt.orchestrator is not None
    assert active.names() == ("explorer", "reviewer", "coder")
    assert rebuilt.orchestrator.role_registry.names() == ("explorer", "reviewer", "editorial")
    for agent, roles, excluded in (
        (original.session, active, "editorial"),
        (rebuilt.session, rebuilt.orchestrator.role_registry, "coder"),
    ):
        schemas = {schema.name: schema for schema in agent.tool_schemas()}
        single = schemas["delegate_task"]
        parallel = schemas["delegate_parallel"]
        assert single.parameters["properties"]["role"]["enum"] == list(roles.names())
        assert parallel.parameters["properties"]["tasks"]["items"]["properties"]["role"]["enum"] == list(roles.names())
        assert roles.render_directory() in single.description
        assert roles.render_directory() in parallel.description
        assert roles.render_directory() in agent.static_system_prompt
        delegate = agent.get_tool("delegate_task")
        assert delegate is not None
        result = await delegate.execute({"role": excluded, "task": "Check the draft"})
        assert result.is_error and f"Invalid role '{excluded}'" in result.content[0].text
        await agent.aclose()


def test_active_role_registry_rejects_edits_but_allows_a_new_configuration(tmp_path: Path) -> None:
    assembled = build_coding_agent(CodingAgentConfig(cwd=tmp_path, model=_model()))
    assert assembled.orchestrator is not None
    active = assembled.orchestrator.role_registry
    replacement = AgentRoleSpec(role="coder", description="Read only", system_prompt="Review only.")
    with pytest.raises(RuntimeError, match="frozen"):
        active.register(replacement)
    with pytest.raises(RuntimeError, match="frozen"):
        active.unregister("coder")
    updated = active.copy()
    updated.register(replacement)
    assert updated.get("coder") is replacement
    assert active.get("coder") != replacement
