"""Static AST and runtime boundary tests enforcing unidirectional Kernel <- Plugins <- Profiles layering."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    DEFAULT_KERNEL_SYSTEM_PROMPT,
    AgentSession,
    AgentToolResult,
    is_read_only_tool,
    tool_side_effect,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    UserMessage,
)
from stratum.context import (
    DEFAULT_SUMMARY_POLICY,
    CompactionSettings,
    prepare_compaction,
    run_compaction,
)
from stratum.session import SessionManager

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "stratum"

KERNEL_MODULES: tuple[str, ...] = (
    "agent/loop.py",
    "agent/runtime.py",
    "agent/inbox.py",
    "agent/jobs.py",
    "agent/background.py",
    "agent/resume.py",
    "agent/hooks.py",
    "agent/catalog.py",
    "agent/child_channel.py",
    "agent/supervisor.py",
    "agent/multi_agent.py",
    "agent/contracts.py",
    "agent/types.py",
    "agent/budget.py",
    "agent/trace.py",
    "agent/context_policy.py",
    "context/engine.py",
    "context/compaction.py",
    "context/policies.py",
    "context/prefix_builder.py",
    "context/token_counter.py",
    "context/window.py",
    "context/cache_stats.py",
    "session/store.py",
    "session/branch.py",
    "session/entries.py",
    "session/run.py",
)

FORBIDDEN_KERNEL_IMPORTS: tuple[str, ...] = (
    "stratum.plugins",
    "stratum.workflow",
    "stratum.profiles",
    "stratum.codeintel",
    "stratum.tools",
    "stratum.policy",
    "stratum.recovery",
    "stratum.skills",
    "stratum.mcp",
    "stratum.rag",
    "stratum.resources",
    "stratum.experts",
)


def _imported_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


@pytest.mark.parametrize("rel_path", KERNEL_MODULES)
def test_kernel_modules_have_zero_upward_or_domain_imports(rel_path: str) -> None:
    """Unidirectional invariant: Kernel modules never import Plugins, Profiles, or domain subsystems."""
    path = SRC_ROOT / rel_path
    assert path.is_file(), f"Missing kernel module: {path}"
    imports = _imported_modules(path)
    violations = [
        imp
        for imp in sorted(imports)
        if any(imp == bad or imp.startswith(bad + ".") for bad in FORBIDDEN_KERNEL_IMPORTS)
    ]
    assert violations == [], f"Kernel module {rel_path} violates layer boundaries: {violations}"


@pytest.mark.asyncio
async def test_bare_kernel_session_is_domain_neutral_and_fail_closed() -> None:
    """Bare AgentSession has neutral identity, neutral summary semantics, no RepoMap, and fail-closed tool metadata."""
    model = ModelSpec("faux", "kernel-neutral", "faux", context_window=32_000, max_output_tokens=2_048)

    class _UndeclaredTool:
        name = "mystery_action"
        description = "An action without explicit side_effect metadata."
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        async def execute(self, args: dict[str, Any], *, cancel_event=None) -> AgentToolResult:
            del args, cancel_event
            return AgentToolResult.text("ran")

    tool = _UndeclaredTool()
    assert tool_side_effect(tool) == "mutating"
    assert is_read_only_tool(tool) is False
    assert tool_side_effect(None) == "mutating"

    session = SessionManager.in_memory()
    agent = AgentSession(model=model, session=session, tools=[tool])

    # Neutral default identity (no Coding wording)
    assert agent.static_system_prompt == DEFAULT_KERNEL_SYSTEM_PROMPT
    assert "coding agent" not in agent.static_system_prompt.lower()
    assert agent.inject_repo_map is False
    assert agent.context_engine.summary_policy == DEFAULT_SUMMARY_POLICY

    # Neutral compaction produces zero Coding tags (<read-files>, <modified-files>, <repository_map>)
    session.append_message(UserMessage("Inspect artifact A"))
    session.append_message(
        AssistantMessage(
            content=(ToolCallContent(id="c1", name="read", arguments={"path": "secret.py"}),),
            provider="faux",
            model="kernel-neutral",
            api="faux",
            stop_reason="tool_use",
        )
    )
    session.append_message(
        AssistantMessage(
            content=(TextContent("Done with A"),),
            provider="faux",
            model="kernel-neutral",
            api="faux",
            stop_reason="stop",
        )
    )
    session.append_message(UserMessage("Continue to B"))

    prep = prepare_compaction(session.get_branch(), CompactionSettings(keep_recent_tokens=10))
    assert prep is not None
    assert prep.domain_state == {}

    reg = ProviderRegistry()
    reg.register(
        "faux",
        FauxProvider(
            [
                AssistantMessage(
                    content=(TextContent("## Goal\nProcess A.\n## Progress\nDone.\n## Next Steps\nContinue to B."),),
                    provider="faux",
                    model="kernel-neutral",
                    api="faux",
                    stop_reason="stop",
                )
            ]
        ),
    )
    res = await run_compaction(prep, model=model, registry=reg, settings=CompactionSettings(keep_recent_tokens=10))
    assert "<read-files>" not in res.summary
    assert "<modified-files>" not in res.summary
    assert "<repository_map>" not in res.summary
    assert res.details["summary_policy"] == "default"
