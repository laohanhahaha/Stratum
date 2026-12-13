"""Tests for the shared coding agent assembly."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import (
    CodingAgentConfig,
    DiffDiagnosticsHook,
    SubagentTaskSpec,
    build_coding_agent,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    compute_usage,
)
from stratum.codeintel import diagnostics as diagnostics_mod
from stratum.recovery import CheckpointManager
from stratum.tools import EditTool, WriteTool


def _make_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="assembly-test",
        api="faux",
        context_window=64_000,
        max_output_tokens=2_048,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_diagnostics", [True, False])
async def test_unified_coding_assembly_runs_consistent_diagnostics_for_parent_and_coder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_diagnostics: bool,
) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    diag_calls: list[str] = []
    real_run_diag = diagnostics_mod.run_post_edit_diagnostics

    async def _counting_diag(cwd: Path, abs_path: Path, rel_path: str, **kwargs: object):
        diag_calls.append(rel_path)
        return await real_run_diag(cwd, abs_path, rel_path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("stratum.plugins.diagnostics.run_post_edit_diagnostics", _counting_diag)
    monkeypatch.setattr("stratum.tools.edit.run_post_edit_diagnostics", _counting_diag)
    monkeypatch.setattr("stratum.tools.write.run_post_edit_diagnostics", _counting_diag)

    explorer_tools: set[str] = set()
    reviewer_tools: set[str] = set()

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last_msg = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=50, output_tokens=15)

        if "Explorer subagent" in sys_text:
            explorer_tools.update(t.name for t in req.tools)
            return AssistantMessage(
                content=(TextContent(text="Explored."),),
                provider="faux",
                model="assembly-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )
        if "Reviewer & Verifier subagent" in sys_text:
            reviewer_tools.update(t.name for t in req.tools)
            return AssistantMessage(
                content=(TextContent(text="Reviewed."),),
                provider="faux",
                model="assembly-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )
        if "Coder subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        ToolCallContent(
                            id="child_edit",
                            name="edit",
                            arguments={
                                "path": "calc.py",
                                "old_text": "return a + b + 1",
                                "new_text": "return a + b + 2",
                            },
                        ),
                    ),
                    provider="faux",
                    model="assembly-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="Child edited."),),
                provider="faux",
                model="assembly-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if isinstance(last_msg, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="parent_edit",
                        name="edit",
                        arguments={
                            "path": "calc.py",
                            "old_text": "return a + b",
                            "new_text": "return a + b + 1",
                        },
                    ),
                ),
                provider="faux",
                model="assembly-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Parent edited."),),
            provider="faux",
            model="assembly-test",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))

    assembled = build_coding_agent(
        CodingAgentConfig(
            cwd=tmp_path,
            model=_make_model(),
            registry=reg,
            enable_diagnostics=enable_diagnostics,
            enable_multi_agent=True,
            checkpoint_manager=CheckpointManager(tmp_path),
        )
    )
    agent = assembled.session
    orchestrator = assembled.orchestrator
    assert orchestrator is not None

    # Inline diagnostics on EditTool/WriteTool are always disabled under unified assembly
    edit_tool = agent.get_tool("edit")
    write_tool = agent.get_tool("write")
    assert isinstance(edit_tool, EditTool) and edit_tool.enable_diagnostics is False
    assert isinstance(write_tool, WriteTool) and write_tool.enable_diagnostics is False
    assert ("diff_diagnostics" in agent.hooks.names()) is enable_diagnostics

    # 1. Parent edit
    parent_msgs = await agent.prompt("Edit calc.py").result()
    parent_tool_res = next(m for m in parent_msgs if isinstance(m, ToolResultMessage))
    assert parent_tool_res.details["diagnostics_checked"] is enable_diagnostics
    assert len(diag_calls) == (1 if enable_diagnostics else 0)

    # 2. Mutating coder subagent gets its own DiffDiagnosticsHook instance under the same config
    coder_rec = await orchestrator.run_task(SubagentTaskSpec(role="coder", task="Update calc.py"))
    assert coder_rec.status == "completed"
    assert len(diag_calls) == (2 if enable_diagnostics else 0)

    # 3. Read-only roles remain strictly without write/edit tools
    await orchestrator.run_task(SubagentTaskSpec(role="explorer", task="Inspect calc.py"))
    await orchestrator.run_task(SubagentTaskSpec(role="reviewer", task="Review calc.py"))
    assert {"write", "edit"}.isdisjoint(explorer_tools)
    assert {"write", "edit"}.isdisjoint(reviewer_tools)

    # 4. Resulting file content is identical regardless of diagnostics toggle
    assert target.read_text(encoding="utf-8") == "def add(a: int, b: int) -> int:\n    return a + b + 2\n"


def test_default_coding_assembly_without_inline_diagnostics(tmp_path: Path) -> None:
    agent = build_coding_agent(CodingAgentConfig(cwd=tmp_path, model=_make_model())).session
    assert agent.budget_config.max_turns is None
    edit_tool = agent.get_tool("edit")
    write_tool = agent.get_tool("write")
    assert isinstance(edit_tool, EditTool) and edit_tool.enable_diagnostics is False
    assert isinstance(write_tool, WriteTool) and write_tool.enable_diagnostics is False
    assert isinstance(agent.hooks.get("diff_diagnostics"), DiffDiagnosticsHook)
    assert "multi_agent" in agent.hooks.names()
    assert agent.tool_owner("delegate_task") == "hook:multi_agent"
    assert agent.tool_owner("read") == "host"
