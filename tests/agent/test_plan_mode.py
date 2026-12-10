"""Tests for semi-hard Plan Mode (read-only gate, update_plan tool, and Plan -> Build approval)."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import AgentSession
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    UserMessage,
    compute_usage,
)
from stratum.policy import WorkspacePolicyGuard
from stratum.session import SessionManager
from stratum.tools import PlanTracker, create_default_tools


@pytest.mark.asyncio
async def test_plan_mode_blocks_mutations_until_approved(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("X = 1\n", encoding="utf-8")

    tracker = PlanTracker()
    guard = WorkspacePolicyGuard(tmp_path, plan_mode=True)
    tools = create_default_tools(tmp_path, enable_diagnostics=False, plan_tracker=tracker)

    # Plan Mode blocks write/edit/bash and coder delegation, while allowing read/update_plan
    assert guard.evaluate(ToolCallContent(id="1", name="write", arguments={"path": "app.py"})).decision == "deny"
    assert guard.evaluate(ToolCallContent(id="2", name="edit", arguments={"path": "app.py"})).decision == "deny"
    assert guard.evaluate(ToolCallContent(id="3", name="bash", arguments={"command": "echo hi"})).decision == "deny"
    assert (
        guard.evaluate(ToolCallContent(id="4", name="delegate_task", arguments={"role": "coder", "task": "x"})).decision
        == "deny"
    )
    assert guard.evaluate(ToolCallContent(id="5", name="read", arguments={"path": "app.py"})).decision == "allow"
    assert guard.evaluate(ToolCallContent(id="6", name="update_plan", arguments={"steps": []})).decision == "allow"

    # End-to-end: model tries edit (blocked) + calls update_plan, then succeeds after set_plan_mode(False)
    model = ModelSpec(provider="faux", model_id="plan-test", api="faux", context_window=32_000, max_output_tokens=1024)
    call_count = {"n": 0}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        call_count["n"] += 1
        last = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=60, output_tokens=20)
        if call_count["n"] == 1:
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="tc_edit_blocked",
                        name="edit",
                        arguments={"path": "app.py", "old_text": "X = 1", "new_text": "X = 2"},
                    ),
                    ToolCallContent(
                        id="tc_plan",
                        name="update_plan",
                        arguments={
                            "goal": "Update X to 2",
                            "steps": [
                                {"title": "Inspect app.py", "status": "done"},
                                {"title": "Change X to 2", "status": "pending"},
                            ],
                        },
                    ),
                ),
                provider="faux",
                model="plan-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        if isinstance(last, UserMessage) and "execute" in last.text.lower():
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="tc_edit_ok",
                        name="edit",
                        arguments={"path": "app.py", "old_text": "X = 1", "new_text": "X = 2"},
                    ),
                ),
                provider="faux",
                model="plan-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Done."),),
            provider="faux",
            model="plan-test",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    agent = AgentSession(
        model=model,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=tools,
        registry=reg,
        policy_guard=guard,
        plan_tracker=tracker,
    )

    # Turn in Plan Mode: edit is blocked, plan is recorded
    await agent.prompt("Plan changing X to 2").result()
    assert target.read_text(encoding="utf-8") == "X = 1\n"
    assert tracker.goal == "Update X to 2"
    assert len(tracker.steps) == 2
    assert tracker.approved is False

    # Approve Plan -> Build Mode unlocks edits
    agent.set_plan_mode(False)
    assert agent.plan_mode is False
    assert tracker.approved is True

    await agent.prompt("Execute the approved plan").result()
    assert target.read_text(encoding="utf-8") == "X = 2\n"
