"""Integration tests for AgentLoop, AgentSession, hooks, and built-in tools using FauxProvider."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentLoopConfig,
    AgentSession,
    AgentToolResult,
    BeforeToolCallResult,
    run_agent_loop,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    compute_usage,
)
from stratum.session import SessionManager
from stratum.tools import create_default_tools


def _faux_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="faux-coder",
        api="faux",
        cost=ModelCost(input=1.0, output=2.0, cache_read=0.1, cache_write=1.0),
    )


@pytest.mark.asyncio
async def test_end_to_end_coding_workflow_with_tools_and_persistence(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    model = _faux_model()
    faux = FauxProvider(
        responses=[
            AssistantMessage(
                content=(
                    TextContent(text="Reading calc.py first."),
                    ToolCallContent(id="tc_1", name="read", arguments={"path": "calc.py"}),
                ),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="tool_use",
                usage=compute_usage(input_tokens=300, output_tokens=20, cost_spec=model.cost),
            ),
            AssistantMessage(
                content=(
                    ToolCallContent(
                        id="tc_2",
                        name="edit",
                        arguments={"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
                    ),
                ),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="tool_use",
                usage=compute_usage(
                    input_tokens=100,
                    cache_read_tokens=300,
                    output_tokens=25,
                    cost_spec=model.cost,
                ),
            ),
            AssistantMessage(
                content=(
                    ToolCallContent(id="tc_3", name="grep", arguments={"pattern": r"return a \+ b"}),
                ),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="tool_use",
                usage=compute_usage(
                    input_tokens=80,
                    cache_read_tokens=400,
                    output_tokens=15,
                    cost_spec=model.cost,
                ),
            ),
            AssistantMessage(
                content=(TextContent(text="Fixed add() in calc.py."),),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="stop",
                usage=compute_usage(
                    input_tokens=60,
                    cache_read_tokens=500,
                    output_tokens=12,
                    cost_spec=model.cost,
                ),
            ),
        ]
    )

    registry = ProviderRegistry()
    registry.register("faux", faux)

    session_file = tmp_path / "sess.jsonl"
    session_mgr = SessionManager.create(str(tmp_path), session_file)
    agent = AgentSession(
        model=model,
        session=session_mgr,
        tools=create_default_tools(tmp_path),
        registry=registry,
    )

    stream = agent.prompt("Fix the bug in calc.py")
    produced = await stream.result()

    assert target.read_text(encoding="utf-8") == "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert produced[-1].role == "assistant"
    assert isinstance(produced[-1], AssistantMessage)
    assert produced[-1].text == "Fixed add() in calc.py."

    usage = agent.cumulative_usage()
    assert usage.input_tokens == 540
    assert usage.cache_read_tokens == 1200
    assert usage.output_tokens == 72

    # Reload persisted JSONL and verify full conversation survived
    reloaded = SessionManager.open(session_file)
    assert len(reloaded.build_active_messages()) == len(produced)


class _SlowEchoTool:
    name = "slow_echo"
    description = "Sleeps then returns label"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"label": {"type": "string"}, "delay": {"type": "number"}},
    }

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        await asyncio.sleep(float(args.get("delay", 0.0)))
        return AgentToolResult.text(f"done:{args['label']}")


@pytest.mark.asyncio
async def test_parallel_tool_execution_preserves_order_and_supports_blocking() -> None:
    model = _faux_model()
    faux = FauxProvider(
        responses=[
            AssistantMessage(
                content=(
                    ToolCallContent(id="tc_slow", name="slow_echo", arguments={"label": "first", "delay": 0.05}),
                    ToolCallContent(id="tc_fast", name="slow_echo", arguments={"label": "second", "delay": 0.0}),
                    ToolCallContent(id="tc_blocked", name="slow_echo", arguments={"label": "secret", "delay": 0.0}),
                ),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(TextContent(text="All checked."),),
                provider="faux",
                model="faux-coder",
                api="faux",
                stop_reason="stop",
            ),
        ]
    )
    registry = ProviderRegistry()
    registry.register("faux", faux)

    def _before(_msg: AssistantMessage, tc: ToolCallContent) -> BeforeToolCallResult | None:
        if tc.arguments.get("label") == "secret":
            return BeforeToolCallResult(block=True, reason="Blocked secret call")
        return None

    events = []
    config = AgentLoopConfig(
        model=model,
        tools=[_SlowEchoTool()],
        registry=registry,
        tool_execution_mode="parallel",
        before_tool_call=_before,
    )
    produced = await run_agent_loop([UserMessage(content="Run parallel")], [], config, events.append)

    tool_results = [m for m in produced if isinstance(m, ToolResultMessage)]
    assert [tr.tool_call_id for tr in tool_results] == ["tc_slow", "tc_fast", "tc_blocked"]
    assert tool_results[0].text == "done:first"
    assert tool_results[1].text == "done:second"
    assert tool_results[2].is_error is True
    assert "Blocked secret call" in tool_results[2].text


@pytest.mark.asyncio
async def test_write_and_bash_tools(tmp_path: Path) -> None:
    tools = {t.name: t for t in create_default_tools(tmp_path)}
    write_res = await tools["write"].execute({"path": "sub/hello.py", "content": "print('ok')\n"})
    assert not write_res.is_error
    assert write_res.details["path"] == "sub/hello.py"
    assert (tmp_path / "sub" / "hello.py").exists()

    bash_res = await tools["bash"].execute({"command": "python sub/hello.py"})
    assert not bash_res.is_error
    assert "ok" in bash_res.content[0].text

