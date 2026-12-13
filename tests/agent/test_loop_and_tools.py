"""Integration tests for AgentLoop, AgentSession, hooks, and built-in tools using FauxProvider."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentLoopConfig,
    AgentSession,
    AgentToolResult,
    BeforeToolCallResult,
    BudgetConfig,
    BudgetExceededEvent,
    TraceRecorder,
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
    Usage,
    UserMessage,
    compute_usage,
)
from stratum.ai.retry import RetryConfig
from stratum.context import CompactionSettings
from stratum.session import SessionManager
from stratum.tools import create_default_tools


def _faux_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="faux-coder",
        api="faux",
        cost=ModelCost(input=1.0, output=2.0, cache_read=0.1, cache_write=1.0),
    )


@pytest.mark.parametrize("measured", [False, True])
async def test_guarded_retry_skips_small_window_and_caps_next_fallback(measured: bool) -> None:
    primary = _faux_model()
    small = replace(primary, model_id="small", context_window=32_768)
    compatible = replace(primary, model_id="compatible", context_window=65_536, max_output_tokens=1_024)
    provider = FauxProvider([
        AssistantMessage((), "faux", primary.model_id, "faux", stop_reason="error", error_message="HTTP 503"),
        AssistantMessage((TextContent("ok"),), "faux", compatible.model_id, "faux"),
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    trace = TraceRecorder()
    agent = AgentSession(
        model=primary, registry=registry, trace=trace, retry_config=RetryConfig(max_retries=0),
        fallback_models=(small, compatible), compaction_settings=CompactionSettings(guard_window=True),
    )
    if measured:
        agent.session.append_message(AssistantMessage((), "faux", primary.model_id, "faux", usage=Usage(input_tokens=36_000)))
    try:
        result = await agent.prompt("continue" if measured else "x" * 144_000).result()
        assert result[-1].text == "ok"
        assert [request.model for request in provider.requests] == [primary, compatible]
        assert [request.max_output_tokens for request in provider.requests] == [8_192, 1_024]
        switches = [span for span in trace.spans if span.kind == "retry_attempt"]
        assert [span.attributes["next_model"] for span in switches] == [compatible.key]
    finally:
        await agent.aclose()


@pytest.mark.parametrize("guarded", [False, True])
async def test_retry_with_only_an_undersized_fallback_keeps_the_original_error_when_guarded(guarded: bool) -> None:
    primary = _faux_model()
    small = replace(primary, model_id="small", context_window=32_768)
    error = AssistantMessage((), "faux", primary.model_id, "faux", stop_reason="error", error_message="HTTP 503")
    fallback = AssistantMessage((TextContent("ok"),), "faux", small.model_id, "faux")
    provider = FauxProvider([error, fallback])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(
        model=primary, registry=registry, retry_config=RetryConfig(max_retries=0),
        fallback_models=(small,), compaction_settings=CompactionSettings(guard_window=guarded),
    )
    try:
        result = await agent.prompt("x" * 144_000).result()
        assert result[-1] == (error if guarded else fallback)
        assert len(provider.requests) == (1 if guarded else 2)
    finally:
        await agent.aclose()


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


@pytest.mark.parametrize("limit", [None, 2])
async def test_default_session_runs_until_done_and_respects_explicit_turn_budget(limit: int | None) -> None:
    model = _faux_model()
    responses = [
        AssistantMessage(
            (ToolCallContent(str(index), "slow_echo", {"label": str(index)}),),
            model.provider, model.model_id, model.api, stop_reason="tool_use",
        )
        for index in range(120)
    ]
    responses.append(AssistantMessage((TextContent("finished"),), model.provider, model.model_id, model.api))
    provider = FauxProvider(responses)
    registry = ProviderRegistry()
    registry.register("faux", provider)
    if limit is None:
        agent = AgentSession(model=model, tools=[_SlowEchoTool()], registry=registry)
    else:
        agent = AgentSession(
            model=model, tools=[_SlowEchoTool()], registry=registry,
            max_turns=limit, budget_config=BudgetConfig(max_tool_calls=10),
        )
    stream = agent.prompt("Continue until finished")
    async with asyncio.timeout(10):
        stops = [event.reason async for event in stream if isinstance(event, BudgetExceededEvent)]
        messages = await stream.result()
    assert len(provider.requests) == (limit or 121)
    assert stops == ([] if limit is None else ["max_turns"])
    if limit is None:
        assert messages[-1].text == "finished"
        assert BudgetConfig().max_turns is None
        assert AgentLoopConfig(model=model).max_turns is None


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


@pytest.mark.parametrize("parallel", [False, True])
async def test_stopping_mid_tool_preserves_pairs_for_followup_and_reopen(tmp_path: Path, parallel: bool) -> None:
    started = asyncio.Event()
    executed: list[str] = []

    class InterruptedEcho(_SlowEchoTool):
        async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
            label = args["label"]
            executed.append(label)
            if label == "pending":
                started.set()
                await asyncio.Event().wait()
            return AgentToolResult.text(f"done:{label}")

    labels = ("finished", "pending", "last")
    provider = FauxProvider([
        AssistantMessage(
            tuple(ToolCallContent(label, "slow_echo", {"label": label}) for label in labels),
            "faux", "faux-coder", "faux", stop_reason="tool_use",
        ),
        AssistantMessage((TextContent("resumed"),), "faux", "faux-coder", "faux"),
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    path = tmp_path / "session.jsonl"
    agent = AgentSession(
        model=_faux_model(), tools=[InterruptedEcho()], registry=registry, session=SessionManager.create(str(tmp_path), path),
        tool_execution_mode="parallel" if parallel else "sequential", compaction_settings=CompactionSettings(guard_window=True),
    )
    async with asyncio.timeout(3):
        stream = agent.prompt("run")
        await started.wait()
        await stream.aclose()
        with pytest.raises(asyncio.CancelledError):
            await stream.result()
        assert len(provider.requests) == 1
        assert SessionManager.open(path).build_active_messages() == agent.active_messages
        await agent.prompt("continue").result()
    await agent.aclose()
    messages = provider.requests[1].messages
    results = [message for message in messages if isinstance(message, ToolResultMessage)]
    assert [result.tool_call_id for result in results] == list(labels)
    assert results[0].text == "done:finished"
    assert results[1].is_error and results[1].details["cancelled"]
    assert messages[-1].text == "continue"
    if parallel:
        assert results[2].text == "done:last"
    else:
        assert "last" not in executed and results[2].is_error

