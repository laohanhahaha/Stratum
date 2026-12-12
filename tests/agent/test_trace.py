"""Unit & integration tests for structured execution tracing and post-mortem blame attribution."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import (
    AgentSession,
    BudgetConfig,
    DiffDiagnosticsHook,
    TraceRecorder,
    analyze_trace,
    format_trace_timeline,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    RetryConfig,
    TextContent,
    ToolCallContent,
    UserMessage,
    compute_usage,
)
from stratum.policy import PolicyConfig, WorkspacePolicyGuard
from stratum.session import SessionManager
from stratum.tools import attach_multi_agent, create_default_tools

TRACE_MODEL = ModelSpec(
    provider="faux",
    model_id="trace-primary",
    api="faux",
    context_window=64_000,
    max_output_tokens=4_096,
)
FALLBACK_MODEL = ModelSpec(
    provider="faux",
    model_id="trace-backup",
    api="faux",
    context_window=64_000,
    max_output_tokens=4_096,
)


@pytest.mark.asyncio
async def test_trace_captures_retry_fallback_hooks_and_jsonl_roundtrip(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    primary_failures = 0

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        nonlocal primary_failures
        if req.model.model_id == "trace-primary":
            primary_failures += 1
            return AssistantMessage(
                content=(),
                provider="faux",
                model="trace-primary",
                api="faux",
                stop_reason="error",
                error_message="OpenAI completions error: ReadTimeout",
            )
        last = req.messages[-1] if req.messages else None
        if isinstance(last, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(id="tc_secret", name="read", arguments={"path": ".env"}),
                    ToolCallContent(
                        id="tc_edit",
                        name="edit",
                        arguments={"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"},
                    ),
                ),
                provider="faux",
                model="trace-backup",
                api="faux",
                usage=compute_usage(input_tokens=200, output_tokens=30, cache_read_tokens=100),
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Done after fallback."),),
            provider="faux",
            model="trace-backup",
            api="faux",
            usage=compute_usage(input_tokens=50, output_tokens=20, cache_read_tokens=250),
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))

    trace_path = tmp_path / "run.trace.jsonl"
    recorder = TraceRecorder(path=trace_path)
    guard = WorkspacePolicyGuard(tmp_path, config=PolicyConfig(enabled=True, block_secret_files=True))
    tools = create_default_tools(tmp_path, include_semantic=False, enable_diagnostics=False)

    agent = AgentSession(
        model=TRACE_MODEL,
        session=SessionManager.in_memory(str(tmp_path)),
        tools=tools,
        registry=reg,
        policy_guard=guard,
        retry_config=RetryConfig(max_retries=1, base_delay_sec=0.0, jitter_ratio=0.0),
        fallback_models=[FALLBACK_MODEL],
        hooks=[DiffDiagnosticsHook(tmp_path)],
        trace=recorder,
    )

    await agent.prompt("Read .env and edit app.py").result()

    # Persisted JSONL round-trip matches in-memory spans
    loaded = TraceRecorder.load_jsonl(trace_path)
    assert len(loaded) == len(recorder.spans)
    assert len(loaded) >= 6

    summary = analyze_trace(loaded)
    assert summary.llm_calls == 2
    assert summary.retry_attempts >= 2  # 1 retry + 1 fallback switch
    assert summary.fallback_switches >= 1
    assert summary.hook_blocks == 1  # PolicyHook blocked read('.env')
    assert summary.hook_mutations >= 1  # DiffDiagnosticsHook mutated edit result
    assert summary.suspected_blame == "harness"  # Hook blocked a tool call cleanly

    # Verify parent->child nesting: retry_attempt under llm_call, hook_decision under tool_exec
    by_id = {s.span_id: s for s in loaded}
    retry_spans = [s for s in loaded if s.kind == "retry_attempt"]
    assert retry_spans and all(
        s.parent_span_id in by_id and by_id[s.parent_span_id].kind == "llm_call" for s in retry_spans
    )
    policy_blocks = [s for s in loaded if s.kind == "hook_decision" and s.status == "blocked"]
    assert len(policy_blocks) == 1
    assert policy_blocks[0].parent_span_id in by_id
    assert by_id[policy_blocks[0].parent_span_id].kind == "tool_exec"
    assert by_id[policy_blocks[0].parent_span_id].name == "read"

    timeline = format_trace_timeline(loaded)
    assert "[model] llm_call:" in timeline
    assert "[harness] hook_decision:policy" in timeline
    assert "[tool] tool_exec:read [blocked]" in timeline


@pytest.mark.asyncio
async def test_trace_nests_parallel_subagents_and_attributes_partial_fallback(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("B = 2\n", encoding="utf-8")

    def _handler(req: LLMRequest, idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=100, output_tokens=20)

        if "Explorer subagent" in sys_text:
            # Always issues a read call -> subagent with max_turns=1 triggers budget_exceeded + partial fallback
            target = "a.py" if "a.py" in (req.messages[0].text if req.messages else "") else "b.py"
            return AssistantMessage(
                content=(ToolCallContent(id=f"sub_r_{idx}", name="read", arguments={"path": target}),),
                provider="faux",
                model="trace-primary",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )

        if isinstance(last, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="coord_par",
                        name="delegate_parallel",
                        arguments={
                            "tasks": [
                                {"role": "explorer", "task": "Inspect a.py", "max_turns": 1},
                                {"role": "explorer", "task": "Inspect b.py", "max_turns": 1},
                            ]
                        },
                    ),
                ),
                provider="faux",
                model="trace-primary",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Combined results."),),
            provider="faux",
            model="trace-primary",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    recorder = TraceRecorder()
    tools = create_default_tools(tmp_path, include_semantic=False, enable_diagnostics=False)

    parent = AgentSession(
        model=TRACE_MODEL,
        session=SessionManager.in_memory(str(tmp_path)),
        tools=tools,
        registry=reg,
        trace=recorder,
    )
    attach_multi_agent(parent, max_concurrency=2)

    await parent.prompt("Run parallel scouts").result()

    spans = recorder.spans
    by_id = {s.span_id: s for s in spans}

    par_tool_spans = [s for s in spans if s.kind == "tool_exec" and s.name == "delegate_parallel"]
    assert len(par_tool_spans) == 1
    par_tool_id = par_tool_spans[0].span_id

    sub_spans = [s for s in spans if s.kind == "subagent"]
    assert len(sub_spans) == 2
    # Both parallel subagents must be children of delegate_parallel's tool_exec span
    assert all(s.parent_span_id == par_tool_id for s in sub_spans)
    assert all(s.attributes.get("partial_fallback_used") is True for s in sub_spans)

    # Each child subagent's own turn & tool_exec must be nested under ITS OWN subagent span (no ContextVar crosstalk)
    sub_ids = {s.span_id for s in sub_spans}
    child_read_spans = [s for s in spans if s.kind == "tool_exec" and s.name == "read"]
    assert len(child_read_spans) == 2
    owning_sub_ids = set()
    for r_span in child_read_spans:
        turn_span = by_id[r_span.parent_span_id]  # type: ignore[index]
        assert turn_span.kind == "turn"
        assert turn_span.parent_span_id in sub_ids
        owning_sub_ids.add(turn_span.parent_span_id)
    assert owning_sub_ids == sub_ids

    summary = analyze_trace(spans)
    assert summary.subagent_runs == 2
    assert summary.subagent_fallbacks == 2
    assert summary.suspected_blame in ("multi_agent", "mixed")


@pytest.mark.asyncio
async def test_trace_attributes_stuck_loop_to_model(tmp_path: Path) -> None:
    def _always_fail(_req: LLMRequest, idx: int) -> AssistantMessage:
        return AssistantMessage(
            content=(ToolCallContent(id=f"bad_{idx}", name="read", arguments={"path": "missing.py"}),),
            provider="faux",
            model="trace-primary",
            api="faux",
            usage=compute_usage(input_tokens=80, output_tokens=15),
            stop_reason="tool_use",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_always_fail))
    recorder = TraceRecorder()
    agent = AgentSession(
        model=TRACE_MODEL,
        session=SessionManager.in_memory(str(tmp_path)),
        tools=create_default_tools(tmp_path, include_semantic=False, enable_diagnostics=False),
        registry=reg,
        budget_config=BudgetConfig(max_turns=10, max_consecutive_identical_errors=3),
        trace=recorder,
    )

    await agent.prompt("Keep trying missing.py").result()
    summary = recorder.summary()
    assert "stuck_loop" in summary.budget_stops
    assert summary.suspected_blame in ("model", "mixed")
    assert any("stuck_loop" in r for r in summary.blame_reasons)
