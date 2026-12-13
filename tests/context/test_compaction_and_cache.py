"""Tests for Milestone 2: cache_stats attribution, split-turn compaction, auto-compaction, and branch summaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import AgentSession, BudgetConfig, BudgetExceededEvent, ContextTurn
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    compute_usage,
)
from stratum.context import (
    CompactionSettings,
    ContextEngine,
    analyze_session_cache,
    compute_compaction_threshold,
    default_compaction_ratio,
    estimate_branch_context_tokens,
    estimate_entry_tokens,
    prepare_compaction,
    run_compaction,
)
from stratum.plugins import CODING_SUMMARY_POLICY, RepoMapContributor
from stratum.session import CollapsedRef, SessionManager
from stratum.tools import create_default_tools


def _faux_model(*, context_window: int = 128_000, model_id: str = "faux-1") -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id=model_id,
        api="faux",
        context_window=context_window,
        max_output_tokens=4096,
        cost=ModelCost(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75),
    )


def _assistant_with_usage(
    text: str,
    *,
    model: ModelSpec,
    input_tokens: int,
    cache_read: int,
    cache_write: int = 0,
    output_tokens: int = 100,
    timestamp: int,
    tool_calls: tuple[ToolCallContent, ...] = (),
) -> AssistantMessage:
    blocks = (TextContent(text=text), *tool_calls) if text else tool_calls
    return AssistantMessage(
        content=blocks,
        provider=model.provider,
        model=model.model_id,
        api=model.api,
        usage=compute_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_spec=model.cost,
        ),
        stop_reason="tool_use" if tool_calls else "stop",
        timestamp=timestamp,
    )


def test_estimate_keeps_recent_messages_until_new_post_compaction_usage() -> None:
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content="Old history" * 200))
    recent = session.append_message(UserMessage(content="Keep this change" * 100))
    assistant = session.append_message(_assistant_with_usage(
        "Checking", model=_faux_model(), input_tokens=90_000, cache_read=0, timestamp=10,
        tool_calls=(ToolCallContent("check", "read", {}),),
    ))
    result = session.append_message(ToolResultMessage("check", "read", (TextContent("output" * 200),)))
    session.append_compaction(summary="First", first_kept_entry_id=recent.id, tokens_before=91_000)
    summary = session.append_compaction(summary="Current", first_kept_entry_id=recent.id, tokens_before=92_000)
    tail = session.append_message(UserMessage(content="Continue"))
    expected = sum(estimate_entry_tokens(entry) for entry in (recent, assistant, result, summary, tail))
    assert estimate_branch_context_tokens(session.get_branch()) == expected
    session.append_message(_assistant_with_usage(
        "Done", model=_faux_model(), input_tokens=600, cache_read=50, output_tokens=20, timestamp=20,
    ))
    assert estimate_branch_context_tokens(session.get_branch()) == 670


def test_cache_stats_classifies_all_miss_reasons() -> None:
    model_a = _faux_model(model_id="sonnet")
    model_b = _faux_model(model_id="opus")
    mgr = SessionManager.in_memory()

    # Turn 1: initial cache write (prompt=10000)
    mgr.append_message(
        _assistant_with_usage("t1", model=model_a, input_tokens=0, cache_read=0, cache_write=10_000, timestamp=1_000)
    )
    # Turn 2: healthy cache hit (prompt=12000, read=10000 -> 0 missed)
    mgr.append_message(
        _assistant_with_usage("t2", model=model_a, input_tokens=2_000, cache_read=10_000, timestamp=10_000)
    )
    # Turn 3: unexpected prefix mutation within TTL (prompt=14000, read=4000 -> missed 8000)
    mgr.append_message(
        _assistant_with_usage("t3", model=model_a, input_tokens=10_000, cache_read=4_000, timestamp=20_000)
    )
    # Turn 4: TTL expired (> 5 min later, prompt=15000, read=0 -> missed 14000)
    mgr.append_message(
        _assistant_with_usage("t4", model=model_a, input_tokens=15_000, cache_read=0, timestamp=400_000)
    )
    # Turn 5: model switched within TTL -> model_changed
    mgr.append_message(
        _assistant_with_usage("t5", model=model_b, input_tokens=16_000, cache_read=0, timestamp=410_000)
    )
    # Epoch collapse -> intentional reset counted under epoch_collapse
    mgr.append_epoch_collapse(
        epoch_id=1,
        boundary_entry_id=mgr.leaf_id or "",
        collapsed=[CollapsedRef(entry_id="x", tool_name="read", reason="stale_read", original_tokens=5000, stub_text="[stub]")],
        tokens_saved=4800,
    )
    mgr.append_message(
        _assistant_with_usage("t6", model=model_b, input_tokens=12_000, cache_read=2_000, timestamp=420_000)
    )
    # Compaction -> resets baseline, next turn is NOT counted as waste
    mgr.append_compaction(summary="sum", first_kept_entry_id=mgr.leaf_id or "", tokens_before=14_000)
    mgr.append_message(
        _assistant_with_usage("t7", model=model_b, input_tokens=6_000, cache_read=0, timestamp=430_000)
    )

    report = analyze_session_cache(
        mgr.get_branch(),
        cost_lookup=lambda _p, _m: model_a.cost,
    )
    assert report.total_turns == 7
    assert report.compaction_resets == 1
    assert report.epoch_resets == 1
    assert report.miss_count == 4
    assert report.by_reason == {
        "prefix_mutated": 1,
        "ttl_expired": 1,
        "model_changed": 1,
        "epoch_collapse": 1,
    }
    assert report.missed_tokens == 8_000 + 14_000 + 15_000 + 12_000
    assert report.missed_cost_usd > 0


@pytest.mark.asyncio
async def test_compaction_split_turn_and_cumulative_file_ops() -> None:
    model = _faux_model()
    mgr = SessionManager.in_memory()

    # Single huge turn with 3 assistant->tool cycles so keep_recent_tokens lands mid-turn
    mgr.append_message(UserMessage(content="Refactor module a.py and b.py carefully."))
    for idx, fname in enumerate(["a.py", "b.py", "c.py"], start=1):
        op = "edit" if fname == "b.py" else "read"
        tc = ToolCallContent(id=f"tc_{idx}", name=op, arguments={"path": fname})
        mgr.append_message(
            AssistantMessage(
                content=(TextContent(text=f"Step {idx}: inspecting {fname}."), tc),
                provider="faux",
                model="faux-1",
                api="faux",
                stop_reason="tool_use",
            )
        )
        mgr.append_message(
            ToolResultMessage(
                tool_call_id=f"tc_{idx}",
                tool_name=op,
                content=(TextContent(text=f"content for {fname}\n" * 80),),
                details={"op": op, "path": fname},
            )
        )
    mgr.append_message(
        AssistantMessage(
            content=(TextContent(text="All three files processed."),),
            provider="faux",
            model="faux-1",
            api="faux",
            stop_reason="stop",
        )
    )

    settings = CompactionSettings(keep_recent_tokens=400, reserve_tokens=500)
    prep = prepare_compaction(mgr.get_branch(), settings, policy=CODING_SUMMARY_POLICY)
    assert prep is not None
    assert prep.is_split_turn is True
    assert len(prep.turn_prefix_messages) > 0

    # Cut point must NOT be a ToolResultMessage
    cut_entry = mgr.get_entry(prep.first_kept_entry_id)
    assert cut_entry is not None and cut_entry.type == "message"
    assert not isinstance(cut_entry.message, ToolResultMessage)

    captured_requests: list[LLMRequest] = []

    def _summarize_handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        captured_requests.append(req)
        return AssistantMessage(
            content=(TextContent(text="## Goal\nRefactor a.py and b.py."),),
            provider="faux",
            model="faux-1",
            api="faux",
            usage=compute_usage(input_tokens=200, output_tokens=40, cost_spec=model.cost),
            stop_reason="stop",
        )

    faux = FauxProvider(handler=_summarize_handler)
    registry = ProviderRegistry()
    registry.register("faux", faux)

    res = await run_compaction(prep, model=model, registry=registry, settings=settings, policy=CODING_SUMMARY_POLICY)
    # Summary calls must disable prompt cache writes
    assert all(req.cache_retention == "none" for req in captured_requests)
    assert "### Current Turn Prefix Context" in res.summary
    assert "<read-files>" in res.summary
    assert "a.py" in res.summary
    assert "<modified-files>" in res.summary
    assert "b.py" in res.summary

    # Persist first compaction, add another turn, and run second compaction to verify cumulative tracking
    mgr.append_compaction(
        summary=res.summary,
        first_kept_entry_id=res.first_kept_entry_id,
        tokens_before=res.tokens_before,
        details=res.details,
        usage=res.usage,
    )
    mgr.append_message(UserMessage(content="Now also inspect d.py"))
    mgr.append_message(
        AssistantMessage(
            content=(ToolCallContent(id="tc_4", name="read", arguments={"path": "d.py"}),),
            provider="faux",
            model="faux-1",
            api="faux",
            stop_reason="tool_use",
        )
    )
    mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_4",
            tool_name="read",
            content=(TextContent(text="d = 4\n" * 60),),
            details={"op": "read", "path": "d.py"},
        )
    )
    mgr.append_message(
        AssistantMessage(
            content=(TextContent(text="Done inspecting d.py"),),
            provider="faux",
            model="faux-1",
            api="faux",
            stop_reason="stop",
        )
    )

    prep2 = prepare_compaction(mgr.get_branch(), CompactionSettings(keep_recent_tokens=200), policy=CODING_SUMMARY_POLICY)
    assert prep2 is not None
    assert prep2.previous_summary == res.summary
    # b.py from the first compaction must still be preserved cumulatively
    assert "b.py" in prep2.domain_state["modified_files"]
    assert "a.py" in prep2.domain_state["read_files"]


@pytest.mark.asyncio
async def test_agent_session_auto_compacts_mid_run_and_switches_branch(tmp_path: Path) -> None:
    big_file = tmp_path / "big.txt"
    big_file.write_text("line of code\n" * 400, encoding="utf-8")

    # Small context window so reading big.txt crosses threshold between turn 0 and turn 1
    model = _faux_model(context_window=1500)
    call_counter = {"n": 0}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        call_counter["n"] += 1
        # Summarization call uses cache_retention="none"
        if req.cache_retention == "none":
            return AssistantMessage(
                content=(TextContent(text="## Goal\nRead big.txt and finish."),),
                usage=compute_usage(input_tokens=500, output_tokens=10, cache_read_tokens=20, cost_spec=model.cost),
                provider="faux",
                model="faux-1",
                api="faux",
                stop_reason="stop",
            )
        # First agent turn calls read(big.txt)
        if call_counter["n"] == 1:
            return AssistantMessage(
                content=(ToolCallContent(id="tc_big", name="read", arguments={"path": "big.txt"}),),
                provider="faux",
                model="faux-1",
                api="faux",
                usage=compute_usage(input_tokens=400, output_tokens=30, cost_spec=model.cost),
                stop_reason="tool_use",
            )
        # Subsequent turn should see the injected <compaction_summary>
        return AssistantMessage(
            content=(TextContent(text="Finished after compaction."),),
            provider="faux",
            model="faux-1",
            api="faux",
            usage=compute_usage(input_tokens=500, output_tokens=20, cost_spec=model.cost),
            stop_reason="stop",
        )

    faux = FauxProvider(handler=_handler)
    registry = ProviderRegistry()
    registry.register("faux", faux)

    session_mgr = SessionManager.in_memory(str(tmp_path))
    agent = AgentSession(
        model=model,
        session=session_mgr,
        tools=create_default_tools(tmp_path),
        registry=registry,
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=500, keep_recent_tokens=150),
    )

    stream = agent.prompt("Read big.txt and summarize.")
    produced = await stream.result()
    assert isinstance(produced[-1], AssistantMessage)
    assert produced[-1].text == "Finished after compaction."

    branch = session_mgr.get_branch()
    assert any(e.type == "compaction" for e in branch)
    # The final agent request should include <compaction_summary>
    agent_requests = [r for r in faux.requests if r.cache_retention != "none"]
    assert len(agent_requests) == 2
    assert any("<compaction_summary>" in m.text for m in agent_requests[1].messages if isinstance(m, UserMessage))
    summary = compute_usage(input_tokens=500, output_tokens=10, cache_read_tokens=20, cost_spec=model.cost)
    ordinary = compute_usage(input_tokens=900, output_tokens=50, cost_spec=model.cost)
    usage = agent.cumulative_usage()
    assert usage.total_tokens == ordinary.total_tokens + summary.total_tokens
    assert usage.cost.total == pytest.approx(ordinary.cost.total + summary.cost.total)
    assert usage.cache_read_tokens == 20
    agent.usage_ledger.record("subagent:explorer", ordinary)
    combined = agent.cumulative_usage(include_subagents=True)
    assert combined.cost.total == pytest.approx(usage.cost.total + ordinary.cost.total)

    # Test /tree branch navigation with branch summary
    root_entry_id = branch[0].id
    bs = await agent.switch_branch(root_entry_id, summarize=True)
    assert bs is not None
    assert bs.type == "branch_summary"
    assert session_mgr.leaf_id == bs.id
    assert any("<branch_summary" in m.text for m in agent.active_messages if isinstance(m, UserMessage))
    assert agent.cumulative_usage() == summary
    session_mgr.append_compaction(summary="Legacy", first_kept_entry_id=root_entry_id, tokens_before=100)
    session_mgr.append_branch_summary(from_id=root_entry_id, summary="Legacy")
    assert agent.cumulative_usage() == summary


@pytest.mark.parametrize("budget", [BudgetConfig(max_cost_usd=0.001), BudgetConfig(max_total_tokens=300)])
async def test_compaction_budget_stops_before_another_model_request(budget: BudgetConfig) -> None:
    model = _faux_model()
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content="Previous chat " * 500))
    reply = _assistant_with_usage("summary", model=model, input_tokens=500, cache_read=0, timestamp=100)
    provider = FauxProvider([reply, reply])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(
        model=model,
        session=session,
        registry=registry,
        budget_config=budget,
        compaction_settings=CompactionSettings(max_context_tokens=1000, reserve_tokens=200, keep_recent_tokens=100),
    )
    events = [event async for event in agent.prompt("Continue")]
    assert len(provider.requests) == 1
    assert agent.cumulative_usage() == reply.usage
    expected = "max_cost_usd" if budget.max_cost_usd else "max_total_tokens"
    assert [event.reason for event in events if isinstance(event, BudgetExceededEvent)] == [expected]


async def test_split_summary_counts_two_requests_once_on_the_active_branch() -> None:
    model = _faux_model()
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content="Earlier task"))
    session.append_message(UserMessage(content="Continue this task"))
    session.append_message(AssistantMessage((TextContent(text="work in progress"),), "faux", model.model_id, "faux"))
    first = _assistant_with_usage("previous work", model=model, input_tokens=210, cache_read=30, timestamp=100)
    second = _assistant_with_usage("turn prefix", model=model, input_tokens=320, cache_read=50, timestamp=200)
    provider = FauxProvider([first, second])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=model, session=session, registry=registry)
    entry = await agent.compact()
    assert entry is not None and len(provider.requests) == 2
    assert entry.details["summary_prompt_tokens"] == [240, 370]
    assert entry.details["summary_output_tokens"] == [100, 100]
    assert entry.usage == agent.cumulative_usage()
    assert entry.usage is not None and entry.usage.total_tokens == 810
    assert entry.usage.cost.total == pytest.approx(first.usage.cost.total + second.usage.cost.total)


async def test_replaying_an_old_summary_does_not_consume_this_prompts_budget() -> None:
    model = _faux_model()
    session = SessionManager.in_memory()
    original = session.append_message(UserMessage(content="old task"))
    previous = session.append_branch_summary(
        from_id=original.id,
        summary="old work",
        usage=compute_usage(input_tokens=800, output_tokens=200, cost_spec=model.cost),
    )
    session.navigate(original.id)

    def navigate(_turn: ContextTurn) -> None:
        session.navigate(previous.id)

    provider = FauxProvider([_assistant_with_usage("ok", model=model, input_tokens=20, cache_read=0, timestamp=1)])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(
        model=model,
        session=session,
        registry=registry,
        context_policy=navigate,
        budget_config=BudgetConfig(max_total_tokens=300),
    )
    await agent.prompt("previous task").result()
    assert len(provider.requests) == 1
    assert agent.cumulative_usage().total_tokens == 1120


def test_tiered_compaction_thresholds_and_user_override() -> None:
    default_cfg = CompactionSettings()
    # <= 384k -> 80%
    assert default_compaction_ratio(128_000) == 0.80
    assert default_compaction_ratio(384_000) == 0.80
    assert compute_compaction_threshold(128_000, default_cfg) == 102_400
    assert compute_compaction_threshold(384_000, default_cfg) == 307_200

    # (384k, 512k] -> 75%
    assert default_compaction_ratio(384_001) == 0.75
    assert default_compaction_ratio(512_000) == 0.75
    assert compute_compaction_threshold(512_000, default_cfg) == 384_000

    # > 512k -> 65%
    assert default_compaction_ratio(512_001) == 0.65
    assert default_compaction_ratio(1_000_000) == 0.65
    assert compute_compaction_threshold(1_000_000, default_cfg) == 650_000

    # User-configured max_context_tokens drives the tiered ratio
    assert compute_compaction_threshold(1_000_000, CompactionSettings(max_context_tokens=200_000)) == 160_000
    assert compute_compaction_threshold(1_000_000, CompactionSettings(max_context_tokens=450_000)) == 337_500

    # Explicit trigger_ratio override and reserve_tokens safety floor
    assert compute_compaction_threshold(200_000, CompactionSettings(trigger_ratio=0.70)) == 140_000
    assert compute_compaction_threshold(32_000, CompactionSettings(reserve_tokens=16_384)) == 15_616


@pytest.mark.asyncio
async def test_compaction_programmatically_refreshes_repo_map_without_mutating_zone_b(tmp_path: Path) -> None:
    (tmp_path / "core.py").write_text(
        "class Engine:\n    def run(self) -> int:\n        return 1\n"
        + "# implementation detail line\n" * 400,
        encoding="utf-8",
    )
    session_file = tmp_path / ".stratum" / "session.jsonl"
    session_mgr = SessionManager.create(str(tmp_path), session_file)
    model = _faux_model(context_window=2_200)
    call_counter = {"n": 0}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        if req.cache_retention == "none":
            return AssistantMessage(
                content=(TextContent(text="## Goal\nAdd new_feature.py and inspect core.py."),),
                provider="faux",
                model="faux-1",
                api="faux",
                stop_reason="stop",
            )
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="tc_write",
                        name="write",
                        arguments={
                            "path": "new_feature.py",
                            "content": "from core import Engine\n\ndef compute_magic() -> int:\n    return Engine().run()\n",
                        },
                    ),
                    ToolCallContent(id="tc_read", name="read", arguments={"path": "core.py"}),
                ),
                provider="faux",
                model="faux-1",
                api="faux",
                usage=compute_usage(input_tokens=600, output_tokens=40, cost_spec=model.cost),
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Resumed with updated repository map."),),
            provider="faux",
            model="faux-1",
            api="faux",
            usage=compute_usage(input_tokens=700, output_tokens=20, cost_spec=model.cost),
            stop_reason="stop",
        )

    faux = FauxProvider(handler=_handler)
    registry = ProviderRegistry()
    registry.register("faux", faux)

    agent = AgentSession(
        model=model,
        session=session_mgr,
        tools=create_default_tools(tmp_path, include_semantic=False, session=session_mgr),
        registry=registry,
        summary_policy=CODING_SUMMARY_POLICY,
        context_contributors=[RepoMapContributor()],
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=500, keep_recent_tokens=120),
    )

    stream = agent.prompt("Create new_feature.py and inspect core.py.")
    produced = await stream.result()
    assert isinstance(produced[-1], AssistantMessage)
    assert produced[-1].text == "Resumed with updated repository map."

    agent_requests = [r for r in faux.requests if r.cache_retention != "none"]
    assert len(agent_requests) == 2

    # Zone A + Zone B system blocks must stay 100% byte-identical across compaction (Prefix Freeze)
    assert [sb.text for sb in agent_requests[0].system_blocks] == [
        sb.text for sb in agent_requests[1].system_blocks
    ]
    # Initial Zone B map did NOT have new_feature.py yet
    assert "new_feature.py" not in "\n".join(sb.text for sb in agent_requests[0].system_blocks)

    # Post-compaction context message must include programmatically refreshed <repository_map> with new_feature.py
    post_comp_user_msgs = [m.text for m in agent_requests[1].messages if isinstance(m, UserMessage)]
    assert any("<compaction_summary>" in txt and "<repository_map>" in txt and "new_feature.py" in txt for txt in post_comp_user_msgs)

    # Persisted JSONL session keeps raw history domain-agnostic, while ContextEngine with RepoMapContributor renders it
    reopened = SessionManager.open(session_file)
    assert not any(isinstance(m, UserMessage) and "<repository_map>" in m.text for m in reopened.build_active_messages())
    reopened_msgs = ContextEngine(contributors=[RepoMapContributor()]).build_active_messages(reopened)
    assert any(
        isinstance(m, UserMessage) and "<repository_map>" in m.text and "new_feature.py" in m.text
        for m in reopened_msgs
    )
