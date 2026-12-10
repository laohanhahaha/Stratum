"""Tests for Milestone 2: cache_stats attribution, split-turn compaction, auto-compaction, and branch summaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import AgentSession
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
    analyze_session_cache,
    compute_compaction_threshold,
    default_compaction_ratio,
    prepare_compaction,
    run_compaction,
)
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
    prep = prepare_compaction(mgr.get_branch(), settings)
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

    res = await run_compaction(prep, model=model, registry=registry, settings=settings)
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

    prep2 = prepare_compaction(mgr.get_branch(), CompactionSettings(keep_recent_tokens=200))
    assert prep2 is not None
    assert prep2.previous_summary == res.summary
    # b.py from the first compaction must still be preserved cumulatively
    assert "b.py" in prep2.file_ops.modified_files
    assert "a.py" in prep2.file_ops.read_files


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

    # Test /tree branch navigation with branch summary
    root_entry_id = branch[0].id
    bs = await agent.switch_branch(root_entry_id, summarize=True)
    assert bs is not None
    assert bs.type == "branch_summary"
    assert session_mgr.leaf_id == bs.id
    assert any("<branch_summary" in m.text for m in agent.active_messages if isinstance(m, UserMessage))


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
        inject_repo_map=True,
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

    # Persisted JSONL session retains the post-compaction repository map across reopen
    reopened = SessionManager.open(session_file)
    reopened_msgs = reopened.build_active_messages()
    assert any(
        isinstance(m, UserMessage) and "<repository_map>" in m.text and "new_feature.py" in m.text
        for m in reopened_msgs
    )
