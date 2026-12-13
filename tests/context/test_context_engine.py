"""Tests for Milestone 3: FileVersionTracker, Epoch ObservationMasker, Prefix Stability, and Working Memory Validator."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.legacy_masking import (
    MaskingPolicy,
    compute_breakeven_reclaim_tokens,
    plan_epoch_collapse,
    resolve_cache_ttl_ms,
)

from stratum.agent import AgentSession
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
)
from stratum.context import (
    FileVersionTracker,
    PrefixLayoutConfig,
    compute_prefix_fingerprint,
)
from stratum.plugins import (
    FileOperations,
    RepoMapContributor,
    validate_and_repair_summary,
)
from stratum.session import SessionManager
from stratum.tools import SessionRecallTool, create_default_tools


def _faux_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="faux-ctx",
        api="faux",
        context_window=128_000,
        cost=ModelCost(input=2.0, output=8.0, cache_read=0.2, cache_write=2.5),
    )


def _assistant_tool(tc_id: str, name: str, args: dict, *, ts: int = 10_000) -> AssistantMessage:
    return AssistantMessage(
        content=(ToolCallContent(id=tc_id, name=name, arguments=args),),
        provider="faux",
        model="faux-ctx",
        api="faux",
        stop_reason="tool_use",
        timestamp=ts,
    )


def test_file_tracker_detects_stale_reads_but_preserves_disjoint_slices() -> None:
    mgr = SessionManager.in_memory()

    # Two disjoint slices of the same unmodified file -> neither is stale
    mgr.append_message(UserMessage(content="Read module.py in two parts"))
    mgr.append_message(_assistant_tool("tc_1", "read", {"path": "module.py", "offset": 1, "limit": 50}))
    r1 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_1",
            tool_name="read",
            content=(TextContent(text="line\n" * 50),),
            details={"op": "read", "path": "module.py", "sha256": "aaa", "offset": 1, "end_line": 50, "total_lines": 100},
        )
    )
    mgr.append_message(_assistant_tool("tc_2", "read", {"path": "module.py", "offset": 51, "limit": 50}))
    r2 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_2",
            tool_name="read",
            content=(TextContent(text="line\n" * 50),),
            details={"op": "read", "path": "module.py", "sha256": "aaa", "offset": 51, "end_line": 100, "total_lines": 100},
        )
    )

    tracker_before_edit = FileVersionTracker.from_branch(mgr.get_branch())
    assert tracker_before_edit.find_stale_reads() == []

    # Now edit module.py -> both prior reads become stale!
    mgr.append_message(_assistant_tool("tc_3", "edit", {"path": "module.py"}))
    e3 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="tc_3",
            tool_name="edit",
            content=(TextContent(text="Edited module.py"),),
            details={"op": "edit", "path": "module.py", "sha256": "bbb"},
        )
    )
    tracker_after_edit = FileVersionTracker.from_branch(mgr.get_branch())
    stale = tracker_after_edit.find_stale_reads()
    assert {s.entry_id for s in stale} == {r1.id, r2.id}
    assert all(s.superseded_by_entry_id == e3.id and s.superseded_by_op == "edit" for s in stale)


def test_epoch_masker_respects_threshold_ttl_and_keeps_errors() -> None:
    mgr = SessionManager.in_memory()
    mgr.append_message(UserMessage(content="Debug tests"))

    # Turn 1: read big file (~400 tokens)
    mgr.append_message(_assistant_tool("t1", "read", {"path": "app.py"}, ts=10_000))
    r1 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="t1",
            tool_name="read",
            content=(TextContent(text="def work(): pass\n" * 100),),
            details={"op": "read", "path": "app.py", "sha256": "v1", "offset": 1, "end_line": 100, "total_lines": 100},
        )
    )
    # Turn 2: failed bash test run (is_error=True -> MUST NEVER be collapsed)
    mgr.append_message(_assistant_tool("t2", "bash", {"command": "pytest"}, ts=20_000))
    err_bash = mgr.append_message(
        ToolResultMessage(
            tool_call_id="t2",
            tool_name="bash",
            content=(TextContent(text="FAILED test_x\n" * 200),),
            is_error=True,
            details={"op": "bash", "command": "pytest", "exit_code": 1},
        )
    )
    # Turn 3: edit app.py -> makes r1 stale
    mgr.append_message(_assistant_tool("t3", "edit", {"path": "app.py"}, ts=30_000))
    mgr.append_message(
        ToolResultMessage(
            tool_call_id="t3",
            tool_name="edit",
            content=(TextContent(text="Edited app.py"),),
            details={"op": "edit", "path": "app.py", "sha256": "v2"},
        )
    )
    # Turn 4 & 5: recent turns so turns 1-3 fall outside protect_recent_turns=2
    mgr.append_message(_assistant_tool("t4", "bash", {"command": "echo ok"}, ts=40_000))
    mgr.append_message(ToolResultMessage(tool_call_id="t4", tool_name="bash", content=(TextContent(text="ok"),)))
    mgr.append_message(
        AssistantMessage(
            content=(TextContent(text="Done."),),
            provider="faux",
            model="faux-ctx",
            api="faux",
            stop_reason="stop",
            timestamp=50_000,
        )
    )

    policy = MaskingPolicy(
        protect_recent_turns=2,
        epoch_reclaim_threshold_tokens=1_500,
        ttl_expired_reclaim_threshold_tokens=200,
        cache_ttl_ms=300_000,
    )

    # Hot cache (10s later): reclaimable (~400 tokens) < 1500 -> returns None to preserve KV-Cache
    assert plan_epoch_collapse(mgr.get_branch(), policy=policy, current_time_ms=60_000) is None

    # Expired cache (6 minutes later): triggers at lower threshold for free!
    plan = plan_epoch_collapse(mgr.get_branch(), policy=policy, current_time_ms=400_000)
    assert plan is not None
    assert plan.triggered_by == "ttl_expired"
    collapsed_ids = {ref.entry_id for ref in plan.collapsed}
    assert r1.id in collapsed_ids
    assert err_bash.id not in collapsed_ids


@pytest.mark.asyncio
async def test_prefix_byte_stability_across_non_epoch_turns(tmp_path: Path) -> None:
    app_file = tmp_path / "app.py"
    app_file.write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n" + "# pad\n" * 60, encoding="utf-8")

    model = _faux_model()
    faux = FauxProvider(
        responses=[
            AssistantMessage(
                content=(ToolCallContent(id="c1", name="read", arguments={"path": "app.py"}),),
                provider="faux",
                model="faux-ctx",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(
                    ToolCallContent(
                        id="c2",
                        name="edit",
                        arguments={"path": "app.py", "old_text": "hi {name}", "new_text": "hello {name}"},
                    ),
                ),
                provider="faux",
                model="faux-ctx",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(TextContent(text="Updated greeting."),),
                provider="faux",
                model="faux-ctx",
                api="faux",
                stop_reason="stop",
            ),
        ]
    )
    registry = ProviderRegistry()
    registry.register("faux", faux)

    agent = AgentSession(
        model=model,
        session=SessionManager.in_memory(str(tmp_path)),
        tools=create_default_tools(tmp_path, include_semantic=True, enable_diagnostics=True),
        registry=registry,
        context_contributors=[RepoMapContributor()],
        prefix_config=PrefixLayoutConfig(cache_aware=True, cache_retention="short"),
    )

    stream = agent.prompt("Change greeting in app.py")
    await stream.result()

    assert len(faux.requests) == 3
    req0, req1, req2 = faux.requests

    # Static prefix + frozen RepoMap + earlier messages must be 100% byte-identical across turns
    assert compute_prefix_fingerprint(req0, prefix_message_count=len(req0.messages)) == compute_prefix_fingerprint(
        req1, prefix_message_count=len(req0.messages)
    )
    assert compute_prefix_fingerprint(req1, prefix_message_count=len(req1.messages)) == compute_prefix_fingerprint(
        req2, prefix_message_count=len(req1.messages)
    )
    # Sliding cache breakpoint should be placed on previous stable boundary in req1/req2
    assert any(
        isinstance(m, (UserMessage, ToolResultMessage)) and m.cache_breakpoint is not None
        for m in req2.messages[:-1]
    )


def test_working_memory_validation_repairs_missing_modified_files() -> None:
    ops = FileOperations(read_files={"a.py", "core/auth.py"}, modified_files={"core/auth.py"})
    sloppy_summary = "## Goal\nFix login bug.\n\n## Progress\nDone.\n\n<read-files>\na.py\n</read-files>"
    repaired, validation = validate_and_repair_summary(sloppy_summary, ops)

    assert validation.repaired is True
    assert validation.missing_modified_files == ("core/auth.py",)
    assert "## Next Steps" in validation.missing_sections
    assert "core/auth.py" in repaired


def test_cost_breakeven_epoch_gate_respects_cache_ratio_and_pressure() -> None:
    # 50x cache discount (DeepSeek-Flash): resetting 20k prefix requires huge savings to break even
    ds_flash_cost = ModelCost(input=0.15, output=0.60, cache_read=0.003, cache_write=0.15)
    assert compute_breakeven_reclaim_tokens(invalidated_prefix_tokens=20_000, model_cost=ds_flash_cost, amortize_horizon_turns=8) > 100_000

    # 4x cache discount (OpenAI GPT-4.1): break-even is much lower (~7,500 tokens for 20k tail)
    oai_cost = ModelCost(input=2.0, output=8.0, cache_read=0.5, cache_write=2.0)
    assert compute_breakeven_reclaim_tokens(invalidated_prefix_tokens=20_000, model_cost=oai_cost, amortize_horizon_turns=8) == 7_500

    # Build a branch with ~2,000 stale tokens followed by ~4,000 fresh tokens
    mgr = SessionManager.in_memory()
    mgr.append_message(UserMessage(content="Refactor module"))
    mgr.append_message(_assistant_tool("t1", "read", {"path": "mod.py"}, ts=10_000))
    mgr.append_message(
        ToolResultMessage(
            tool_call_id="t1",
            tool_name="read",
            content=(TextContent(text="x = 12345\n" * 600),),
            details={"op": "read", "path": "mod.py", "sha256": "v1", "offset": 1, "end_line": 600, "total_lines": 600},
        )
    )
    mgr.append_message(_assistant_tool("t2", "edit", {"path": "mod.py"}, ts=20_000))
    mgr.append_message(
        ToolResultMessage(
            tool_call_id="t2",
            tool_name="edit",
            content=(TextContent(text="Edited mod.py\n" + "context line\n" * 600),),
            details={"op": "edit", "path": "mod.py", "sha256": "v2"},
        )
    )
    mgr.append_message(_assistant_tool("t3", "read", {"path": "other.py"}, ts=30_000))
    mgr.append_message(
        ToolResultMessage(
            tool_call_id="t3",
            tool_name="read",
            content=(TextContent(text="other\n" * 500),),
            details={"op": "read", "path": "other.py", "sha256": "o1", "offset": 1, "end_line": 500, "total_lines": 500},
        )
    )

    policy = MaskingPolicy(
        enabled=True,
        protect_recent_turns=1,
        epoch_reclaim_threshold_tokens=1_000,
        ttl_expired_reclaim_threshold_tokens=500,
        cache_ttl_ms=300_000,
        cost_aware_breakeven=True,
        soft_context_ceiling_tokens=64_000,
    )

    # Hot cache + 50x DeepSeek discount -> MUST suppress unprofitable collapse
    assert plan_epoch_collapse(mgr.get_branch(), policy=policy, current_time_ms=40_000, model_cost=ds_flash_cost) is None

    # After TTL expires -> cache is already cold, free cleanup fires!
    plan_ttl = plan_epoch_collapse(mgr.get_branch(), policy=policy, current_time_ms=400_000, model_cost=ds_flash_cost)
    assert plan_ttl is not None and plan_ttl.triggered_by == "ttl_expired"

    # Under context pressure (soft ceiling exceeded) -> fires proactively even during hot cache!
    pressure_policy = MaskingPolicy(
        enabled=True,
        protect_recent_turns=1,
        epoch_reclaim_threshold_tokens=1_000,
        cost_aware_breakeven=True,
        soft_context_ceiling_tokens=2_000,
    )
    plan_pressure = plan_epoch_collapse(
        mgr.get_branch(),
        policy=pressure_policy,
        current_time_ms=40_000,
        model_cost=ds_flash_cost,
    )
    assert plan_pressure is not None and plan_pressure.triggered_by == "context_pressure"


def test_live_cache_telemetry_provider_ttl_and_remaining_turns() -> None:
    # 1. Provider-aware TTL avoids falsely assuming 5-min expiration on DeepSeek or unknown custom providers
    assert resolve_cache_ttl_ms(provider="anthropic", cache_retention="short") == 300_000
    assert resolve_cache_ttl_ms(provider="anthropic", cache_retention="long") == 3_600_000
    assert resolve_cache_ttl_ms(provider="openai", cache_retention="short") == 600_000
    assert resolve_cache_ttl_ms(provider="deepseek", cache_retention="short") is None
    assert resolve_cache_ttl_ms(provider="custom-proxy", cache_retention="short") is None
    assert resolve_cache_ttl_ms(provider="deepseek", cache_retention="short", policy_ttl_ms=120_000) == 120_000

    def _build_branch(*, cache_read_tokens: int, input_tokens: int) -> SessionManager:
        mgr = SessionManager.in_memory()
        mgr.append_message(UserMessage(content="Debug module"))
        mgr.append_message(
            AssistantMessage(
                content=(ToolCallContent(id="t1", name="read", arguments={"path": "mod.py"}),),
                provider="custom",
                model="custom-llm",
                api="openai-completions",
                usage=Usage(input_tokens=input_tokens, output_tokens=50, cache_read_tokens=cache_read_tokens),
                stop_reason="tool_use",
                timestamp=10_000,
            )
        )
        mgr.append_message(
            ToolResultMessage(
                tool_call_id="t1",
                tool_name="read",
                content=(TextContent(text="x = 12345\n" * 600),),
                details={"op": "read", "path": "mod.py", "sha256": "v1", "offset": 1, "end_line": 600, "total_lines": 600},
            )
        )
        mgr.append_message(
            AssistantMessage(
                content=(ToolCallContent(id="t2", name="edit", arguments={"path": "mod.py"}),),
                provider="custom",
                model="custom-llm",
                api="openai-completions",
                usage=Usage(input_tokens=input_tokens, output_tokens=50, cache_read_tokens=cache_read_tokens),
                stop_reason="tool_use",
                timestamp=20_000,
            )
        )
        mgr.append_message(
            ToolResultMessage(
                tool_call_id="t2",
                tool_name="edit",
                content=(TextContent(text="Edited mod.py\n" + "context line\n" * 600),),
                details={"op": "edit", "path": "mod.py", "sha256": "v2"},
            )
        )
        mgr.append_message(
            AssistantMessage(
                content=(ToolCallContent(id="t3", name="read", arguments={"path": "other.py"}),),
                provider="custom",
                model="custom-llm",
                api="openai-completions",
                usage=Usage(input_tokens=input_tokens, output_tokens=50, cache_read_tokens=cache_read_tokens),
                stop_reason="tool_use",
                timestamp=30_000,
            )
        )
        mgr.append_message(
            ToolResultMessage(
                tool_call_id="t3",
                tool_name="read",
                content=(TextContent(text="other\n" * 500),),
                details={"op": "read", "path": "other.py", "sha256": "o1", "offset": 1, "end_line": 500, "total_lines": 500},
            )
        )
        return mgr

    policy = MaskingPolicy(
        enabled=True,
        protect_recent_turns=1,
        epoch_reclaim_threshold_tokens=1_000,
        cost_aware_breakeven=True,
    )

    # 2. Unlisted model (zero ModelCost) WITH live cache_read_tokens > 0 -> automatically protected!
    cached_custom = _build_branch(cache_read_tokens=4_000, input_tokens=500)
    assert (
        plan_epoch_collapse(
            cached_custom.get_branch(),
            policy=policy,
            current_time_ms=400_000,  # even after 6 min, unknown provider does not speculatively bust cache
            model_cost=ModelCost(),   # unlisted model: all zeros
            provider="custom",
            context_window=200_000,
        )
        is None
    )

    # 3. Confirmed uncached endpoint (real prompts >= 1024 across >=2 turns with 0 cache tokens)
    # -> freely reclaims stale reads even if a static catalog ModelCost is supplied!
    uncached = _build_branch(cache_read_tokens=0, input_tokens=4_000)
    ds_flash_cost = ModelCost(input=0.15, output=0.60, cache_read=0.003, cache_write=0.15)
    plan_uncached = plan_epoch_collapse(
        uncached.get_branch(),
        policy=policy,
        current_time_ms=40_000,
        model_cost=ds_flash_cost,
        provider="deepseek",
        context_window=200_000,
    )
    assert plan_uncached is not None and plan_uncached.triggered_by == "reclaim_threshold"

    # 4. Remaining turns tightening: near max_turns (remaining_turns=1), marginal collapse is suppressed
    low_discount_cost = ModelCost(input=2.0, output=8.0, cache_read=1.0, cache_write=2.0)  # 2x discount
    assert (
        plan_epoch_collapse(
            cached_custom.get_branch(),
            policy=policy,
            current_time_ms=40_000,
            model_cost=low_discount_cost,
            provider="openai",
            remaining_turns=8,
        )
        is not None
    )
    assert (
        plan_epoch_collapse(
            cached_custom.get_branch(),
            policy=policy,
            current_time_ms=40_000,
            model_cost=low_discount_cost,
            provider="openai",
            remaining_turns=1,
        )
        is None
    )


@pytest.mark.asyncio
async def test_session_recall_recovers_collapsed_outputs_and_searches_compacted_history() -> None:
    mgr = SessionManager.in_memory()
    mgr.append_message(UserMessage(content="Run integration suite and investigate failure."))
    mgr.append_message(_assistant_tool("t1", "bash", {"command": "pytest -vv"}, ts=10_000))
    raw_lines = [f"test_case_{i} PASSED" for i in range(1, 250)]
    raw_lines[41] = "UNIQUE_DIAGNOSTIC_MARKER: cache_key=alpha_9921"
    bash_entry = mgr.append_message(
        ToolResultMessage(
            tool_call_id="t1",
            tool_name="bash",
            content=(TextContent(text="\n".join(raw_lines)),),
            details={"op": "bash", "command": "pytest -vv", "exit_code": 0},
        )
    )
    # Add two recent turns so bash_entry can be collapsed
    mgr.append_message(_assistant_tool("t2", "bash", {"command": "echo step2"}, ts=20_000))
    mgr.append_message(ToolResultMessage(tool_call_id="t2", tool_name="bash", content=(TextContent(text="step2"),)))
    kept = mgr.append_message(
        AssistantMessage(
            content=(TextContent(text="Continuing work."),),
            provider="faux",
            model="faux-ctx",
            api="faux",
            stop_reason="stop",
            timestamp=30_000,
        )
    )

    plan = plan_epoch_collapse(
        mgr.get_branch(),
        policy=MaskingPolicy(
            protect_recent_turns=1,
            verbose_log_token_threshold=300,
            epoch_reclaim_threshold_tokens=300,
            cost_aware_breakeven=False,
        ),
        current_time_ms=35_000,
    )
    assert plan is not None
    mgr.append_epoch_collapse(
        epoch_id=plan.epoch_id,
        boundary_entry_id=plan.boundary_entry_id,
        collapsed=plan.collapsed,
        tokens_saved=plan.tokens_saved,
    )

    # Active LLM view shows the stub referencing session_recall(entry_id=...)
    active_msgs = mgr.build_active_messages()
    collapsed_msg = next(m for m in active_msgs if isinstance(m, ToolResultMessage) and m.tool_call_id == "t1")
    assert f"session_recall(entry_id={bash_entry.id!r})" in collapsed_msg.text
    assert "UNIQUE_DIAGNOSTIC_MARKER" not in collapsed_msg.text

    recall = SessionRecallTool(mgr)

    # 1. Exact paginated recovery by entry_id retrieves the verbatim raw output
    recalled = await recall.execute({"entry_id": bash_entry.id, "offset": 40, "limit": 5})
    assert not recalled.is_error
    assert "L42: UNIQUE_DIAGNOSTIC_MARKER: cache_key=alpha_9921" in recalled.content[0].text
    assert recalled.details["total_lines"] == 249

    # 2. After compaction hides earlier entries, keyword query still finds them
    mgr.append_compaction(
        summary="## Goal\nInvestigate tests.",
        first_kept_entry_id=kept.id,
        tokens_before=2_000,
    )
    search_res = await recall.execute({"query": "alpha_9921"})
    assert not search_res.is_error
    assert bash_entry.id in search_res.content[0].text
    assert "UNIQUE_DIAGNOSTIC_MARKER" in search_res.content[0].text
