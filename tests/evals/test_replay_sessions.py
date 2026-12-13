from __future__ import annotations

import pytest
from evals.replay_sessions import (
    MAP_TOKENS,
    Recording,
    Stats,
    Timing,
    Turn,
    aggregate,
    evaluate,
    measure,
    simulate,
)


def recording(*responses: int) -> Recording:
    return Recording([Turn(0, response, response) for response in responses])


def test_measure_skips_errors_and_incomplete_tail_and_ignores_later_usage_resets() -> None:
    data = measure([
        {"role": "user", "content": [{"text": "ab"}]},
        {"role": "assistant", "stop_reason": "error"},
        {
            "role": "assistant", "usage": {"input": 100}, "stop_reason": "toolUse",
            "content": [
                {"type": "reasoning", "text": "Inspect"},
                {"type": "tool_call", "name": "read", "arguments": {}},
                {"type": "tool_call", "name": "list", "arguments": {}},
            ],
        },
        {"role": "tool", "tool_name": "read", "is_error": False, "content": [{"text": "a" * 10_000}]},
        {"role": "tool", "tool_name": "list", "is_error": True},
        {"role": "assistant", "usage": {"input": 7}, "stop_reason": "stop"},
        {"role": "assistant", "content": [{"type": "tool_call", "name": "read", "arguments": {}}]},
    ])
    assert (len(data.turns), data.errors, data.incomplete, data.pairs) == (2, 1, 1, 2)
    first, second = data.turns
    assert first.instruction + data.prefix == 100
    assert first.response > first.transcript
    assert not first.completed and second.completed
    assert simulate(data, "sync", 128, Timing()).peak_input == 100 + first.response


def test_reject_mismatched_tool_result() -> None:
    with pytest.raises(ValueError, match="Unpaired tool call"):
        measure([
            {"role": "assistant", "content": [{"type": "tool_call", "name": "read", "arguments": {}}]},
            {"role": "tool", "tool_name": "write"},
        ])


def test_guard_uses_larger_estimate_and_rebases_recorded_usage_on_first_commit() -> None:
    sample = Recording([
        Turn(0, 50_000, 10_000),
        Turn(0, 30_000, 10_000, reported_input=102_000, reported_growth=4_000),
        Turn(0, 5_000, 5_000, reported_input=200_000, reported_growth=6_000),
        Turn(0, 1, 1),
    ])
    run = simulate(sample, "sync", 128, Timing())
    assert run.commits == [3]
    assert run.post_tokens == [768 + MAP_TOKENS + 30_000]
    assert run.usage_above_local == 2
    assert run.peak_input == 50_000
    assert run.unsafe_requests == 0


def test_guard_does_not_drop_local_growth_after_a_provider_side_reset() -> None:
    sample = Recording([
        Turn(0, 70_000, 10_000),
        Turn(0, 36_000, 10_000, reported_input=1_000, reported_growth=500),
        Turn(0, 1, 1),
    ])
    run = simulate(sample, "sync", 128, Timing())
    assert run.commits == [3]
    assert run.usage_above_local == 0


def test_multiple_commits_replace_old_summary_and_keep_the_new_delta_exactly_once() -> None:
    sample = recording(70_000, 30_000, 7_000, 33_000, 30_000, 7_000, 0)
    run = simulate(sample, "async", 128, Timing(summary_ms=2_000))
    assert run.commits == [4, 7]
    assert run.started == run.ready_at_crossing == run.crossings_with_draft == 2
    assert run.post_tokens == [768 + MAP_TOKENS + 37_000] * 2
    assert run.summary_input == 70_000 + 768 + 70_000
    assert run.wait_ms == run.discarded == 0


def test_unfinished_draft_can_serve_old_view_until_safety_limit_then_only_waits_the_remainder() -> None:
    sample = recording(70_000, 30_000, 7_000, 5_067, 0)
    run = simulate(sample, "session_async", 128, Timing())
    assert run.ready_at_crossing == 0
    assert run.crossings_with_draft == run.deferred == run.blocked == 1
    assert run.commits == [5]
    assert run.wait_ms == 11_000
    assert run.post_tokens == [768 + MAP_TOKENS + 42_067]
    assert run.peak_input == 107_000


def test_followup_during_idle_draft_preserves_user_input_and_waits_only_under_pressure() -> None:
    sample = recording(70_000, 30_000)
    sample.turns.append(Turn(13_000, 0, 0))
    no_gap = simulate(sample, "session_async", 128, Timing(gap_ms=0))
    brief = simulate(sample, "session_async", 128, Timing(gap_ms=5_000))
    ready = simulate(sample, "session_async", 128, Timing(gap_ms=20_000))
    assert [run.followup_wait_ms for run in (no_gap, brief, ready)] == [15_000, 10_000, 0]
    assert [run.blocked_followups for run in (no_gap, brief, ready)] == [1, 1, 0]
    assert brief.started == brief.idle_started == brief.completed_followups == 1
    assert ready.post_tokens == brief.post_tokens == [768 + MAP_TOKENS + 43_000]


@pytest.mark.parametrize("completed", [False, True])
def test_only_session_strategy_carries_draft_over_a_successful_prompt(completed: bool) -> None:
    sample = recording(70_000, 30_000)
    sample.turns.extend([Turn(0, 7_000, 0, completed), Turn(100, 0, 0)])
    request_only = simulate(sample, "async", 128, Timing(gap_ms=20_000))
    session = simulate(sample, "session_async", 128, Timing(gap_ms=20_000))
    assert request_only.discarded == request_only.fallback == 1
    assert request_only.discarded_input == 70_000
    assert session.discarded == session.fallback == int(not completed)
    assert session.wait_ms == (0 if completed else 15_000)
    assert session.followups == 1


def test_overshoot_falls_back_to_sync_and_unsplittable_inputs_are_reported() -> None:
    fallback = simulate(recording(70_000, 50_000, 1), "async", 128, Timing())
    assert fallback.fallback == fallback.blocked == 1
    assert fallback.wait_ms == 15_000
    assert fallback.unsafe_requests == 0
    risk = simulate(recording(140_000, 1), "async", 128, Timing())
    assert risk.no_cut == risk.unsafe_requests == 1
    assert not risk.commits


def test_aggregate_uses_event_counts_and_reports_undefined_rates() -> None:
    assert aggregate([], 200_000)["ready_rate"] is None
    totals = aggregate([
        Stats(requests=10, started=2, crossings_with_draft=1, ready_at_crossing=1, discarded=1, followups=1),
        Stats(requests=20, started=3, crossings_with_draft=3, ready_at_crossing=1, followups=3, blocked_followups=1),
    ], 200_000)
    assert totals["ready_rate"] == 0.5
    assert totals["discard_rate"] == 0.2
    assert totals["followup_blocked_rate"] == 0.25
    assert totals["post_fraction"]["p95"] is None


def test_evaluate_separates_simulated_normal_followups_from_recorded_interruptions() -> None:
    sample = recording(70_000)
    sample.turns.extend([Turn(0, 30_000, 0, False), Turn(13_000, 0, 0)])
    report, details = evaluate({"sample": sample}, Timing())
    assert len(report["groups"]) == len(details) == 9
    session = report["groups"]["session_async_128k"]
    assert session["idle_started"] == 0
    assert session["wait_ms"] == 15_000
    gaps = session["assume_all_followups_after_success_gap_ms"]
    assert gaps[5_000]["wait_ms"] == 10_000
    assert gaps[20_000]["wait_ms"] == 0
    with pytest.raises(ValueError, match="non-negative"):
        Timing(turn_ms=-1)
