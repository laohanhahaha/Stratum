from __future__ import annotations

from typing import Any

import pytest
from evals.long_horizon import audit_trajectory
from evals.replay_long_horizon import recorded_prefix, replay


def test_observed_input_and_estimated_pre_turn_crossings_are_independent() -> None:
    rows = [
        {"role": "assistant", "usage": {"input": 204_000, "output": 13_600}},
        {"role": "assistant", "usage": {"input": 217_600, "output": 0}},
        {"role": "tool", "tool_name": "read", "content": [{"text": "abc"}]},
        {"role": "assistant", "usage": {"input": 203_000, "output": 1}},
        {"role": "tool", "tool_name": "write", "is_error": False},
        {"role": "assistant", "usage": {"input": 217_500, "cacheRead": 101}},
        {"role": "tool", "tool_name": "edit", "is_error": True},
        {"role": "tool", "tool_name": "edit", "is_error": False},
    ]
    result = audit_trajectory(rows)
    assert result["peak_input"] == 217_601
    assert result["first_input_crossing"] == 4
    assert result["first_estimated_crossing"] == 3
    assert result["writes_after_input"] == 1
    assert result["writes_after_estimate"] == 2
    assert result["first_estimated_soft"] == 2


def test_final_output_without_another_request_cannot_trigger_governance() -> None:
    rows = [{"role": "assistant", "usage": {"input": 210_000, "output": 20_000}}]
    result = audit_trajectory(rows)
    assert result["first_input_crossing"] is None
    assert result["first_estimated_crossing"] is None


def test_replay_rejects_a_mismatched_recorded_observation() -> None:
    rows = [
        {"role": "user"},
        {"role": "assistant", "stop_reason": "toolUse", "content": [{"type": "tool_call", "name": "read"}]},
        {"role": "tool", "tool_name": "edit"},
    ]
    with pytest.raises(ValueError, match="Unpaired call"):
        recorded_prefix(rows, 1)


@pytest.mark.parametrize("config", ["summary_272k", "async_272k"])
async def test_replay_uses_fresh_input_estimates_after_the_first_compaction(config: str) -> None:
    rows: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Continue editing"}]}]
    for tokens in (204_000, 218_000, 228_000, 238_000):
        rows.extend([
            {
                "role": "assistant", "stop_reason": "toolUse", "usage": {"input": tokens},
                "content": [{"type": "tool_call", "name": "edit", "arguments": {"path": "sample.py"}}],
            },
            {"role": "tool", "tool_name": "edit", "is_error": False, "content": [{"text": str(tokens)}]},
        ])
    result = await replay(rows, config, tail_turns=1)
    assert result["prefetch_turn"] == (2 if config == "async_272k" else None)
    assert result["commit_turn"] == 3
    assert result["recorded_writes_from_commit"] == 2
    assert result["tool_pairs"] == 4
    assert result["summary_calls"] == 1
