from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from evals import live_summary_replay as probe
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    LLMRequest,
    SystemBlock,
    TextContent,
    UserMessage,
)
from stratum.ai.providers.base import FauxProvider
from stratum.context.compaction import SUMMARIZATION_SYSTEM_PROMPT


def test_reject_mismatched_public_recording_before_decoding(tmp_path: Path) -> None:
    sample = probe.SAMPLES[0]
    archive = tmp_path / "tasks" / f"datacurve__{sample.slug}" / "trajectory.json.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"unrecognized data")
    with pytest.raises(ValueError, match="pinned public release"):
        probe.public_rows(sample, tmp_path)


def summary_request() -> LLMRequest:
    return LLMRequest(
        model=probe.SUMMARY, system_blocks=[SystemBlock(SUMMARIZATION_SYSTEM_PROMPT)],
        messages=[UserMessage("recorded public text")], max_output_tokens=384,
    )


async def test_single_summary_guard_blocks_main_requests_and_retries() -> None:
    provider = FauxProvider([AssistantMessage((TextContent("one"),), "faux", "test", "faux")])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        guard = probe.SummaryOnly(provider, client)
        main = summary_request()
        main.model = probe.MAIN
        with pytest.raises(ValueError, match="configured summary"):
            guard.stream(main)
        call = guard.stream(summary_request())
        with pytest.raises(RuntimeError, match="One summary"):
            guard.stream(summary_request())
        assert (await call.result()).text == "one"
        assert guard.elapsed_ms is not None and len(provider.requests) == 1


async def test_probe_timeout_does_not_issue_another_call(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoResponse:
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            return AssistantEventStream()

    monkeypatch.setattr(probe, "TIMEOUT_SECONDS", 0.01)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        guard = probe.SummaryOnly(NoResponse(), client)
        with pytest.raises(TimeoutError):
            await guard.stream(summary_request()).result()
        with pytest.raises(RuntimeError, match="One summary"):
            guard.stream(summary_request())


def test_literal_or_modifier_is_not_confused_with_common_words() -> None:
    sample = probe.SAMPLES[1]
    assert not probe.anchor_matches(sample, "World or order")["Or"]
    assert probe.anchor_matches(sample, "Compose with Or(...)")["Or"]
