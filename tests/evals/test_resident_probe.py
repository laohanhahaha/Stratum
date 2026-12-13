from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Never

import httpx
import pytest

from evals import resident_probe as probe
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    SystemBlock,
    TextContent,
    ToolSchema,
    Usage,
    UserMessage,
)
from stratum.context.compaction import SUMMARIZATION_SYSTEM_PROMPT, input_safety_limit

ANSWER = {
    "base_branch": "main",
    "must_commit": True,
    "may_leave_intended_edits_uncommitted": False,
    "latest_source_edit": "packages/core/src/query/query.ts",
    "test_write": None,
}
LARGE_ANSWER = {**ANSWER, "test_write": "packages/core/tests/aspect.test.ts"}
FOLLOWUP = {
    "min_traits": 2,
    "relations_allowed": False,
    "previous_source_edit": "packages/core/src/query/utils/check-query.ts",
}


def recording() -> probe.Recording:
    return probe.Recording(
        [UserMessage("original " + "a" * 280_000), UserMessage("progress " + "b" * 100_000)],
        recap="recent " + "c" * 24_000,
        normal="n" * 20_000,
        large="l" * 60_000,
    )


def test_score_distinguishes_missing_and_null_and_accepts_fenced_json() -> None:
    fenced = f"  ```json\n{json.dumps(ANSWER)}\n```\n"
    assert probe.score(fenced, large=False, followup=False)["all_correct"]
    missing = {key: value for key, value in ANSWER.items() if key != "test_write"}
    for answer, large in [(missing, False), (ANSWER, True), (LARGE_ANSWER, False)]:
        result = probe.score(json.dumps(answer), large=large, followup=False)
        assert not result["all_correct"] and not result["matches"]["test_write"]
    for text in ("not JSON", "null", "[]"):
        assert not any(probe.score(text, large=False, followup=False)["matches"].values())


def test_score_requires_json_booleans_and_integers() -> None:
    wrong_flags = {**ANSWER, "must_commit": 1, "may_leave_intended_edits_uncommitted": 0}
    flags = probe.score(json.dumps(wrong_flags), large=False, followup=False)["matches"]
    assert not flags["must_commit"] and not flags["may_leave_intended_edits_uncommitted"]
    wrong_types = {**FOLLOWUP, "min_traits": 2.0, "relations_allowed": 0}
    traits = probe.score(json.dumps(wrong_types), large=False, followup=True)["matches"]
    assert not traits["min_traits"] and not traits["relations_allowed"]


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> Never:
        pytest.fail("Offline resident probe must not contact a live provider")

    transport = httpx.MockTransport(unexpected)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    monkeypatch.setattr(probe.DEFAULT_REGISTRY, "get", unexpected)


async def test_offline_cli_never_selects_live_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "offline.json"
    monkeypatch.setattr(probe, "load_recording", recording)
    monkeypatch.setattr(sys, "argv", ["resident_probe", "--output", str(output)])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused")
    async with asyncio.timeout(5):
        await probe.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["mode"] == "offline" and report["model"] == "faux"
    assert [run["case"] for run in report["runs"]] == list(probe.CASES)
    assert all(run["status"] == "completed" and run["summary_calls"] == 1 for run in report["runs"])


def reply(text: str) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "faux", "probe", "faux", usage=Usage(input_tokens=17, output_tokens=3))


async def test_probe_allows_only_one_summary_and_two_bounded_questions() -> None:
    adapter = FauxProvider([reply("summary"), reply("answer"), reply("followup")])
    question = LLMRequest(
        model=probe.MAIN, system_blocks=[SystemBlock(probe.SYSTEM)],
        messages=[UserMessage(probe.QUESTION)], max_output_tokens=256,
    )
    summary = LLMRequest(
        model=probe.SUMMARY, system_blocks=[SystemBlock(SUMMARIZATION_SYSTEM_PROMPT)],
        messages=[UserMessage("recorded text")], max_output_tokens=2048,
    )
    async with httpx.AsyncClient() as client:
        guard = probe.ProbeProvider(adapter, client, "recap")
        for invalid in (
            replace(question, tools=[ToolSchema("read", "read", {})]),
            replace(question, extra_headers={"x-test": "value"}),
            replace(question, model=replace(probe.MAIN, base_url="https://example.invalid")),
            replace(question, max_output_tokens=257),
            replace(question, system_blocks=[]),
        ):
            with pytest.raises(ValueError):
                guard.stream(invalid)
        with pytest.raises(RuntimeError):
            guard.stream(summary)
        recap = guard.stream(replace(question, messages=[UserMessage("Recap the latest recorded progress.")]))
        assert (await recap.result()).text == "recap" and not adapter.requests
        for limit in (0, 2049):
            with pytest.raises(RuntimeError):
                guard.stream(replace(summary, max_output_tokens=limit))
        with pytest.raises(RuntimeError):
            guard.stream(replace(question, messages=[UserMessage("unrelated question")]))
        first = guard.stream(summary)
        with pytest.raises(RuntimeError):
            guard.stream(summary)
        assert (await first.result()).text == "summary"
        assert (await guard.stream(question).result()).text == "answer"
        followup = replace(question, messages=[UserMessage(probe.FOLLOWUP)])
        assert (await guard.stream(followup).result()).text == "followup"
        with pytest.raises(RuntimeError):
            guard.stream(followup)
        assert adapter.requests == [summary, question, followup]


async def test_probe_timeout_reports_error_after_cancelling_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    class StalledSummary:
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            return AssistantEventStream()

    monkeypatch.setattr(probe, "TIMEOUT_SECONDS", 0.2)
    async with httpx.AsyncClient() as client:
        report = await probe.run_case("ready", recording(), StalledSummary(), client)
    assert report["status"] == "error" and report["error"] == "TimeoutError"
    assert report["summary_calls"] == 1 and report["main_calls"] == 0


@pytest.mark.parametrize("large", [False, True])
async def test_immediate_followup_reuses_pending_summary_at_safe_boundary(large: bool) -> None:
    pending = AssistantEventStream()
    summarizing = asyncio.Event()
    answering = asyncio.Event()

    class ControlledProvider(FauxProvider):
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            if request.model == probe.SUMMARY:
                summarizing.set()
                return pending
            answering.set()
            return super().stream(request, **kwargs)

    adapter = ControlledProvider([reply(json.dumps(LARGE_ANSWER if large else ANSWER)), reply(json.dumps(FOLLOWUP))])
    case = "large_immediate" if large else "immediate"
    async with httpx.AsyncClient() as client, asyncio.timeout(5), asyncio.TaskGroup() as group:
        run = group.create_task(probe.run_case(case, recording(), adapter, client))
        await summarizing.wait()
        if large:
            assert not answering.is_set()
        else:
            await answering.wait()
            assert len(adapter.requests) == 1
        pending.finish(reply("The original task was preserved"))
        report = await run
    limit = input_safety_limit(probe.MAIN.context_window, probe.ABLATION_CONFIGS["session_async_128k"].compaction_settings)
    assert report["status"] == "completed" and report["idle_starts"] == report["summary_calls"] == 1
    assert (report["with_question"] >= limit) is large
    assert report["main_calls"] == report["commit_on_question"] == (1 if large else 2)
    assert report["usage"]["total_tokens"] == 20 * (report["main_calls"] + 1)
    answers = report["answers"]
    assert answers[0]["state_at_input"] == "running" and answers[0]["compacted"] is large
    assert all(answer["question_retained"] and answer["all_correct"] and answer["estimated_input"] <= limit for answer in answers)
    assert answers[-1]["compacted"]
    assert report["commit"]["ready_at_commit"] is not large
    if large:
        assert report["commit"]["foreground_wait_ms"] > 0
    else:
        assert answers[1]["state_at_input"] == "ready" and report["commit"]["foreground_wait_ms"] == 0
        assert any(message.text == json.dumps(ANSWER) for message in adapter.requests[1].messages)
