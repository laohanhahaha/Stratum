from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from evals.deepswe_report import render

from evals import deepswe_live as live
from stratum.agent import TraceRecorder


def sample(directory: Path) -> live.Task:
    return live.Task(directory, "example-image", "abcdef1", 10800, 1800)


async def test_balance_check_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.deepseek.com"
        assert request.url.path == "/user/balance"
        return httpx.Response(200, json={"is_available": False})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RuntimeError, match="balance unavailable"):
            await live.check_balance(client)


def test_only_official_question_is_loaded(tmp_path: Path) -> None:
    (tmp_path / "instruction.md").write_text("original question", encoding="utf-8")
    (tmp_path / "trajectory.json").write_text("old answer", encoding="utf-8")
    task = sample(tmp_path).question()
    assert task.prompt == "original question"
    assert not task.reference_edits and task.gold_patch is None
    for slug in live.EXCLUDED:
        with pytest.raises(ValueError, match="Excluded"):
            sample(tmp_path / slug).question()


async def test_isolated_command_and_separate_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []
    task = sample(tmp_path)
    command = "printf '%s' hello"

    async def docker(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(args)
        output = b""
        if args[-2:] == ("rev-parse", "HEAD"):
            output = b"abcdef1" + b"0" * 33
        elif args[-1] == "/logs/verifier/reward.json":
            output = b'{"reward": 0}'
        elif args[:2] == ("exec", "-i"):
            assert kwargs["stdin"] == command.encode()
            assert command not in args
            output = b"hello"
        return subprocess.CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(live, "docker", docker)
    async with live.container(task, "agent") as name:
        result = await live.TaskSandbox(name).execute(command)
        assert result.stdout == "hello" and result.isolated
    assert not any("/tests" in part or "/solution" in part for args in calls for part in args)
    assert (await live.grade(task, tmp_path))["reward"] == 0
    starts = [args for args in calls if args[0] == "run"]
    assert len(starts) == 2
    for args in starts:
        assert "--network=none" in args and "--cap-drop=ALL" in args
        assert not set(args) & {"--env", "-e", "--mount", "--volume", "-v"}
    assert name not in starts[1]
    assert sum(args[0] == "rm" for args in calls) == 2


async def test_balance_retry_and_verifier_resume_do_not_duplicate_paid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = sample(tmp_path / "source" / "example")
    output = tmp_path / task.slug
    output.mkdir()
    (output / "session.jsonl").touch()
    trace = TraceRecorder(path=output / "trace.jsonl")
    trace.record_event("llm_call", "model", "deepseek", status="error", error="HTTP 402")
    live.save(output / "result.json", {"status": "run_error", "peak_prompt": 0})
    assert live.report([task], tmp_path)["counts"] == {"balance_blocked": 1}
    events: list[str] = []

    async def prepare_image(image: str) -> bool:
        return False

    async def solve(task: live.Task, output: Path, config: str, row: dict[str, Any], registry: live.ProviderRegistry) -> None:
        events.append("solve")
        row.update(status="submitted", compactions=2, cost_usd=0.01)
        (output / "model.patch").write_bytes(b"diff")

    async def grade(task: live.Task, output: Path) -> dict[str, Any]:
        assert (output / "model.patch").read_bytes() == b"diff"
        events.append("grade")
        if events.count("grade") == 1:
            raise RuntimeError("interrupted")
        return {"reward": 1}

    monkeypatch.setattr(live, "prepare_image", prepare_image)
    monkeypatch.setattr(live, "solve", solve)
    monkeypatch.setattr(live, "grade", grade)
    for status in ("verifier_error", "graded", "graded"):
        await live.run_task(task, tmp_path, "session_async_128k", asyncio.Lock(), live.ProviderRegistry())
        result = live.report([task], tmp_path)
        assert result["counts"] == {status: 1}
        assert result["graded"] == result["passed"] == int(status == "graded")
        assert result["known_cost_usd"] == 0.01
        assert result["multiple_compactions"] == 1
    assert events == ["solve", "grade", "grade"]


@pytest.mark.parametrize("code", [522, 524])
async def test_network_interruption_preserves_prior_usage(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = sample(tmp_path / "source" / "example")
    output = tmp_path / task.slug
    attempt = output / "attempt-1"
    attempt.mkdir(parents=True)
    (attempt / "session.jsonl").touch()
    trace = TraceRecorder(path=attempt / "trace.jsonl")
    trace.record_event("llm_call", "model", "deepseek", status="error", error=f"HTTP {code} timeout")
    live.save(output / "result.json", {
        "status": "run_error", "attempt": attempt.name, "cost_usd": 0.125, "calls": 64,
        "previous_cost_usd": 0.25, "previous_calls": 12,
    })
    assert code in live.RETRY.retryable_status_codes
    assert live.task_result(output)["status"] == "network_interrupted"

    async def prepare_image(image: str) -> bool:
        return False

    async def solve(task: live.Task, output: Path, config: str, row: dict[str, Any], registry: live.ProviderRegistry) -> None:
        row.update(status="submitted", cost_usd=0.5, calls=10, patch_bytes=4)

    async def grade(task: live.Task, output: Path) -> dict[str, Any]:
        return {"reward": 1}

    monkeypatch.setattr(live, "prepare_image", prepare_image)
    monkeypatch.setattr(live, "solve", solve)
    monkeypatch.setattr(live, "grade", grade)
    await live.run_task(task, tmp_path, "session_async_128k", asyncio.Lock(), live.ProviderRegistry())
    assert live.read_result(attempt / "interrupted.json")["failure"] == f"HTTP {code}"
    result = live.report([task], tmp_path)
    assert result["calls"] == 86 and result["known_cost_usd"] == 0.875
    assert result["tasks"][0]["grade_detail"] == "passed"


def test_observed_switches_use_actual_successful_prompts() -> None:
    trace = TraceRecorder()
    trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 105000})
    trace.record_event("context_compaction", "harness", "compact", attributes={
        "tokens_after": 35000, "ready_at_commit": True, "foreground_wait_ms": 0, "summary_truncated": True,
    })
    trace.record_event("llm_call", "model", "main", status="error", attributes={"prompt_tokens": 1})
    trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 0})
    trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 48700})
    trace.record_event("tool_exec", "tool", "bash")
    trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 98000})
    trace.record_event("tool_exec", "tool", "bash")
    trace.record_event("context_compaction", "harness", "compact")
    first, last = live.observed_switches(trace.spans)
    assert first["previous_prompt"] == 105000 and first["next_prompt"] == 48700
    assert first["estimated_after"] == 35000 and first["following_tools"] == 2
    assert first["ready"] and first["truncated"] and first["wait_ms"] == 0
    assert last["previous_prompt"] == 98000 and last["next_prompt"] is None
    assert last["following_tools"] == 0


async def test_reverse_batch_leaves_forward_workers_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suite = [sample(tmp_path / "source" / f"item-{index}") for index in range(11)]
    (tmp_path / suite[9].slug).mkdir()
    started: list[str] = []

    async def run_task(task: live.Task, root: Path, *args: Any) -> None:
        (root / task.slug).mkdir()
        started.append(task.slug)
        await asyncio.sleep(0)

    monkeypatch.setattr(live, "run_task", run_task)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        await live.run_batch(suite, suite, tmp_path, 3, client, from_end=True)
    assert started == ["item-10", "item-8"]
    assert (tmp_path / "reverse.json").exists() and not (tmp_path / "latest.json").exists()


def test_report_distinguishes_verifier_results_and_inflight_cost(tmp_path: Path) -> None:
    task = sample(tmp_path / "source" / "active")
    output = tmp_path / task.slug
    attempt = output / "attempt-1"
    attempt.mkdir(parents=True)
    trace = TraceRecorder(path=attempt / "trace.jsonl")
    trace.record_event("llm_call", "model", "main", attributes={"cost_usd": 0.25, "prompt_tokens": 100000})
    usage = {"cost": {"total": 0.125}}
    trace.record_event("context_prefetch", "harness", "started", attributes={"usage": usage})
    trace.record_event("context_compaction", "harness", "compact", attributes={
        "usage": usage, "tokens_before": 105000, "tokens_after": 35000,
    })
    trace.record_event("context_prefetch", "harness", "discarded", attributes={"usage": usage})
    live.save(output / "result.json", {"status": "solving", "window": 131072, "attempt": attempt.name})
    snapshot = live.report([task], tmp_path)
    assert snapshot["known_cost_usd"] == 0.5 and snapshot["observed_after"] == 0
    assert snapshot["graded"] == 0 and snapshot["compactions"] == 1
    row = {"reward": {"reward": 0}, "patch_bytes": 0}
    assert live.grade_detail(output, row) == "empty_patch"
    row["patch_bytes"] = 42
    assert live.grade_detail(output, row) == "tests_incomplete_or_failed"
    (output / "verifier.log").write_text("[build failed]", encoding="utf-8")
    assert live.grade_detail(output, row) == "build_failure_in_log"
    assert live.grade_detail(output, {**row, "reward": {"reward": 0, "apply_failed": True}}) == "apply_failed"


def test_markdown_limits_performance_metrics_to_graded_tasks(tmp_path: Path) -> None:
    suite = [sample(tmp_path / "source" / name) for name in ("finished", "queued", "active")]
    root = tmp_path / "session_async_128k"
    for task in (suite[0], suite[2]):
        attempt = root / task.slug / "attempt-1"
        attempt.mkdir(parents=True)
        trace = TraceRecorder(path=attempt / "trace.jsonl")
        trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 104000})
        trace.record_event("context_compaction", "harness", "compact", attributes={
            "tokens_before": 105000, "tokens_after": 36000, "summary_prompt_tokens": [60000],
        })
        trace.record_event("llm_call", "model", "main", attributes={"prompt_tokens": 44000})
        row: dict[str, Any] = {"status": "solving", "task_id": task.slug, "attempt": attempt.name, "window": 131072}
        if task == suite[0]:
            row.update(live.trace_metrics(trace.spans, 131072))
            row.update(status="graded", reward={"reward": 1}, patch_bytes=123)
        live.save(attempt.parent / "result.json", row)
    snapshot = live.report(suite, root)
    assert snapshot["compactions"] == 2 and snapshot["measured_waits"] == 0
    text = render(snapshot, "report.json")
    assert "**1/3**" in text and "**1/1" in text
    assert "0/1" in text and "0.000 秒" not in text
    assert "104,000" in text and "44,000" in text and "36,000" in text
    assert "60,000" in text and "120,000" not in text


def test_limit_includes_existing_and_inflight_tasks_across_restarts(tmp_path: Path) -> None:
    suite = [sample(tmp_path / "source" / f"item-{index}") for index in range(30)]
    suite.insert(0, sample(tmp_path / "source" / next(iter(live.EXCLUDED))))
    selected = live.select_tasks(suite, tmp_path, live.DEFAULT_LIMIT)
    assert len(selected) == 25 and selected == suite[1:26]
    for task, status in zip(selected, ["graded"] * 21 + ["solving", "preparing", "grading", "verifier_error"], strict=True):
        output = tmp_path / task.slug
        output.mkdir()
        live.save(output / "result.json", {"status": status})
    assert live.select_tasks(suite, tmp_path, 25) == [selected[-1]]
    assert live.select_tasks(suite, tmp_path, 25, [suite[-1].slug]) == []
    assert live.select_tasks(suite, tmp_path, 26) == [selected[-1], suite[26]]
    live.save(tmp_path / selected[-1].slug / "result.json", {"status": "paused"})
    assert live.select_tasks(suite, tmp_path, 25) == [suite[26]]
    assert live.select_tasks(suite, tmp_path, 25, [selected[-1].slug]) == [selected[-1]]
    with pytest.raises(ValueError, match="positive"):
        live.select_tasks(suite, tmp_path, 0)
