from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from evals.tasks import EvalTask

from evals import resident_session as resident
from stratum.agent import AgentSession, TraceRecorder
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    Usage,
)
from stratum.ai.types import CostBreakdown
from stratum.session import SessionManager


def test_resident_sequence_requires_distinct_non_overlapping_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = resident.select_tasks()
    assert [task.id for task in tasks] == list(resident.TASK_IDS)
    assert all(task.reverse_test_patch for task in tasks)
    with pytest.raises(ValueError, match="distinct"):
        resident.select_tasks([tasks[0].id, tasks[0].id])
    with pytest.raises(ValueError, match="Overlapping"):
        resident.select_tasks([tasks[1].id, "mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1"])
    mismatched = [tasks[0], replace(tasks[1], base_commit="other")]
    monkeypatch.setattr(resident, "load_tasks", lambda _: mismatched)
    with pytest.raises(ValueError, match="base commit"):
        resident.select_tasks([task.id for task in mismatched])


def test_masking_drops_original_git_history_and_restores_tests_only_in_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = EvalTask(
        id="mask", title="mask", prompt="repair", files={"code.py": "answer\n", "test.py": "hidden\n"},
        setup_patch="diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-answer\n+stub\n",
        test_patch=("diff --git a/test.py b/test.py\ndeleted file mode 100644\n"
                    "--- a/test.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-hidden\n"),
        reverse_test_patch=True,
    )

    def verify(root: Path, command: str, **options: Any) -> tuple[bool, str]:
        assert options["docker_image"] == resident.IMAGE
        assert options["overlay_patch"] is False
        assert command == "PYTHONPATH=/testbed pytest -q"
        assert (root / "test.py").read_text() == "hidden\n"
        assert (root / "code.py").read_text() == "attempt\n"
        return True, "passed"

    monkeypatch.setattr(resident, "verify_workspace", verify)
    with resident.masked_baseline([task]) as baseline:
        assert not (baseline / "test.py").exists()
        history = subprocess.check_output(["git", "log", "--all", "-p"], cwd=baseline, text=True)
        assert "stub" in history and "answer" not in history and "hidden" not in history
        (baseline / "code.py").write_text("attempt\n")
        (baseline / "test.py").write_text("model-created\n")
        assert resident.grade(baseline, baseline, task)["passed"]
        assert (baseline / "test.py").read_text() == "model-created\n"


def test_trace_metrics_distinguish_no_trigger_from_hidden_wait_and_waste() -> None:
    recorder = TraceRecorder()
    assert resident.trace_metrics([], 1000)["compactions"] == 0
    for prompt, cached in [(100, 0), (950, 900)]:
        recorder.record_event("llm_call", "model", "faux", attributes={
            "prompt_tokens": prompt, "output_tokens": 60, "cache_read_tokens": cached,
        })
    recorder.record_event("context_prefetch", "harness", "started", attributes={"idle": True})
    recorder.record_event("context_compaction", "harness", "context_compaction", attributes={
        "tokens_before": 840, "tokens_after": 320, "ready_at_commit": True, "foreground_wait_ms": 0,
    })
    recorder.record_event("context_prefetch", "harness", "started")
    recorder.record_event("context_prefetch", "harness", "discarded", attributes={
        "usage": Usage(cost=CostBreakdown(input=0.002)).to_dict(),
    })
    metrics = resident.trace_metrics(recorder.spans, 1000)
    assert metrics["ready"] == metrics["compactions"] == 1
    assert metrics["watermarks"] == [[840, 320]]
    assert metrics["foreground_wait_ms"] == 0
    assert metrics["discarded"] == metrics["idle_starts"] == metrics["overflows"] == 1
    assert metrics["prefetches"] == 2
    assert metrics["cache_hit"] == pytest.approx(900 / 1050)
    assert metrics["discarded_cost_usd"] == 0.002


async def test_resident_run_reuses_one_agent_and_grades_final_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = [EvalTask(id=name, title=name, prompt=name) for name in ("first", "second", "third")]
    provider = FauxProvider([
        AssistantMessage((TextContent(f"done {task.id}"),), "faux", "model", "faux", usage=Usage(input_tokens=10))
        for task in tasks
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=ModelSpec("faux", "model", "faux"), registry=registry)
    baseline = tmp_path / "masked"
    baseline.mkdir()
    resident._init_clean_git_repo(baseline)
    grades: list[tuple[str, str]] = []

    def build(workspace: Path, cfg: resident.AblationConfig, trace: TraceRecorder) -> AgentSession:
        agent.trace = trace
        return agent

    def verify(snapshot: Path, source: Path, task: EvalTask) -> dict[str, Any]:
        assert source == baseline and snapshot != source
        grades.append((snapshot.name, task.id))
        return {"task_id": task.id, "passed": True}

    monkeypatch.setattr(resident, "build_agent", build)
    monkeypatch.setattr(resident, "grade", verify)
    cfg = resident.ABLATION_CONFIGS["session_async_128k"]
    result = await resident.run_sequence(tasks, cfg, baseline, tmp_path, gap=0, timeout=5, budget=1)
    assert [message.text for message in provider.requests[-1].messages] == [
        "first", "done first", "second", "done second", "third",
    ]
    assert result["usage"]["total_tokens"] == 30
    assert result["calls"] == len(tasks)
    assert result["status"] == "complete"
    assert len(list((tmp_path / "patches").glob("*.patch"))) == 3
    assert all(row["first_response_ms"] is not None for row in result["tasks"])
    assert grades == [
        ("snapshot_0", "first"), ("snapshot_2", "first"),
        ("snapshot_1", "second"), ("snapshot_2", "second"), ("snapshot_2", "third"),
    ]
    path = tmp_path / f"{cfg.name}.json"
    assert json.loads(path.read_text()) == result
    assert resident.audit_sequence(path)["final_passed"] == 3
    result["usage"]["input_tokens"] += 1
    resident.save(path, result)
    with pytest.raises(ValueError, match="token counts"):
        resident.audit_sequence(path)


async def test_live_assembly_keeps_session_outside_repository(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    cfg = resident.ABLATION_CONFIGS["session_async_128k"]
    agent = resident.build_agent(root, cfg, TraceRecorder(path=tmp_path / "trial.trace.jsonl"))
    provider = FauxProvider([AssistantMessage((TextContent("saved"),), "faux", "model", "faux")])
    registry = ProviderRegistry()
    registry.register(agent.model.api, provider)
    agent.registry = registry
    await resident.run_prompt(agent, EvalTask("task", "task", "request"), timeout=5, budget=1)
    await agent.aclose()
    restored = SessionManager.open(tmp_path / f"{cfg.name}.session.jsonl")
    assert [message.text for message in restored.build_active_messages()] == ["request", "saved"]
    assert not list(root.rglob("*.jsonl"))


async def test_cost_limit_does_not_override_the_compaction_policy() -> None:
    provider = FauxProvider([
        AssistantMessage((TextContent("expensive"),), "faux", "model", "faux", usage=Usage(cost=CostBreakdown(input=1))),
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=ModelSpec("faux", "model", "faux"), registry=registry)
    row = await resident.run_prompt(agent, EvalTask("task", "task", "task"), timeout=3, budget=0.1)
    assert row["error"] == "cost_limit"
    assert not agent.is_running and agent.budget_config.max_cost_usd is None
    await agent.aclose()
