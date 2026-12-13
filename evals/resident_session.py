"""Run a matched FeatureBench sequence in one workspace and session per strategy."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

from stratum.agent import (
    AgentSession,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    CodingAgentConfig,
    TraceRecorder,
    TraceSpan,
    build_coding_agent,
)
from stratum.ai import AssistantMessage, Usage, resolve_model
from stratum.context.compaction import (
    compute_compaction_threshold,
    input_safety_limit,
    prefetch_threshold,
    resolve_effective_context_window,
)
from stratum.policy import DockerSandbox, SandboxConfig, WorkspacePolicyGuard
from stratum.session import SessionManager

from .configs import ABLATION_CONFIGS, RESIDENT_WINDOWS_K, AblationConfig
from .runner import _system_prompt_for_eval
from .tasks import EvalTask, load_tasks
from .workspace import (
    _init_clean_git_repo,
    _run_git,
    apply_patch,
    apply_post_test_patch,
    patch_touched_paths,
    prepare_task_workspace,
    verify_workspace,
)

MODEL = "deepseek/deepseek-flash"
IMAGE = "stratum-featurebench-py313:latest"
DATASET = Path(__file__).with_name("datasets") / "featurebench_3repo_25.jsonl"
TASK_IDS = (
    "mwaskom__seaborn.7001ebe7.test_regression.ce8c62e2.lv1",
    "mwaskom__seaborn.7001ebe7.test_statistics.0f2ae277.lv1",
    "mwaskom__seaborn.7001ebe7.test_bar.123ed709.lv1",
)
STRATEGIES = ("sync", "async", "session_async")
IGNORE = shutil.ignore_patterns(".git", ".stratum", "__pycache__", ".pytest_cache")


def select_tasks(task_ids: Sequence[str] = TASK_IDS) -> list[EvalTask]:
    by_id = {task.id: task for task in load_tasks(DATASET)}
    tasks = [by_id[task_id] for task_id in task_ids]
    if len(tasks) < 2 or len(set(task_ids)) != len(tasks):
        raise ValueError("Use two or more distinct tasks")
    if len({(task.git_repo, task.base_commit) for task in tasks}) != 1:
        raise ValueError("All tasks must share the same repository and base commit")
    touched: set[str] = set()
    for task in tasks:
        setup = set(patch_touched_paths(task.setup_patch or ""))
        tests = set(patch_touched_paths(task.test_patch or ""))
        if not (setup and tests and task.reverse_test_patch and task.git_repo and task.base_commit):
            raise ValueError(f"Expected a FeatureBench masking task: {task.id}")
        if setup & tests or (setup | tests) & touched:
            raise ValueError(f"Overlapping masks for {task.id}")
        touched.update(setup | tests)
    return tasks


@contextmanager
def masked_baseline(tasks: Sequence[EvalTask]) -> Iterator[Path]:
    clean = replace(tasks[0], docker_image=None, setup_patch=None, test_patch=None)
    with prepare_task_workspace(clean) as source, tempfile.TemporaryDirectory() as temp:
        for task in tasks:
            for patch in (task.setup_patch, task.test_patch):
                ok, error = apply_patch(source, patch or "")
                if not ok:
                    raise RuntimeError(f"Masking {task.id} failed: {error}")
        masked = Path(temp) / "masked"
        shutil.copytree(source, masked, ignore=IGNORE, symlinks=True)
        _init_clean_git_repo(masked)
        yield masked


def verify_task(workspace: Path, task: EvalTask) -> dict[str, Any]:
    passed, output = verify_workspace(
        workspace, "PYTHONPATH=/testbed " + task.verify_command,
        docker_image=IMAGE, docker_workdir="/testbed", overlay_patch=False,
    )
    return {"task_id": task.id, "passed": passed, "output_tail": output}


def grade(snapshot: Path, baseline: Path, task: EvalTask) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "grade"
        shutil.copytree(snapshot, root, ignore=IGNORE, symlinks=True)
        shutil.copytree(baseline / ".git", root / ".git")
        for relative in patch_touched_paths(task.test_patch or ""):
            path = root / relative
            if path.resolve() != path.absolute():
                raise ValueError(f"Unexpected symlink in grading path: {relative}")
        ok, error = apply_post_test_patch(root, task.test_patch or "", reverse=True)
        if not ok:
            raise RuntimeError(f"Restoring {task.id} failed: {error}")
        return verify_task(root, task)


def preflight(tasks: Sequence[EvalTask]) -> dict[str, Any]:
    with prepare_task_workspace(replace(tasks[0], docker_image=None, setup_patch=None, test_patch=None)) as source:
        clean = [verify_task(source, task) for task in tasks]
    with masked_baseline(tasks) as baseline:
        masked = [grade(baseline, baseline, task) for task in tasks]
    return {"base_commit": tasks[0].base_commit, "docker_image": IMAGE, "clean": clean, "masked": masked}


def trace_metrics(spans: Sequence[TraceSpan], window: int) -> dict[str, Any]:
    calls = [span.attributes for span in spans if span.kind == "llm_call"]
    commits = [span.attributes for span in spans if span.kind == "context_compaction"]
    drafts = [span for span in spans if span.kind == "context_prefetch"]
    starts = [span for span in drafts if span.name == "started"]
    wasted = [span.attributes for span in drafts if span.name == "discarded"]
    discarded = Usage.combine([Usage.from_dict(item.get("usage") or {}) for item in wasted])
    prompt = sum(call.get("prompt_tokens", 0) for call in calls)
    cached = sum(call.get("cache_read_tokens", 0) for call in calls)
    return {
        "calls": len(calls), "peak_prompt": max((call.get("prompt_tokens", 0) for call in calls), default=0),
        "cache_hit": cached / prompt if prompt else None,
        "overflows": sum(call.get("prompt_tokens", 0) + call.get("output_tokens", 0) > window for call in calls),
        "guarded_results": sum(span.kind == "tool_output_guard" for span in spans),
        "prefetches": len(starts), "idle_starts": sum(bool(span.attributes.get("idle")) for span in starts),
        "discarded": len(wasted), "discarded_cost_usd": discarded.cost.total,
        "compactions": len(commits), "ready": sum(item.get("ready_at_commit") is True for item in commits),
        "foreground_wait_ms": sum(item.get("foreground_wait_ms") or 0 for item in commits),
        "watermarks": [[item["tokens_before"], item["tokens_after"]] for item in commits],
    }


def build_agent(workspace: Path, cfg: AblationConfig, trace: TraceRecorder) -> AgentSession:
    sandbox = DockerSandbox(workspace, SandboxConfig(
        mode="docker", docker_image=IMAGE, mount_dir="/testbed", allow_network=False,
        memory_limit="4g", cpu_limit="2.0", pids_limit=512, readonly_rootfs=False,
        overlay_patch_mode=False,
    ))
    return build_coding_agent(CodingAgentConfig(
        cwd=workspace, model=resolve_model(MODEL), sandbox=sandbox,
        session=SessionManager.create(str(workspace), trace.path.with_name(f"{cfg.name}.session.jsonl")) if trace.path else None,
        system_prompt=_system_prompt_for_eval(sandbox, "/testbed"),
        policy_guard=WorkspacePolicyGuard(workspace),
        include_semantic_tools=cfg.include_semantic_tools, enable_diagnostics=cfg.enable_diagnostics,
        enable_session_recall=False, enable_multi_agent=False, max_turns=None,
        context_policy=cfg.context_policy, compaction_settings=cfg.compaction_settings,
        cache_retention=cfg.prefix_config.cache_retention, prefix_config=cfg.prefix_config,
        inject_repo_map=cfg.inject_repo_map, trace=trace,
    )).session


async def run_prompt(agent: AgentSession, task: EvalTask, timeout: float, budget: float) -> dict[str, Any]:
    cancel = asyncio.Event()
    start = time.perf_counter()
    state = agent.background_compaction.state
    stream = agent.prompt(task.prompt, cancel_event=cancel)
    first_ms = None
    error = None
    timer = asyncio.get_running_loop().call_later(timeout, cancel.set)
    try:
        async for event in stream:
            if isinstance(event, AssistantStreamForwardEvent) and first_ms is None and event.event.type in (
                "text_delta", "thinking_delta", "tool_call_start", "tool_call_delta",
            ):
                first_ms = (time.perf_counter() - start) * 1000
            if isinstance(event, BudgetExceededEvent):
                error = event.reason
            if event.type == "message_end" and agent.cumulative_usage().cost.total >= budget:
                error = "cost_limit"
                cancel.set()
        messages = await stream.result()
        last = next((msg for msg in reversed(messages) if isinstance(msg, AssistantMessage)), None)
        if cancel.is_set():
            error = error or "timeout"
        elif last is None or last.stop_reason != "stop":
            error = error or (last.stop_reason if last else "missing_response")
    finally:
        timer.cancel()
    return {
        "task_id": task.id, "error": error, "first_response_ms": first_ms,
        "elapsed_s": time.perf_counter() - start, "state_at_input": state,
        "state_at_end": agent.background_compaction.state,
    }


def save(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_snapshot_patch(snapshot: Path, baseline: Path, output: Path, config: str) -> None:
    if not (baseline / ".git").is_dir():
        raise ValueError("A masked Git baseline is required")
    destination = output / "patches" / f"{config}__{snapshot.name}.patch"
    destination.parent.mkdir(exist_ok=True)
    shutil.copytree(baseline / ".git", snapshot / ".git")
    _run_git(["add", "--intent-to-add", "--all"], cwd=snapshot)
    diff = _run_git(["diff", "--binary", "--no-ext-diff", "HEAD"], cwd=snapshot).stdout
    if diff:
        _run_git(["apply", "--check", "-"], cwd=baseline, input_bytes=diff)
    destination.write_bytes(diff)


def audit_sequence(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] not in ("complete", "interrupted") or not all(
        "final_grade" in item for item in report["tasks"]
    ):
        raise ValueError(f"Session has not finished grading yet at {path}")
    spans = TraceRecorder.load_jsonl(path.with_suffix(".trace.jsonl"))
    metrics = trace_metrics(spans, report["window"])
    for key, value in metrics.items():
        if report[key] != value:
            raise ValueError(f"Report disagrees with trace on {key}")
    model_spans = [span for span in spans if span.kind == "llm_call"]
    tools = [span for span in spans if span.kind == "tool_exec"]
    calls = [span.attributes for span in model_spans]
    main_cost = sum(item["cost_usd"] for item in calls)
    main_tokens = sum(item["prompt_tokens"] + item["output_tokens"] for item in calls)
    summaries = [
        span.attributes for span in spans if span.kind == "context_compaction"
        or (span.kind == "context_prefetch" and span.name == "discarded")
    ]
    summary_usage = Usage.combine([Usage.from_dict(item.get("usage") or {}) for item in summaries])
    summary_requests = [
        prompt + output for item in summaries
        for prompt, output in zip(item["summary_prompt_tokens"], item["summary_output_tokens"], strict=True)
    ]
    usage = Usage.from_dict(report["usage"])
    if sum(summary_requests) != summary_usage.total_tokens or main_tokens + summary_usage.total_tokens != usage.total_tokens:
        raise ValueError("Recorded token counts do not reconcile")
    if not math.isclose(main_cost + summary_usage.cost.total, usage.cost.total, abs_tol=len(calls) * 0.0000005):
        raise ValueError("Recorded cost does not reconcile")
    if any(span.attributes.get("sandbox") != "docker" for span in spans
           if span.kind == "tool_exec" and span.name == "bash" and span.status != "blocked"):
        raise ValueError("Unexpected shell execution outside Docker")
    tasks = report["tasks"]
    elapsed = sum(task["elapsed_s"] for task in tasks)
    model_seconds = sum(span.duration_ms for span in model_spans) / 1000
    ttft = [call["ttft_ms"] / 1000 for call in calls if call.get("ttft_ms") is not None]
    return {
        "config": report["config"], "status": report["status"], "attempted": len(tasks),
        "passed": sum(task["grade"]["passed"] for task in tasks),
        "final_passed": sum(task["final_grade"]["passed"] for task in tasks),
        "agent_seconds": elapsed,
        "model_seconds": model_seconds, "model_share_pct": 100 * model_seconds / elapsed if elapsed else None,
        "tool_seconds": sum(span.duration_ms for span in tools) / 1000,
        "ttft_count": len(ttft), "ttft_total_seconds": sum(ttft), "ttft_p50_seconds": median(ttft) if ttft else None,
        "max_model_seconds": max((span.duration_ms for span in model_spans), default=0) / 1000,
        "max_tool_seconds": max((span.duration_ms for span in tools), default=0) / 1000,
        "executed_shell_calls": sum(span.name == "bash" and span.attributes.get("sandbox") == "docker" for span in tools),
        "followup_first_response_ms": [task["first_response_ms"] for task in tasks[1:]],
        "summary_calls": len(summary_requests), "summary_cost_usd": summary_usage.cost.total,
        "summary_overflows": sum(total > report["window"] for total in summary_requests),
        "unknown_usage": sum(not item["prompt_tokens"] for item in calls),
        "total_cost_usd": usage.cost.total, **metrics,
    }


async def run_sequence(
    tasks: Sequence[EvalTask], cfg: AblationConfig, baseline: Path, output: Path,
    gap: float, timeout: float, budget: float,
) -> dict[str, Any]:
    trace = TraceRecorder(path=output / f"{cfg.name}.trace.jsonl")
    path = output / f"{cfg.name}.json"
    with tempfile.TemporaryDirectory() as temp:
        workspace = Path(temp) / "repo"
        await asyncio.to_thread(shutil.copytree, baseline, workspace, symlinks=True)
        agent = build_agent(workspace, cfg, trace)
        settings = cfg.compaction_settings
        window = resolve_effective_context_window(agent.model.context_window, settings)
        rows: list[dict[str, Any]] = []
        report = {
            "config": cfg.name, "model": MODEL, "image": IMAGE, "base_commit": tasks[0].base_commit,
            "window": window, "gap_s": gap, "timeout_s": timeout, "budget_usd": budget,
            "prefetch_threshold": prefetch_threshold(window, settings) if not cfg.name.startswith("sync_") else None,
            "hard_threshold": compute_compaction_threshold(window, settings),
            "input_safety_limit": input_safety_limit(window, settings), "tasks": rows, "status": "running",
        }
        save(path, report)
        previous = None
        snapshots: list[Path] = []
        try:
            for index, task in enumerate(tasks):
                if previous is not None:
                    await asyncio.sleep(max(0, gap - (time.perf_counter() - previous)))
                offset = len(trace.spans)
                pause = time.perf_counter() - previous if previous is not None else None
                print(f"{cfg.name} {index + 1}/{len(tasks)} {task.id}", flush=True)
                row = await run_prompt(agent, task, timeout, budget)
                previous = time.perf_counter()
                row["gap_s"] = pause
                row.update(trace_metrics(trace.spans[offset:], window))
                row["cumulative_usd"] = agent.cumulative_usage().cost.total
                rows.append(row)
                save(path, report)
                snapshot = Path(temp) / f"snapshot_{index}"
                await asyncio.to_thread(shutil.copytree, workspace, snapshot, ignore=IGNORE, symlinks=True)
                snapshots.append(snapshot)
                if row["error"] or row["cumulative_usd"] >= budget:
                    break
        finally:
            await agent.aclose()
            report.update(trace_metrics(trace.spans, window))
            report["usage"] = agent.cumulative_usage().to_dict()
            report["status"] = "grading" if len(rows) == len(tasks) and not rows[-1]["error"] else "interrupted"
            save(path, report)
        for snapshot in snapshots:
            await asyncio.to_thread(save_snapshot_patch, snapshot, baseline, output, cfg.name)
        for row, snapshot, task in zip(rows, snapshots, tasks[:len(rows)], strict=True):
            row["grade"] = await asyncio.to_thread(grade, snapshot, baseline, task)
            row["final_grade"] = row["grade"] if snapshot == snapshots[-1] else await asyncio.to_thread(
                grade, snapshots[-1], baseline, task,
            )
            save(path, report)
        if report["status"] == "grading":
            report["status"] = "complete"
        save(path, report)
        return report


async def run(args: argparse.Namespace) -> None:
    configs = [ABLATION_CONFIGS[f"{strategy}_{args.window}k"] for strategy in STRATEGIES]
    output = args.output / f"{args.window}k"
    if args.audit:
        runs = [audit_sequence(output / f"{cfg.name}.json") for cfg in configs]
        print(json.dumps({"runs": runs, "reported_total_usd": sum(item["total_cost_usd"] for item in runs)}, indent=2))
        return
    tasks = select_tasks(args.task_ids)
    if args.preflight:
        result = preflight(tasks)
        print(json.dumps(result, indent=2))
        if any(not row["passed"] for row in result["clean"]) or any(row["passed"] for row in result["masked"]):
            raise RuntimeError("Expected clean tests to pass and masked tests to fail")
        return
    if not args.live:
        print(json.dumps({"configs": [cfg.name for cfg in configs], "tasks": [task.id for task in tasks]}, indent=2))
        return
    subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    output.mkdir(parents=True, exist_ok=False)
    with masked_baseline(tasks) as baseline:
        reports = await asyncio.gather(*(
            run_sequence(tasks, cfg, baseline, output, args.gap, args.timeout, args.budget / len(configs))
            for cfg in configs
        ), return_exceptions=True)
        for report in reports:
            if isinstance(report, BaseException):
                raise report
        if any(isinstance(report, dict) and report["status"] != "complete" for report in reports):
            raise RuntimeError("A sequence was interrupted. See per-strategy reports.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Run clean and masked tests in Docker without API calls")
    mode.add_argument("--live", action="store_true", help="Run three parallel, paid API sessions")
    mode.add_argument("--audit", action="store_true", help="Check existing reports against trace usage offline")
    parser.add_argument("--window", type=int, choices=RESIDENT_WINDOWS_K, default=128)
    parser.add_argument("--gap", type=float, default=5)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--budget", type=float, default=0.90, help="Combined soft USD cap, checked after messages")
    parser.add_argument("--task-ids", nargs="+", default=TASK_IDS)
    parser.add_argument("--output", type=Path, default=Path("evals/results/resident_session"))
    args = parser.parse_args()
    if not all(map(math.isfinite, (args.gap, args.timeout, args.budget))) or args.gap < 0 or args.timeout <= 0 or args.budget <= 0:
        parser.error("Use a nonnegative gap and positive timeout and budget")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
