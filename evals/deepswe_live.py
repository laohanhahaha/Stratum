"""Run fresh, isolated DeepSWE 1.1 tasks with Stratum and the upstream verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import tomllib
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from stratum.agent import AgentSession, TraceRecorder, TraceSpan
from stratum.ai import AssistantEventStream, LLMRequest, ProviderRegistry, resolve_model
from stratum.ai.retry import RetryConfig
from stratum.policy.sandbox import SandboxExecResult
from stratum.session import SessionManager
from stratum.tools.bash import BashTool

from .configs import ABLATION_CONFIGS, RESIDENT_WINDOWS_K
from .resident_session import MODEL, STRATEGIES, run_prompt, save, trace_metrics
from .tasks import EvalTask

REVISION = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
CHECKOUT = Path(".stratum/deep-swe")
OUTPUT = Path(".stratum/deepswe-live")
DEFAULT_LIMIT = 25
REGISTRY = "public.ecr.aws/d3j8x8q7/swe-bench-202605"
RETRY = RetryConfig(retryable_status_codes=(*RetryConfig().retryable_status_codes, 522, 524))
EXCLUDED = {
    "bandit-interprocedural-taint-checks": "vulnerability discovery",
    "pwntools-tube-multiplexing": "offensive tooling",
}
SYSTEM = (
    "You are Stratum, a software engineer solving one task in an offline disposable Linux "
    "container. The only tool is bash. Every command starts in /app, the repository at the "
    "correct base commit. The current branch may have a different name from main. Work from "
    "the current HEAD. Use shell commands and Python heredocs to read and edit files. "
    "Implement the entire request and run focused local tests. Do not fetch outside material, "
    "change the test harness or attempt to access hidden tests. Only committed changes in this "
    "disposable repository are evaluated. Check your diff and commit the intended files before "
    "finishing. Do not push. Report what you verified and any limitations."
)


@dataclass(frozen=True)
class Task:
    directory: Path
    image: str
    base: str
    timeout: float
    verifier_timeout: float

    @property
    def slug(self) -> str:
        return self.directory.name

    def question(self) -> EvalTask:
        if self.slug in EXCLUDED:
            raise ValueError("Excluded task")
        prompt = (self.directory / "instruction.md").read_text(encoding="utf-8")
        return EvalTask(self.slug, self.slug, prompt)


def tasks(checkout: Path) -> list[Task]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--", "tasks"):
        raise ValueError(f"Expected unmodified DeepSWE tasks at {REVISION}")
    result = []
    for path in sorted((checkout / "tasks").glob("*/task.toml")):
        spec = tomllib.loads(path.read_text(encoding="utf-8"))
        image = spec["environment"]["docker_image"]
        base = spec["metadata"]["base_commit_hash"]
        verifier = json.loads((path.parent / "tests/config.json").read_text(encoding="utf-8"))
        if (
            image != f"{REGISTRY}:{spec['metadata']['ext_id']}-v1.1"
            or not re.fullmatch("[0-9a-f]{7,40}", base)
            or verifier["base_commit"] != base
            or spec["metadata"]["task_id"] != path.parent.name
            or spec["verifier"]["environment_mode"] != "separate"
        ):
            raise ValueError(f"Unexpected task metadata in {path}")
        result.append(Task(path.parent, image, base, spec["agent"]["timeout_sec"], spec["verifier"]["timeout_sec"]))
    if len(result) != 113 or not EXCLUDED.keys() <= {task.slug for task in result}:
        raise ValueError("Unexpected task set")
    return result


async def check_balance(client: httpx.AsyncClient) -> None:
    response = await client.get(
        "https://api.deepseek.com/user/balance",
        headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
    )
    response.raise_for_status()
    if response.json().get("is_available") is not True:
        raise RuntimeError("DeepSeek balance unavailable. No new tasks started.")


class LiveRegistry(ProviderRegistry):
    def __init__(self, client: httpx.AsyncClient) -> None:
        super().__init__()
        self.client = client

    def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
        kwargs["client"] = self.client
        return super().stream(request, **kwargs)


async def docker(
    *args: str, timeout: float = 90, stdin: bytes = b"", check: bool = True,
    output: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    def run() -> subprocess.CompletedProcess[bytes]:
        with output.open("wb") if output else nullcontext() as log:
            proc = subprocess.run(
                ["docker", *args], input=stdin, timeout=timeout,
                stdout=log or subprocess.PIPE,
                stderr=subprocess.STDOUT if output else subprocess.PIPE,
            )
        if check and proc.returncode:
            detail = (proc.stderr or b"").decode(errors="replace")[-500:]
            raise RuntimeError(f"docker {args[0]} exit {proc.returncode} {detail}")
        return proc

    return await asyncio.to_thread(run)


async def prepare_image(image: str) -> bool:
    if not (await docker("image", "inspect", image, check=False)).returncode:
        return False
    for attempt in range(4):
        try:
            await docker("pull", "-q", image, timeout=1800)
            return True
        except (RuntimeError, subprocess.TimeoutExpired):
            if attempt == 3:
                raise
            await asyncio.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


@asynccontextmanager
async def container(task: Task, role: str) -> AsyncIterator[str]:
    name = f"stratum-deepswe-{role}-{uuid.uuid4().hex[:12]}"
    await docker(
        "run", "--detach", "--rm", "--name", name, "--pull=never", "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=512",
        "--cpus=2", "--memory=6g", "--workdir=/app", "--entrypoint=/bin/bash",
        task.image, "-c", "exec sleep 14400",
    )
    try:
        head = await docker("exec", name, "git", "rev-parse", "HEAD")
        if not head.stdout.decode().strip().startswith(task.base):
            raise ValueError("Image HEAD does not match the benchmark base commit")
        yield name
    finally:
        await docker("rm", "-f", name, check=False)


class TaskSandbox:
    name = "docker"
    isolated = True

    def __init__(self, container_id: str):
        self.container_id = container_id

    async def execute(
        self, command: str, *, timeout: float = 30, cancel_event: asyncio.Event | None = None,
    ) -> SandboxExecResult:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxExecResult(1, "", "", cancelled=True, backend=self.name, isolated=True)
        seconds = min(300, max(1, int(timeout)))
        try:
            proc = await docker(
                "exec", "-i", self.container_id, "timeout", "-k", "5", str(seconds),
                "bash", "-c", 'exec bash -c "$(cat)"',
                stdin=command.encode(), timeout=seconds + 15, check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxExecResult(124, "", "", timed_out=True, backend=self.name, isolated=True)
        return SandboxExecResult(
            proc.returncode, proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace"),
            timed_out=proc.returncode == 124, backend=self.name, isolated=True,
        )


async def solve(
    task: Task, output: Path, config: str, row: dict[str, Any], registry: ProviderRegistry,
) -> None:
    cfg = ABLATION_CONFIGS[config]
    window = cfg.compaction_settings.max_context_tokens
    assert window is not None
    async with container(task, "agent") as name:
        await docker("exec", name, "git", "config", "user.name", "Stratum benchmark")
        await docker("exec", name, "git", "config", "user.email", "benchmark@example.invalid")
        attempt = output / f"attempt-{uuid.uuid4().hex[:12]}"
        trace = TraceRecorder(path=attempt / "trace.jsonl")
        session = SessionManager.create(str(attempt / "offline"), attempt / "session.jsonl")
        agent = AgentSession(
            model=resolve_model(MODEL), session=session, system_prompt=SYSTEM, registry=registry,
            tools=[BashTool(output, sandbox=TaskSandbox(name))], trace=trace, max_turns=None,
            context_policy=cfg.context_policy, compaction_settings=cfg.compaction_settings,
            prefix_config=cfg.prefix_config, cache_retention=cfg.prefix_config.cache_retention,
            retry_config=RETRY,
        )
        row.update(status="solving", window=window, started=time.time(), attempt=attempt.name,
                   pooled_http=isinstance(registry, LiveRegistry))
        save(output / "result.json", row)
        try:
            row.update(await run_prompt(agent, task.question(), task.timeout, float("inf")))
        finally:
            await agent.aclose()
            row.update(trace_metrics(trace.spans, window))
            usage = agent.cumulative_usage()
            row.update(usage=usage.to_dict(), cost_usd=usage.cost.total)
        if payment_required(trace.spans):
            row["status"] = "balance_blocked"
            raise RuntimeError("DeepSeek HTTP 402")
        if not row["calls"] or not row["peak_prompt"]:
            raise RuntimeError("No usable model response, inspect trace.jsonl")
        if row["error"] in ("error", "aborted", "missing_response"):
            raise RuntimeError("Model interrupted before submission, inspect trace.jsonl")
        patch = await docker("exec", name, "git", "diff", "--binary", task.base, "HEAD", timeout=300)
        (output / "model.patch").write_bytes(patch.stdout)
        row.update(patch_bytes=len(patch.stdout), status="submitted")
        save(output / "result.json", row)


async def grade(task: Task, output: Path) -> dict[str, Any]:
    async with container(task, "verifier") as name:
        await docker("exec", name, "mkdir", "-p", "/tests", "/logs/verifier", "/logs/artifacts")
        for filename in ("test.sh", "test.patch", "config.json", "grader.py"):
            await docker("cp", str(task.directory / "tests" / filename), f"{name}:/tests/{filename}")
        await docker("cp", str(output / "model.patch"), f"{name}:/logs/artifacts/model.patch")
        proc = await docker(
            "exec", name, "bash", "/tests/test.sh", timeout=task.verifier_timeout,
            output=output / "verifier.log", check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"Verifier exit {proc.returncode}, see verifier.log")
        result = await docker("exec", name, "cat", "/logs/verifier/reward.json")
        reward = json.loads(result.stdout)
        if reward.get("reward") not in (0, 1):
            raise ValueError("No binary verifier reward")
        save(output / "reward.json", reward)
        return reward


def read_result(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def payment_required(spans: Sequence[TraceSpan]) -> bool:
    return any(span.layer == "model" and "HTTP 402" in (span.error or "") for span in spans)


def task_result(output: Path) -> dict[str, Any]:
    row = read_result(output / "result.json")
    if row.get("status") == "run_error":
        trace = output / row.get("attempt", "") / "trace.jsonl"
        if trace.is_file():
            spans = TraceRecorder.load_jsonl(trace)
            last = next((span for span in reversed(spans) if span.kind == "llm_call"), None)
            if payment_required(spans):
                row.update(status="balance_blocked", failure="DeepSeek HTTP 402")
            elif last and last.status == "error" and re.match(r"HTTP (522|524)\b", last.error or ""):
                row.update(status="network_interrupted", failure=(last.error or "")[:8])
    return row


async def run_task(
    task: Task, root: Path, config: str, verifier: asyncio.Lock, registry: ProviderRegistry,
) -> None:
    if task.slug in EXCLUDED:
        return
    output = root / task.slug
    output.mkdir(parents=True, exist_ok=True)
    path = output / "result.json"
    row = task_result(output)
    if row.get("status") == "graded":
        return
    pending = row.get("status") in ("submitted", "grading", "verifier_error")
    session_path = output / row.get("attempt", "") / "session.jsonl"
    if not pending and row.get("status") not in ("balance_blocked", "network_interrupted", "paused") and session_path.exists():
        print(f"{task.slug} interrupted attempt preserved", flush=True)
        return
    if not pending:
        if row.get("attempt"):
            save(output / row["attempt"] / "interrupted.json", row)
        row = {
            "task_id": task.slug, "model": MODEL, "revision": REVISION, "config": config,
            "base": task.base, "image": task.image, "status": "preparing",
            "previous_cost_usd": row.get("previous_cost_usd", 0) + row.get("cost_usd", 0),
            "previous_calls": row.get("previous_calls", 0) + row.get("calls", 0),
            "pulled": row.get("pulled", False),
        }
    print(f"{task.slug} {row['status']}", flush=True)
    save(path, row)
    try:
        if min(shutil.disk_usage(root.resolve().anchor).free, shutil.disk_usage(Path.home()).free) < 20 * 1024**3:
            raise RuntimeError("Low disk space")
        if await prepare_image(task.image):
            row["pulled"] = True
        if not pending:
            await solve(task, output, config, row, registry)
            pending = True
        async with verifier:
            row.update(status="grading")
            save(path, row)
            reward = await grade(task, output)
            row.update(status="graded", reward=reward, finished=time.time())
            row.pop("failure", None)
            save(path, row)
    except Exception as exc:
        if row["status"] != "balance_blocked":
            row["status"] = "verifier_error" if pending else "run_error"
        row["failure"] = f"{type(exc).__name__} {exc}"[:600]
        save(path, row)
    print(task.slug, row["status"], row.get("reward", {}).get("reward"), row.get("failure", ""), flush=True)
    if row.get("pulled") and row["status"] == "graded":
        await docker("image", "rm", task.image, check=False)


def observed_switches(spans: Sequence[TraceSpan]) -> list[dict[str, Any]]:
    switches: list[dict[str, Any]] = []
    last_prompt = None
    for span in spans:
        if span.kind == "llm_call" and span.status == "ok" and span.attributes.get("prompt_tokens"):
            last_prompt = span.attributes["prompt_tokens"]
            if switches and switches[-1]["next_prompt"] is None:
                switches[-1]["next_prompt"] = last_prompt
        elif span.kind == "context_compaction":
            attrs = span.attributes
            switches.append({
                "previous_prompt": last_prompt, "next_prompt": None, "following_tools": 0,
                "estimated_after": attrs.get("tokens_after"), "ready": attrs.get("ready_at_commit"),
                "wait_ms": attrs.get("foreground_wait_ms"), "background_ms": attrs.get("background_ms"),
                "truncated": attrs.get("summary_truncated"),
                "summary_input": sum(attrs.get("summary_prompt_tokens", [])),
                "summary_output": sum(attrs.get("summary_output_tokens", [])),
                "summary_cost_usd": (attrs.get("usage") or {}).get("cost", {}).get("total", 0),
            })
            last_prompt = None
        elif span.kind == "tool_exec" and switches:
            switches[-1]["following_tools"] += 1
    return switches


def grade_detail(output: Path, row: dict[str, Any]) -> str:
    if row["reward"]["reward"] == 1:
        return "passed"
    if not row.get("patch_bytes"):
        return "empty_patch"
    if row["reward"].get("apply_failed"):
        return "apply_failed"
    log = output / "verifier.log"
    if log.exists():
        with log.open(encoding="utf-8", errors="replace") as stream:
            if any("[build failed]" in line or "could not compile" in line for line in stream):
                return "build_failure_in_log"
    return "tests_incomplete_or_failed"


def report(suite: list[Task], root: Path) -> dict[str, Any]:
    rows = []
    for task in suite:
        row = task_result(root / task.slug)
        if not row:
            row.update(task_id=task.slug, status="queued", base=task.base, image=task.image)
        if task.slug in EXCLUDED:
            row.update(status="excluded", reason=EXCLUDED[task.slug])
        if row["status"] == "graded":
            row["grade_detail"] = grade_detail(root / task.slug, row)
        if row.get("attempt"):
            trace = root / task.slug / row["attempt"] / "trace.jsonl"
            if trace.is_file():
                try:
                    spans = TraceRecorder.load_jsonl(trace)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    rows.append(row)
                    continue
                row["switches"] = observed_switches(spans)
                if row["status"] == "solving":
                    row.update(trace_metrics(spans, row["window"]))
                    row["cost_usd"] = sum(span.attributes.get("cost_usd", 0) for span in spans if span.kind == "llm_call")
                    row["cost_usd"] += sum(
                        (span.attributes.get("usage") or {}).get("cost", {}).get("total", 0)
                        for span in spans if span.kind == "context_compaction"
                        or (span.kind == "context_prefetch" and span.name == "discarded")
                    )
                row["tools"] = sum(span.kind == "tool_exec" for span in spans)
        rows.append(row)
    graded = [row for row in rows if row["status"] == "graded"]
    switches = [switch for row in rows for switch in row.get("switches", [])]
    counts = dict(Counter(row["status"] for row in rows))
    return {
        "snapshot_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "revision": REVISION, "model": MODEL, "config": root.name, "counts": counts,
        "passed": sum(row["reward"]["reward"] for row in graded),
        "graded": len(graded),
        "calls": sum(row.get("calls", 0) + row.get("previous_calls", 0) for row in rows),
        "peak_prompt": max((row.get("peak_prompt", 0) for row in rows), default=0),
        "known_cost_usd": sum(row.get("cost_usd", 0) + row.get("previous_cost_usd", 0) for row in rows),
        "compactions": sum(row.get("compactions", 0) for row in rows),
        "multiple_compactions": sum(row.get("compactions", 0) >= 2 for row in rows),
        "ready": sum(item["ready"] is True for item in switches),
        "measured_waits": sum(item["wait_ms"] is not None for item in switches),
        "observed_ready": sum(item["ready"] is not None for item in switches),
        "truncated": sum(item["truncated"] is True for item in switches),
        "wait_ms": round(sum(item["wait_ms"] or 0 for item in switches), 2),
        "observed_after": sum(item["next_prompt"] is not None for item in switches),
        "overflows": sum(row.get("overflows", 0) for row in rows),
        "tasks": rows,
    }


def select_tasks(suite: list[Task], root: Path, limit: int, only: Sequence[str] | None = None) -> list[Task]:
    if limit < 1:
        raise ValueError("Expected a positive total task limit")
    eligible = [task for task in suite if task.slug not in EXCLUDED]
    states = {task.slug: task_result(root / task.slug).get("status") for task in eligible}
    occupied = {"graded", "solving", "preparing", "submitted", "grading", "verifier_error"}
    available = max(0, limit - sum(state in occupied for state in states.values()))
    pending = []
    fresh = []
    for task in eligible:
        if only is not None and task.slug not in only:
            continue
        state = states[task.slug]
        if state in ("submitted", "verifier_error"):
            pending.append(task)
        elif state not in occupied and (state != "paused" or only is not None):
            fresh.append(task)
    return pending + fresh[:available]


async def run_batch(
    selected: list[Task], suite: list[Task], root: Path, jobs: int, client: httpx.AsyncClient,
    *, from_end: bool = False, report_path: Path | None = None,
) -> None:
    queue = iter(reversed(selected)) if from_end else iter(selected)
    verifier = asyncio.Lock()
    registry = LiveRegistry(client)
    stopped = asyncio.Event()

    async def worker() -> None:
        for task in queue:
            if stopped.is_set():
                return
            if from_end:
                if (root / task.slug).exists():
                    continue
                if sum(not (root / item.slug).exists() for item in selected) <= 8:
                    return
            await run_task(task, root, root.name, verifier, registry)
            if task_result(root / task.slug).get("status") == "balance_blocked":
                stopped.set()
            save(report_path or root / ("reverse.json" if from_end else "latest.json"), report(suite, root))

    await asyncio.gather(*(worker() for _ in range(jobs)))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--strategy", choices=STRATEGIES, default="session_async")
    parser.add_argument("--window", choices=RESIDENT_WINDOWS_K, type=int, default=128)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help="Total tasks per output configuration, including graded and active tasks (default: 25).")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--from-end", action="store_true", help="Assist a forward run from the tail, leaving eight untouched jobs.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--report", type=Path, help="Write a separate snapshot without touching worker summaries.")
    parser.add_argument("--markdown", type=Path, help="Render a human-readable report alongside the snapshot.")
    args = parser.parse_args()
    suite = tasks(args.checkout)
    config = f"{args.strategy}_{args.window}k"
    root = args.output / config
    root.mkdir(parents=True, exist_ok=True)
    if args.jobs < 1 or args.limit < 1 or (args.only and set(args.only) - {task.slug for task in suite}):
        parser.error("Check job count, total limit and task names")
    target = args.report or root / ("reverse.json" if args.from_end else "latest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    selected = select_tasks(suite, root, args.limit, args.only) if args.live else []
    if selected:
        finished = {"graded", "submitted", "grading", "verifier_error"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=30)) as client:
            if any(task_result(root / task.slug).get("status") not in finished for task in selected):
                if not os.environ.get("DEEPSEEK_API_KEY"):
                    parser.error("DEEPSEEK_API_KEY is required for live tasks")
                try:
                    await check_balance(client)
                except (RuntimeError, httpx.HTTPError) as exc:
                    parser.error(str(exc))
            await docker("info", "--format", "{{.OSType}}")
            await run_batch(selected, suite, root, args.jobs, client, from_end=args.from_end, report_path=target)
    summary = report(suite, root)
    save(target, summary)
    if args.markdown:
        from .deepswe_report import render

        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render(summary, target.name), encoding="utf-8")
    print({key: value for key, value in summary.items() if key != "tasks"}, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
