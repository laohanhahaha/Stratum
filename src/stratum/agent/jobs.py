"""Session-scoped asyncio jobs with durable outcomes and branch-aware completion delivery."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .trace import TraceRecorder

JobStatus = Literal["pending", "running", "succeeded", "failed", "cancelled", "timed_out", "unknown"]


@dataclass(frozen=True, slots=True)
class Job:
    id: str
    kind: str
    anchor: str | None
    status: JobStatus = "pending"
    result: Any = None
    error: str | None = None
    notify_agent: bool = False
    delivered: bool = False
    child: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class JobContext:
    id: str
    cancel_event: asyncio.Event


JobExecutor = Callable[[dict[str, Any], JobContext], Awaitable[Any]]


class JobManager:
    """One supervisor per session. Executors cooperate with asyncio cancellation."""

    def __init__(
        self, *, path: Path | None = None, session_id: str = "", max_concurrency: int = 3,
        anchor: Callable[[], str | None] = lambda: None,
        on_branch: Callable[[str], bool] = lambda _: True, trace: TraceRecorder | None = None,
        notify: Callable[[Job], None] | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("Job concurrency must be positive")
        self._path = path
        self._session_id = session_id
        self._revision = 0
        self._anchor = anchor
        self._on_branch = on_branch
        self._trace = trace
        self._notify = notify
        self._limit = asyncio.Semaphore(max_concurrency)
        self._executors: dict[str, JobExecutor] = {}
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._signals: dict[str, asyncio.Event] = {}
        self._closed = False
        self.events: asyncio.Queue[Job] = asyncio.Queue()
        if path and path.exists():
            if path.is_symlink():
                raise ValueError("Invalid job store path")
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["session_id"] != session_id:
                raise ValueError("Job store belongs to another session")
            self._revision = saved.get("revision", 0)
            for data in saved["jobs"]:
                job = Job(**data)
                if job.status in ("pending", "running"):
                    job = replace(job, status="unknown", error="Interrupted before the outcome was recorded")
                self._jobs[job.id] = job

    def _save(self, job: Job) -> None:
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.is_symlink():
                raise ValueError("Invalid job store path")
            if self._path.exists():
                current = json.loads(self._path.read_text(encoding="utf-8"))
                if current["session_id"] != self._session_id or current.get("revision", 0) != self._revision:
                    raise ValueError("Job store changed on disk. Reopen the session.")
            elif self._revision:
                raise ValueError("Job store was removed. Reopen the session.")
            records = {**self._jobs, job.id: job}
            snapshot = {"session_id": self._session_id, "revision": self._revision + 1,
                        "jobs": [asdict(record) for record in records.values()]}
            temporary = self._path.with_name(f"{self._path.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("x", encoding="utf-8") as stream:
                    json.dump(snapshot, stream, ensure_ascii=False, allow_nan=False)
                temporary.replace(self._path)
                self._revision += 1
            finally:
                temporary.unlink(missing_ok=True)
        self._jobs[job.id] = job

    def register(self, kind: str, executor: JobExecutor) -> None:
        if not kind.strip() or kind in self._executors or kind == "subagent":
            raise ValueError("Empty, duplicate or reserved job kind")
        self._executors[kind] = executor

    async def submit(
        self, kind: str, payload: dict[str, Any], *, timeout: float | None = None, notify_agent: bool = False,
    ) -> Job:
        if kind not in self._executors:
            raise ValueError(f"Unregistered job kind: {kind}")
        return self._start(kind, self._executors[kind], deepcopy(payload), timeout, notify_agent=notify_agent)

    def start_child(self, executor: JobExecutor, child: dict[str, Any], timeout: float) -> Job:
        return self._start("subagent", executor, {}, timeout, notify_agent=True, child=child)

    def save_child(self, job_id: str, child: dict[str, Any]) -> None:
        self._save(replace(self._jobs[job_id], child=child))

    def child_records(self) -> dict[str, dict[str, Any]]:
        return {job.child["run_id"]: deepcopy(job.child) for job in self._jobs.values() if job.child}

    def _start(
        self, kind: str, executor: JobExecutor, payload: dict[str, Any], timeout: float | None,
        *, notify_agent: bool, child: dict[str, Any] | None = None,
    ) -> Job:
        if self._closed:
            raise RuntimeError("Job manager closed")
        if timeout is not None and (timeout <= 0 or not math.isfinite(timeout)):
            raise ValueError("Expected a finite positive timeout")
        job = Job(uuid.uuid4().hex, kind, self._anchor(), child=child, notify_agent=notify_agent)
        self._save(job)
        context = JobContext(job.id, asyncio.Event())
        self._signals[job.id] = context.cancel_event
        task = asyncio.create_task(self._run(job, executor, payload, context, timeout), name=f"stratum-job-{job.id}")
        self._tasks[job.id] = task
        task.add_done_callback(lambda finished: self._cleanup(job.id, finished))
        return deepcopy(job)

    def _cleanup(self, job_id: str, task: asyncio.Task[None]) -> None:
        self._tasks.pop(job_id, None)
        self._signals.pop(job_id, None)
        if task.cancelled() and self._jobs[job_id].status == "pending":
            self._finish(job_id, "cancelled")
        elif not task.cancelled() and task.exception() is not None and self._jobs[job_id].status in ("pending", "running"):
            self._jobs[job_id] = replace(self._jobs[job_id], status="unknown", error="Unable to persist job state")

    async def _run(
        self, job: Job, executor: JobExecutor, payload: dict[str, Any], context: JobContext, timeout: float | None,
    ) -> None:
        started = time.monotonic()
        status: JobStatus = "succeeded"
        error = None
        result = None
        try:
            async with self._limit:
                self._save(replace(job, status="running"))
                async with asyncio.timeout(timeout) as deadline:
                    value = await executor(payload, context)
                if deadline.expired():
                    status = "timed_out"
                elif context.cancel_event.is_set():
                    status = "cancelled"
                else:
                    result = json.loads(json.dumps(value, allow_nan=False))
                    if job.kind == "subagent" and result["status"] != "completed":
                        sub_status = result["status"]
                        if sub_status == "cancelled":
                            status = "cancelled"
                        elif sub_status in ("timed_out", "stalled"):
                            status = "timed_out"
                        elif sub_status == "unknown":
                            status = "unknown"
                        else:
                            status = "failed"
                        error = result.get("error") or sub_status
        except asyncio.CancelledError:
            status = "cancelled"
        except TimeoutError:
            context.cancel_event.set()
            status = "timed_out"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:512]
            status = "failed"
        self._finish(job.id, status, result, error, (time.monotonic() - started) * 1000)

    def _finish(
        self, job_id: str, status: JobStatus, result: Any = None, error: str | None = None, duration: float = 0,
    ) -> None:
        job = replace(self._jobs[job_id], status=status, result=result, error=error, delivered=False)
        self._save(job)
        self.events.put_nowait(deepcopy(job))
        if job.notify_agent and self._notify and self._visible(job):
            self._notify(deepcopy(job))
        if self._trace:
            self._trace.record_event(
                "extension", "harness", "background_job", duration_ms=duration,
                status="ok" if status == "succeeded" else "cancelled" if status == "cancelled" else "error",
                attributes={"job_id": job.id, "kind": job.kind, "status": status, "anchor": job.anchor},
            )

    def _visible(self, job: Job) -> bool:
        return job.anchor is None or self._on_branch(job.anchor)

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if not job or not self._visible(job):
            raise KeyError("Unknown job on this branch")
        return deepcopy(job)

    def records(self) -> tuple[Job, ...]:
        return tuple(deepcopy(job) for job in self._jobs.values() if self._visible(job))

    def pending_notifications(self) -> list[Job]:
        return [deepcopy(job) for job in self._jobs.values()
                if job.notify_agent and not job.delivered and job.status not in ("running", "pending") and self._visible(job)]

    def acknowledge(self, delivered: list[Job]) -> None:
        for job in delivered:
            if job == self._jobs[job.id]:
                self._save(replace(job, delivered=True))

    async def status(self, job_id: str) -> JobStatus:
        return self.get(job_id).status

    async def wait(self, job_id: str) -> Job:
        self.get(job_id)
        task = self._tasks.get(job_id)
        if task is asyncio.current_task():
            raise RuntimeError("A job cannot wait on itself")
        if task:
            await asyncio.wait([task])
        return self.get(job_id)

    async def result(self, job_id: str) -> Any:
        job = await self.wait(job_id)
        if job.status != "succeeded":
            raise RuntimeError(job.error or job.status)
        return job.result

    async def cancel(self, job_id: str) -> Job:
        self.get(job_id)
        self._cancel(job_id)
        return await self.wait(job_id)

    def _cancel(self, job_id: str) -> None:
        task = self._tasks.get(job_id)
        if task and not task.done() and not task.cancelling():
            if task is asyncio.current_task():
                raise RuntimeError("A job cannot cancel itself")
            self._signals[job_id].set()
            task.cancel()

    def reconcile(self, job_id: str, *, succeeded: bool, result: Any = None) -> Job:
        if self.get(job_id).status != "unknown":
            raise ValueError("Only unknown jobs require reconciliation")
        self._finish(job_id, "succeeded" if succeeded else "failed", json.loads(json.dumps(result, allow_nan=False)))
        return self.get(job_id)

    async def aclose(self) -> None:
        self._closed = True
        for job_id in list(self._tasks):
            self._cancel(job_id)
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
