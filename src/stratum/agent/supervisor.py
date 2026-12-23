"""Independent task supervision, liveness-vs-progress stall detection, safe retries, and managed process isolation.

Boundary note on in-process monitoring vs OS process isolation:
- Cooperative asyncio coroutines can be interrupted by `asyncio.Task.cancel()` and independent timeouts.
- If a coroutine ignores cancellation beyond `cancel_grace_sec`, `TaskSupervisor` stops waiting and marks
  the outcome `unknown` so the parent never hangs indefinitely; it cannot forcibly kill an uncooperative
  Python thread or C extension blocking the event loop in-process.
- Work that can block the event loop or invoke uncooperative third-party libraries MUST run through
  `ManagedProcessRunner`, which isolates execution in a dedicated child process group and terminates
  the entire process tree cleanly on timeout, stall, cancellation, or shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from .types import ToolSideEffect

SupervisionState = Literal[
    "waiting_slot",
    "waiting_approval",
    "waiting_parent",
    "running",
    "stalled",
    "completed",
    "failed",
    "timed_out",
    "cancelled",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class SupervisionConfig:
    """Independent timeout, stall detection, and safe-retry settings with an injectable clock."""

    llm_timeout_sec: float | None = None
    tool_timeout_sec: float | None = None
    task_timeout_sec: float | None = None
    stall_timeout_sec: float | None = None
    cancel_grace_sec: float = 0.5
    poll_interval_sec: float = 0.02
    max_safe_retries: int = 2
    retry_base_delay_sec: float = 0.02
    retry_max_delay_sec: float = 1.0
    clock: Callable[[], float] = time.monotonic


@dataclass(frozen=True, slots=True)
class SupervisedOutcome:
    """Actionable terminal or unknown outcome preserved with partial work and reconciliation ID."""

    task_id: str
    state: SupervisionState
    value: Any = None
    error: str | None = None
    outcome_unknown: bool = False
    reconciliation_id: str | None = None
    attempts: int = 1
    started_at: float = 0.0
    ended_at: float = 0.0
    last_heartbeat_at: float = 0.0
    last_progress_at: float = 0.0
    partial_output: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    reconciled: bool = False
    reconciliation_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": self.state,
            "value": self.value,
            "error": self.error,
            "outcome_unknown": self.outcome_unknown,
            "reconciliation_id": self.reconciliation_id,
            "attempts": self.attempts,
            "elapsed_sec": max(0.0, self.ended_at - self.started_at),
            "last_heartbeat_at": self.last_heartbeat_at,
            "last_progress_at": self.last_progress_at,
            "partial_output": self.partial_output,
            "usage": dict(self.usage),
            "reconciled": self.reconciled,
            "reconciliation_ids": list(self.reconciliation_ids),
        }


class ProgressTracker:
    """Separates liveness (`heartbeat`) from meaningful task progress (`progress`) with an injectable clock."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        now = clock()
        self.started_at: float = now
        self.last_heartbeat_at: float = now
        self.last_progress_at: float = now
        self.state: SupervisionState = "running"
        self.partial_chunks: list[str] = []
        self.usage: dict[str, Any] = {}
        self.pending_writes: dict[str, str] = {}
        self.uncertain_writes: list[str] = []
        self.parent_reply_timed_out = False

    def set_state(self, state: SupervisionState) -> None:
        if state == "running" and self.state in ("waiting_slot", "waiting_approval", "waiting_parent"):
            self.last_progress_at = self._clock()
        self.state = state
        self.heartbeat()

    def heartbeat(self) -> None:
        """Record liveness ONLY; does NOT reset stall / progress timer."""
        self.last_heartbeat_at = self._clock()

    def progress(self, note: str | None = None) -> None:
        """Record meaningful forward progress (resets both heartbeat and stall timers)."""
        now = self._clock()
        self.last_heartbeat_at = now
        self.last_progress_at = now
        if note:
            self.partial_chunks.append(note)

    def record_usage(self, usage: dict[str, Any]) -> None:
        self.usage = dict(usage)

    @property
    def partial_output(self) -> str:
        return "\n".join(self.partial_chunks)


class UncertainSideEffectError(RuntimeError):
    """Raised when an operation with side effects failed or crashed with an uncertain external outcome."""

    def __init__(self, message: str, *, partial_output: str = "", reconciliation_id: str | None = None) -> None:
        super().__init__(message)
        self.partial_output = partial_output
        self.reconciliation_id = reconciliation_id or f"rec_{uuid.uuid4().hex[:10]}"


class TaskSupervisor:
    """
    Supervises async operations independently of model reasoning turns:
    - Enforces overall task timeout and progress-based stall timeout using an injectable clock.
    - Respects `waiting_slot`, `waiting_approval`, and `waiting_parent` states distinctly from `running`.
    - Handles cancellation-unresponsive coroutines by bounding shutdown wait to `cancel_grace_sec`
      and reporting `state='unknown'` with a reconciliation handle rather than hanging the parent.
    - Retries ONLY explicitly safe (`retryable=True` and `side_effect='read_only'` or `idempotent=True`)
      operations with bounded backoff; never blindly replays uncertain or mutating failures.
    """

    def __init__(
        self,
        config: SupervisionConfig | None = None,
        *,
        on_reconcile: Callable[[SupervisedOutcome], None] | None = None,
    ) -> None:
        self._on_reconcile = on_reconcile
        self.config = config or SupervisionConfig()
        self._outcomes: dict[str, SupervisedOutcome] = {}
        self._draining: dict[asyncio.Task[Any], str] = {}

    def is_draining(self, task_id: str) -> bool:
        return any(tid == task_id and not worker.done() for worker, tid in self._draining.items())

    def restore_outcome(self, outcome: SupervisedOutcome) -> None:
        """Restore a durable task outcome without executing the operation again."""
        self._outcomes[outcome.task_id] = outcome

    def get_outcome(self, task_id: str) -> SupervisedOutcome | None:
        return self._outcomes.get(task_id)

    def reconcile(
        self,
        task_id: str,
        *,
        succeeded: bool,
        value: Any = None,
        note: str | None = None,
    ) -> SupervisedOutcome:
        """Explicitly reconcile an `unknown` outcome after host verification."""
        existing = self._outcomes.get(task_id)
        if existing is None:
            raise KeyError(f"Unknown supervised task '{task_id}'.")
        if existing.state != "unknown" and not existing.outcome_unknown:
            raise ValueError(f"Task '{task_id}' does not require reconciliation (state={existing.state!r}).")
        updated = replace(
            existing,
            state="completed" if succeeded else "failed",
            value=value if value is not None else existing.value,
            error=None if succeeded else (note or existing.error or "Reconciled as failed"),
            outcome_unknown=False,
            reconciled=True,
        )
        if self._on_reconcile is not None:
            self._on_reconcile(updated)
        self._outcomes[task_id] = updated
        return updated

    async def run(
        self,
        coro_factory: Callable[[ProgressTracker, asyncio.Event], Awaitable[Any]],
        *,
        task_id: str | None = None,
        side_effect: ToolSideEffect = "mutating",
        retryable: bool = False,
        idempotent: bool = False,
        cancel_event: asyncio.Event | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> SupervisedOutcome:
        """Execute a supervised operation with independent stall/task timeouts and safe-only retries."""
        tid = task_id or f"sup_{uuid.uuid4().hex[:8]}"
        cfg = self.config
        can_retry = retryable and (side_effect == "read_only" or idempotent)
        max_attempts = (1 + cfg.max_safe_retries) if can_retry else 1
        attempts = 0
        last_outcome: SupervisedOutcome | None = None

        while attempts < max_attempts:
            attempts += 1
            outcome = await self._run_single_attempt(
                tid,
                coro_factory,
                side_effect=side_effect,
                attempt=attempts,
                cancel_event=cancel_event,
            )
            last_outcome = outcome
            if outcome.state in ("completed", "cancelled", "unknown") or outcome.outcome_unknown:
                break
            if not can_retry or attempts >= max_attempts:
                break
            delay = min(cfg.retry_base_delay_sec * (2 ** (attempts - 1)), cfg.retry_max_delay_sec)
            if cancel_event is not None and cancel_event.is_set():
                break
            await sleep_fn(delay)

        assert last_outcome is not None
        self._outcomes[tid] = last_outcome
        return last_outcome

    async def _run_single_attempt(
        self,
        task_id: str,
        coro_factory: Callable[[ProgressTracker, asyncio.Event], Awaitable[Any]],
        *,
        side_effect: ToolSideEffect,
        attempt: int,
        cancel_event: asyncio.Event | None,
    ) -> SupervisedOutcome:
        cfg = self.config
        tracker = ProgressTracker(clock=cfg.clock)
        local_cancel = asyncio.Event()
        if cancel_event is not None and cancel_event.is_set():
            now = cfg.clock()
            return SupervisedOutcome(
                task_id=task_id,
                state="cancelled",
                error="Cancelled before start.",
                attempts=attempt,
                started_at=tracker.started_at,
                ended_at=now,
                last_heartbeat_at=tracker.last_heartbeat_at,
                last_progress_at=tracker.last_progress_at,
            )

        async def _invoke_worker() -> Any:
            return await coro_factory(tracker, local_cancel)

        worker = asyncio.create_task(
            _invoke_worker(),
            name=f"stratum-supervised-{task_id}-a{attempt}",
        )
        trigger_state: SupervisionState | None = None
        trigger_reason: str | None = None

        async def _watchdog() -> None:
            nonlocal trigger_state, trigger_reason
            limits = [
                val
                for val in (cfg.task_timeout_sec, cfg.stall_timeout_sec)
                if val is not None and val > 0
            ]
            step_sleep = (
                max(0.002, min(cfg.poll_interval_sec, min(limits) / 4.0))
                if limits
                else cfg.poll_interval_sec
            )
            while not worker.done():
                now = cfg.clock()
                if cancel_event is not None and cancel_event.is_set():
                    trigger_state = "cancelled"
                    trigger_reason = "Cancelled by caller."
                    local_cancel.set()
                    worker.cancel()
                    return
                if cfg.task_timeout_sec is not None and (now - tracker.started_at) >= cfg.task_timeout_sec:
                    trigger_state = "timed_out"
                    trigger_reason = f"Task timed out after {cfg.task_timeout_sec:.3f}s."
                    local_cancel.set()
                    worker.cancel()
                    return
                if (
                    cfg.stall_timeout_sec is not None
                    and tracker.state == "running"
                    and (now - tracker.last_progress_at) >= cfg.stall_timeout_sec
                ):
                    trigger_state = "stalled"
                    trigger_reason = (
                        f"Task stalled with no progress for {now - tracker.last_progress_at:.3f}s "
                        f"(limit {cfg.stall_timeout_sec:.3f}s)."
                    )
                    local_cancel.set()
                    worker.cancel()
                    return
                if cancel_event is None:
                    await asyncio.sleep(step_sleep)
                else:
                    try:
                        async with asyncio.timeout(step_sleep):
                            await cancel_event.wait()
                    except TimeoutError:
                        pass

        watchdog = asyncio.create_task(_watchdog(), name=f"stratum-watchdog-{task_id}")

        def finish(
            state: SupervisionState,
            error: str | None = None,
            *,
            value: Any = None,
            partial: str = "",
            uncertain: bool = False,
        ) -> SupervisedOutcome:
            # A final model message cannot resolve an earlier uncertain tool call.
            ids = list(dict.fromkeys([*tracker.uncertain_writes, *tracker.pending_writes.values()]))
            if uncertain and not ids:
                ids.append(f"rec_{uuid.uuid4().hex[:10]}")
            if ids:
                state = "unknown"
                error = error or "Unconfirmed tool side effects. Verify all reconciliation IDs before retrying."
            return SupervisedOutcome(
                task_id=task_id,
                state=state,
                error=error,
                value=value,
                outcome_unknown=bool(ids),
                reconciliation_id=ids[0] if ids else None,
                reconciliation_ids=tuple(ids),
                attempts=attempt,
                started_at=tracker.started_at,
                ended_at=cfg.clock(),
                last_heartbeat_at=tracker.last_heartbeat_at,
                last_progress_at=tracker.last_progress_at,
                partial_output=partial or tracker.partial_output,
                usage=dict(tracker.usage),
            )

        def consume(task: asyncio.Task[Any]) -> None:
            self._draining.pop(task, None)
            if not task.cancelled():
                task.exception()

        async def stop_worker() -> SupervisedOutcome:
            local_cancel.set()
            if not worker.done() and not worker.cancelling():
                worker.cancel()
            _, pending = await asyncio.wait({worker}, timeout=cfg.cancel_grace_sec)
            if pending:
                self._draining[worker] = task_id
                worker.add_done_callback(consume)
                return finish(
                    "unknown",
                    f"{trigger_reason or 'Task interrupted'} Worker did not respond to cancellation "
                    f"within {cfg.cancel_grace_sec:.2f}s. Verify the outcome before retrying.",
                    uncertain=True,
                )
            consume(worker)
            return finish(
                trigger_state or "cancelled",
                trigger_reason or "Task cancelled.",
                uncertain=(side_effect != "read_only" and trigger_state in ("timed_out", "stalled")
                           and tracker.state != "waiting_slot"),
            )

        try:
            await asyncio.wait({worker, watchdog}, return_when=asyncio.FIRST_COMPLETED)
            if trigger_state is not None or worker.cancelled() or not worker.done():
                return await stop_worker()
            exc = worker.exception()
            if isinstance(exc, UncertainSideEffectError):
                tracker.uncertain_writes.append(exc.reconciliation_id)
                return finish("unknown", str(exc), partial=exc.partial_output)
            if exc is not None:
                return finish("failed", f"{type(exc).__name__}: {exc}")
            if tracker.parent_reply_timed_out:
                return finish("timed_out", "Timed out waiting for parent reply.")
            if cancel_event is not None and cancel_event.is_set():
                return finish("cancelled", "Cancelled by caller.")
            return finish("completed", value=worker.result())
        except asyncio.CancelledError:
            # Job shutdown and caller-side deadlines can cancel the supervisor itself.
            # Its independently scheduled worker must never be abandoned silently.
            self._outcomes[task_id] = await stop_worker()
            raise
        finally:
            if not watchdog.done():
                watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Forcefully terminate a child process and all of its descendants, ensuring zero orphans."""
    if proc.returncode is not None:
        return
    pid = proc.pid
    if os.name == "nt":
        # On Windows, `taskkill /F /T /PID` kills the entire descendant tree cleanly.
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=5.0)
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
    else:
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), timeout=0.5)
            return
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(os.getpgid(pid), signal.SIGKILL)
    with contextlib.suppress(TimeoutError, OSError):
        await asyncio.wait_for(proc.wait(), timeout=5.0)


@dataclass(frozen=True, slots=True)
class ProcessRunResult:
    """Structured outcome of an isolated managed subprocess execution."""

    task_id: str
    state: SupervisionState
    pid: int
    exit_code: int | None
    stdout: str
    stderr: str
    outcome_unknown: bool = False
    reconciliation_id: str | None = None
    error: str | None = None
    elapsed_sec: float = 0.0


class ManagedProcessRunner:
    """
    Isolated OS subprocess runner for work that may block the Python asyncio event loop.
    Guarantees hard process-tree termination on timeout, stall, cancellation, or `aclose()`,
    leaving zero orphan processes behind.
    """

    def __init__(self, *, cwd: Path | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.cwd = cwd.resolve() if cwd is not None else None
        self._clock = clock
        self._active: dict[int, asyncio.subprocess.Process] = {}

    @property
    def active_pids(self) -> tuple[int, ...]:
        return tuple(pid for pid, proc in self._active.items() if proc.returncode is None)

    async def run(
        self,
        command: Sequence[str],
        *,
        task_id: str | None = None,
        timeout_sec: float | None = None,
        stall_timeout_sec: float | None = None,
        heartbeat_prefix: str = "HEARTBEAT:",
        side_effect: ToolSideEffect = "mutating",
        cancel_event: asyncio.Event | None = None,
        env: dict[str, str] | None = None,
    ) -> ProcessRunResult:
        if not command:
            raise ValueError("command must be non-empty.")
        tid = task_id or f"proc_{uuid.uuid4().hex[:8]}"
        started = self._clock()
        last_progress = started

        popen_kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": str(self.cwd) if self.cwd is not None else None,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        proc = await asyncio.create_subprocess_exec(*command, **popen_kwargs)
        self._active[proc.pid] = proc
        stdout_lines: list[str] = []
        stderr_chunks: list[bytes] = []

        async def _read_stdout() -> None:
            nonlocal last_progress
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if heartbeat_prefix and line.startswith(heartbeat_prefix):
                    # Heartbeat proves liveness ONLY; does NOT reset stall/progress timer.
                    continue
                last_progress = self._clock()
                stdout_lines.append(line)

        async def _read_stderr() -> None:
            assert proc.stderr is not None
            data = await proc.stderr.read()
            if data:
                stderr_chunks.append(data)

        reader_out = asyncio.create_task(_read_stdout())
        reader_err = asyncio.create_task(_read_stderr())
        wait_proc = asyncio.create_task(proc.wait())

        terminal_state: SupervisionState | None = None
        terminal_error: str | None = None

        try:
            while not wait_proc.done():
                now = self._clock()
                if cancel_event is not None and cancel_event.is_set():
                    terminal_state = "cancelled"
                    terminal_error = "Cancelled by caller."
                    break
                if timeout_sec is not None and (now - started) >= timeout_sec:
                    terminal_state = "timed_out"
                    terminal_error = f"Managed process timed out after {timeout_sec:.3f}s."
                    break
                if stall_timeout_sec is not None and (now - last_progress) >= stall_timeout_sec:
                    terminal_state = "stalled"
                    terminal_error = f"Managed process made no progress for {now - last_progress:.3f}s."
                    break
                await asyncio.sleep(0.02)

            if terminal_state is not None:
                await _terminate_process_tree(proc)

            await asyncio.gather(reader_out, reader_err, wait_proc, return_exceptions=True)
            ended = self._clock()
            stdout_text = "\n".join(stdout_lines)
            stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

            if terminal_state is not None:
                uncertain = side_effect != "read_only" and terminal_state in ("timed_out", "stalled")
                return ProcessRunResult(
                    task_id=tid,
                    state="unknown" if uncertain else terminal_state,
                    pid=proc.pid,
                    exit_code=proc.returncode,
                    stdout=stdout_text,
                    stderr=stderr_text,
                    outcome_unknown=uncertain,
                    reconciliation_id=f"rec_{uuid.uuid4().hex[:10]}" if uncertain else None,
                    error=terminal_error,
                    elapsed_sec=max(0.0, ended - started),
                )

            if proc.returncode == 0:
                return ProcessRunResult(
                    task_id=tid,
                    state="completed",
                    pid=proc.pid,
                    exit_code=0,
                    stdout=stdout_text,
                    stderr=stderr_text,
                    elapsed_sec=max(0.0, ended - started),
                )

            # Non-zero crash on a mutating process leaves side effects uncertain (`unknown`).
            crashed_mutating = side_effect != "read_only"
            return ProcessRunResult(
                task_id=tid,
                state="unknown" if crashed_mutating else "failed",
                pid=proc.pid,
                exit_code=proc.returncode,
                stdout=stdout_text,
                stderr=stderr_text,
                outcome_unknown=crashed_mutating,
                reconciliation_id=f"rec_{uuid.uuid4().hex[:10]}" if crashed_mutating else None,
                error=stderr_text or f"Process exited with code {proc.returncode}",
                elapsed_sec=max(0.0, ended - started),
            )
        except asyncio.CancelledError:
            await _terminate_process_tree(proc)
            await asyncio.gather(reader_out, reader_err, wait_proc, return_exceptions=True)
            raise
        finally:
            self._active.pop(proc.pid, None)

    async def aclose(self) -> None:
        """Terminate all tracked managed subprocesses cleanly (zero orphans)."""
        for proc in list(self._active.values()):
            await _terminate_process_tree(proc)
        self._active.clear()
