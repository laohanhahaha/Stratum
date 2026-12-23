"""Phase E acceptance tests: supervision, independent timeouts, stall detection, safe retries, and process isolation."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentRoleSpec,
    AgentSession,
    AgentToolResult,
    ManagedProcessRunner,
    ProgressTracker,
    RoleRegistry,
    SubagentOrchestrator,
    SubagentTaskSpec,
    SupervisionConfig,
    TaskSupervisor,
    UncertainSideEffectError,
)
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
)
from stratum.session import SessionManager
from stratum.tools.multi_agent import DelegateParallelTool, DelegateTaskTool, attach_multi_agent

MODEL = ModelSpec("faux", "phase-e", "faux", context_window=64_000, max_output_tokens=4_096)


def _is_pid_alive(pid: int) -> bool:
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


async def test_independent_llm_and_tool_timeouts_distinguish_read_only_vs_mutating(
    tmp_path: Path,
) -> None:
    """LLM requests and tool executions have independent timeouts; mutating timeout marks outcome_unknown."""

    class _HangingProvider:
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            del request, kwargs
            s = AssistantEventStream()

            async def _hang() -> None:
                await asyncio.Event().wait()

            s.start(_hang())
            return s

    reg = ProviderRegistry()
    reg.register("faux", _HangingProvider())
    agent = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        registry=reg,
        llm_timeout_sec=0.05,
    )
    try:
        msgs = await agent.prompt("hang llm").result()
        last = msgs[-1]
        assert isinstance(last, AssistantMessage)
        assert last.stop_reason == "error"
        assert "timed out" in (last.error_message or "").lower()
    finally:
        await agent.aclose()

    # Now test independent tool timeout on read_only vs mutating tools.
    class _SlowTool:
        description = "Sleeps forever"
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        def __init__(self, name: str, side_effect: str) -> None:
            self.name = name
            self.side_effect = side_effect

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del args, cancel_event
            await asyncio.Event().wait()
            return AgentToolResult.text("never")

    ro_tool = _SlowTool("slow_read", "read_only")
    mut_tool = _SlowTool("slow_write", "mutating")
    provider = FauxProvider(
        [
            AssistantMessage(
                (
                    ToolCallContent("c1", "slow_read", {}),
                    ToolCallContent("c2", "slow_write", {}),
                ),
                "faux",
                "phase-e",
                "faux",
                stop_reason="tool_use",
            ),
            AssistantMessage((TextContent("recovered"),), "faux", "phase-e", "faux"),
        ]
    )
    reg2 = ProviderRegistry()
    reg2.register("faux", provider)
    agent2 = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=[ro_tool, mut_tool],
        registry=reg2,
        tool_timeout_sec=0.05,
    )
    try:
        msgs2 = await agent2.prompt("run slow tools").result()
        results = {m.tool_call_id: m for m in msgs2 if isinstance(m, ToolResultMessage)}
        assert results["c1"].details["timed_out"] is True
        assert results["c1"].details["outcome_unknown"] is False
        assert results["c2"].details["timed_out"] is True
        assert results["c2"].details["outcome_unknown"] is True
    finally:
        await agent2.aclose()


async def test_testable_clock_liveness_vs_progress_stall_and_waiting_states() -> None:
    """Heartbeat-only work is caught as stalled via injectable clock; legitimate waiting states are respected."""
    now = 100.0

    def fake_clock() -> float:
        return now

    sup = TaskSupervisor(
        SupervisionConfig(
            stall_timeout_sec=5.0,
            poll_interval_sec=0.01,
            clock=fake_clock,
        )
    )

    # 1. Heartbeating without progress triggers `stalled`!
    async def _heartbeat_only(tracker: ProgressTracker, cancel: asyncio.Event) -> str:
        nonlocal now
        while not cancel.is_set():
            tracker.heartbeat()
            now += 2.0
            await asyncio.sleep(0.01)
        return "stopped"

    out_stalled = await sup.run(_heartbeat_only, side_effect="read_only")
    assert out_stalled.state == "stalled"
    assert out_stalled.last_heartbeat_at > out_stalled.last_progress_at

    # 2. Worker explicitly in `waiting_parent` / `waiting_approval` is NOT falsely flagged as stalled!
    now = 200.0

    async def _waiting_then_progress(tracker: ProgressTracker, _cancel: asyncio.Event) -> str:
        nonlocal now
        tracker.set_state("waiting_parent")
        now += 10.0  # Exceeds stall_timeout_sec while legitimately waiting for parent!
        await asyncio.sleep(0.03)
        tracker.set_state("running")
        tracker.progress("received answer")
        return "finished"

    out_wait = await sup.run(_waiting_then_progress, side_effect="read_only")
    assert out_wait.state == "completed" and out_wait.value == "finished"
    assert "received answer" in out_wait.partial_output


async def test_cancel_unresponsive_and_uncertain_writes_never_hang_or_replay() -> None:
    """Uncooperative coroutines return `unknown` after cancel_grace_sec; uncertain writes never replay."""
    sup = TaskSupervisor(
        SupervisionConfig(
            task_timeout_sec=0.04,
            cancel_grace_sec=0.06,
            poll_interval_sec=0.01,
            max_safe_retries=3,
            retry_base_delay_sec=0.005,
        )
    )
    release_stubborn = asyncio.Event()

    async def _stubborn(tracker: ProgressTracker, _cancel: asyncio.Event) -> str:
        tracker.progress("step-1-partial")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Deliberately ignore cancellation until released!
            await release_stubborn.wait()
        return "too-late"

    out = await sup.run(_stubborn, side_effect="mutating", retryable=True)
    release_stubborn.set()
    assert out.state == "unknown"
    assert out.outcome_unknown is True
    assert out.reconciliation_id is not None
    assert "step-1-partial" in out.partial_output
    assert out.attempts == 1  # Never replayed!

    # Host can reconcile `unknown` after inspecting external state.
    reconciled = sup.reconcile(out.task_id, succeeded=True, value="verified_ok")
    assert reconciled.state == "completed" and reconciled.reconciled is True

    # Safe read-only operation retries with bounded backoff and succeeds on attempt 3.
    ro_attempts = 0

    async def _flaky_read(_tracker: ProgressTracker, _cancel: asyncio.Event) -> str:
        nonlocal ro_attempts
        ro_attempts += 1
        if ro_attempts < 3:
            raise ConnectionError("transient read error")
        return "read_ok"

    ro_out = await sup.run(_flaky_read, side_effect="read_only", retryable=True)
    assert ro_out.state == "completed" and ro_out.value == "read_ok" and ro_attempts == 3

    # Mutating operation with uncertain side effect executes ONCE and NEVER replays!
    write_count = 0

    async def _uncertain_write(tracker: ProgressTracker, _cancel: asyncio.Event) -> str:
        nonlocal write_count
        write_count += 1
        tracker.progress("sent remote write")
        raise UncertainSideEffectError("Connection dropped after sending write request.")

    mut_out = await sup.run(_uncertain_write, side_effect="mutating", retryable=True, idempotent=True)
    assert write_count == 1
    assert mut_out.state == "unknown" and mut_out.outcome_unknown is True
    assert mut_out.reconciliation_id is not None


async def test_managed_process_isolation_timeout_stall_crash_and_zero_orphans(tmp_path: Path) -> None:
    """ManagedProcessRunner isolates blocking CPU/sleep work, enforces timeout/stall, preserves unknown on crash, and leaves zero orphans."""
    runner = ManagedProcessRunner(cwd=tmp_path)
    try:
        # 1. Blocking infinite loop killed cleanly on timeout with zero orphans!
        res_to = await runner.run(
            [sys.executable, "-u", "-c", "import time; print('started'); time.sleep(30)"],
            timeout_sec=0.15,
            side_effect="read_only",
        )
        assert res_to.state == "timed_out"
        assert "started" in res_to.stdout
        assert runner.active_pids == ()
        assert not _is_pid_alive(res_to.pid)

        # 2. Heartbeat-only subprocess triggers stall_timeout_sec and kills process!
        res_stall = await runner.run(
            [
                sys.executable,
                "-u",
                "-c",
                "import time\nfor _ in range(50):\n    print('HEARTBEAT:alive', flush=True)\n    time.sleep(0.03)\n",
            ],
            stall_timeout_sec=0.15,
            side_effect="read_only",
        )
        assert res_stall.state == "stalled"
        assert not _is_pid_alive(res_stall.pid)

        # 3. Mutating subprocess crashes after writing once -> `unknown` with preserved partial stdout, no duplicate write!
        marker = tmp_path / "writes.log"
        crash_script = (
            f"from pathlib import Path; import sys\n"
            f"with Path({str(marker)!r}).open('a') as f: f.write('W\\n')\n"
            f"print('partial_written', flush=True)\n"
            f"sys.exit(2)\n"
        )
        res_crash = await runner.run(
            [sys.executable, "-u", "-c", crash_script],
            side_effect="mutating",
        )
        assert res_crash.state == "unknown" and res_crash.outcome_unknown is True
        assert res_crash.reconciliation_id is not None
        assert "partial_written" in res_crash.stdout
        assert marker.read_text(encoding="utf-8") == "W\n"
    finally:
        await runner.aclose()
    assert runner.active_pids == ()


async def test_subagent_orchestrator_with_supervision_timeouts_does_not_hang_parent(
    tmp_path: Path,
) -> None:
    """Supervised subagent hits LLM timeout cleanly and returns actionable error record to parent."""

    class _SlowChildProvider:
        def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
            del request, kwargs
            s = AssistantEventStream()

            async def _hang() -> None:
                await asyncio.Event().wait()

            s.start(_hang())
            return s

    reg = ProviderRegistry()
    reg.register("faux", _SlowChildProvider())
    parent = AgentSession(model=MODEL, session=SessionManager.in_memory(cwd=str(tmp_path)), registry=reg)
    roles = RoleRegistry.from_specs([AgentRoleSpec("scout", "Scout", "You are scout.", frozenset())])
    orch = SubagentOrchestrator(
        parent,
        role_registry=roles,
        supervision=SupervisionConfig(llm_timeout_sec=0.05),
    )
    try:
        rec = await orch.run_task(SubagentTaskSpec(role="scout", task="hang"))
        assert rec.status == "error"
        assert rec.error and "timed out" in rec.error.lower()
    finally:
        await orch.aclose()
        await parent.aclose()


async def test_subagent_orchestrator_enforces_task_and_stall_timeouts_across_modes(
    tmp_path: Path,
) -> None:
    """
    P0-3 acceptance: silent 300ms model must be interrupted by task_timeout_sec (60ms) and
    stall_timeout_sec (40ms) independently (with llm_timeout_sec=None) across wait, persistent,
    and background modes—never completing at 300ms with status='completed'.
    """
    import time

    class _SilentSlowProvider:
        def stream(self, request: Any, **kwargs: Any) -> AssistantEventStream:
            del request, kwargs
            s = AssistantEventStream()

            async def _slow() -> None:
                await asyncio.sleep(0.30)
                msg = AssistantMessage(
                    (TextContent("should have timed out before 300ms"),),
                    "faux",
                    "phase-e",
                    "faux",
                )
                s.finish(msg)

            s.start(_slow())
            return s

    reg = ProviderRegistry()
    reg.register("faux", _SilentSlowProvider())
    roles = RoleRegistry.from_specs([AgentRoleSpec("scout", "Scout", "You are scout.", frozenset())])

    # 1. Task timeout ONLY (60ms) across wait, persistent, and background.
    parent_task_to = AgentSession(
        model=MODEL, session=SessionManager.in_memory(cwd=str(tmp_path)), registry=reg
    )
    orch_task_to = SubagentOrchestrator(
        parent_task_to,
        role_registry=roles,
        supervision=SupervisionConfig(task_timeout_sec=0.06),
    )
    try:
        t0 = time.monotonic()
        rec_wait = await orch_task_to.run_task(SubagentTaskSpec(role="scout", task="slow wait"))
        assert (time.monotonic() - t0) < 0.25
        assert rec_wait.status == "timed_out"

        t1 = time.monotonic()
        snap_pers = await orch_task_to.spawn_child("scout", "slow persistent", wait=True)
        assert (time.monotonic() - t1) < 0.25
        assert snap_pers.state == "timed_out"

        t2 = time.monotonic()
        bg_job = await orch_task_to.submit_background(SubagentTaskSpec(role="scout", task="slow bg"))
        done_job = await parent_task_to.jobs.wait(bg_job.id)
        assert (time.monotonic() - t2) < 0.25
        assert done_job.status == "timed_out"
        assert done_job.result["status"] == "timed_out"
        default = SubagentOrchestrator(parent_task_to, role_registry=roles, default_wall_time_sec=0.06)
        parallel = await DelegateParallelTool(default).execute({
            "tasks": [{"role": "scout", "task": t} for t in ("one", "two")]
        })
        assert parallel.is_error
        assert [run["status"] for run in parallel.details["runs"]] == ["timed_out", "timed_out"]
        await default.aclose()
    finally:
        await orch_task_to.aclose()
        await parent_task_to.aclose()

    # 2. Stall timeout ONLY (40ms) across wait, persistent, and background.
    parent_stall = AgentSession(
        model=MODEL, session=SessionManager.in_memory(cwd=str(tmp_path)), registry=reg
    )
    orch_stall = SubagentOrchestrator(
        parent_stall,
        role_registry=roles,
        supervision=SupervisionConfig(stall_timeout_sec=0.04),
    )
    try:
        t0 = time.monotonic()
        rec_wait = await orch_stall.run_task(SubagentTaskSpec(role="scout", task="stalled wait"))
        assert (time.monotonic() - t0) < 0.25
        assert rec_wait.status == "stalled"

        t1 = time.monotonic()
        snap_pers = await orch_stall.spawn_child("scout", "stalled persistent", wait=True)
        assert (time.monotonic() - t1) < 0.25
        assert snap_pers.state == "stalled"

        t2 = time.monotonic()
        bg_job = await orch_stall.submit_background(SubagentTaskSpec(role="scout", task="stalled bg"))
        done_job = await parent_stall.jobs.wait(bg_job.id)
        assert (time.monotonic() - t2) < 0.25
        assert done_job.status == "timed_out"
        assert done_job.result["status"] == "stalled"
    finally:
        await orch_stall.aclose()
        await parent_stall.aclose()


async def test_mutating_subagent_timeout_returns_unknown_reconcilable_without_replay(
    tmp_path: Path,
) -> None:
    """P0-3 safety: mutating subagent hitting task timeout reports `unknown` + reconciliation_id with ZERO auto-replay."""
    attempts = 0

    class _SlowMutatingProvider:
        def stream(self, request: Any, **kwargs: Any) -> AssistantEventStream:
            nonlocal attempts
            del request, kwargs
            attempts += 1
            s = AssistantEventStream()

            async def _slow() -> None:
                await asyncio.sleep(0.30)
                msg = AssistantMessage(
                    (TextContent("late write done"),),
                    "faux",
                    "phase-e",
                    "faux",
                )
                s.finish(msg)

            s.start(_slow())
            return s

    reg = ProviderRegistry()
    reg.register("faux", _SlowMutatingProvider())
    parent = AgentSession(
        model=MODEL, session=SessionManager.in_memory(cwd=str(tmp_path)), registry=reg
    )
    roles = RoleRegistry.from_specs(
        [
            AgentRoleSpec(
                "writer",
                "Mutating writer",
                "Write files.",
                frozenset(),
                can_mutate_workspace=True,
            )
        ]
    )
    orch = SubagentOrchestrator(
        parent,
        role_registry=roles,
        supervision=SupervisionConfig(task_timeout_sec=0.05, max_safe_retries=3),
    )
    try:
        rec = await orch.run_task(SubagentTaskSpec(role="writer", task="write remote"))
        assert rec.status == "unknown"
        assert rec.outcome_unknown is True
        assert rec.reconciliation_id is not None
        assert attempts == 1  # Strictly NO blind replay of mutating work!
        assert orch.supervisor is not None
        reconciled = orch.supervisor.reconcile(rec.run_id, succeeded=True, value="verified")
        assert reconciled.reconciled is True and reconciled.state == "completed"
    finally:
        await orch.aclose()
        await parent.aclose()


@pytest.mark.parametrize("framework_limit", [None, 4.0])
async def test_tool_own_timeout_error_returns_clean_error(
    tmp_path: Path, framework_limit: float | None,
) -> None:
    """An upstream timeout is distinguishable even when the framework has its own deadline."""

    class _RaisingTimeoutTool:
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        def __init__(self, name: str, side_effect: str) -> None:
            self.name = name
            self.description = f"Raises TimeoutError ({side_effect})"
            self.side_effect = side_effect

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del args, cancel_event
            raise TimeoutError("upstream RPC timed out")

    ro_tool = _RaisingTimeoutTool("probe_ro", "read_only")
    mut_tool = _RaisingTimeoutTool("write_mut", "mutating")

    provider = FauxProvider(
        [
            AssistantMessage(
                (
                    ToolCallContent("c_ro", "probe_ro", {}),
                    ToolCallContent("c_mut", "write_mut", {}),
                ),
                "faux",
                "phase-e",
                "faux",
                stop_reason="tool_use",
            ),
            AssistantMessage((TextContent("handled both timeouts"),), "faux", "phase-e", "faux"),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", provider)
    session = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=[ro_tool, mut_tool],
        registry=reg,
        tool_timeout_sec=framework_limit,
    )
    try:
        msgs = await session.prompt("run both").result()
        results = {m.tool_name: m for m in msgs if isinstance(m, ToolResultMessage)}
        assert results["probe_ro"].is_error is True
        assert results["probe_ro"].details["timed_out"] is True
        assert results["probe_ro"].details["timeout_source"] == "tool"
        assert results["probe_ro"].details["outcome_unknown"] is False

        assert results["write_mut"].is_error is True
        assert results["write_mut"].details["timed_out"] is True
        assert results["write_mut"].details["timeout_source"] == "tool"
        assert results["write_mut"].details["outcome_unknown"] is True
        assert results["write_mut"].details["reconciliation_id"] is not None
    finally:
        await session.aclose()


class _WriteGate:
    name = "write_gate"
    description = "Local simulated write"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    side_effect = "mutating"

    def __init__(self, *, upstream_timeout: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()
        self.upstream_timeout = upstream_timeout
        self.writes = 0
        self.calls = 0

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        self.calls += 1
        self.started.set()
        try:
            if self.upstream_timeout:
                raise TimeoutError("response lost")
            await self.release.wait()
            self.writes += 1
            return AgentToolResult.text("ok")
        finally:
            self.stopped.set()


def _writer_session(mgr: SessionManager, gate: _WriteGate, *ids: str) -> tuple[AgentSession, SubagentOrchestrator]:
    reg = ProviderRegistry()
    reg.register("faux", FauxProvider([
        AssistantMessage(tuple(ToolCallContent(tid, gate.name, {}) for tid in ids),
                         "faux", "phase-e", "faux", stop_reason="tool_use"),
        AssistantMessage((TextContent("finished"),), "faux", "phase-e", "faux"),
    ]))
    roles = RoleRegistry.from_specs([
        AgentRoleSpec("writer", "Writer", "Write", frozenset({gate.name}), can_mutate_workspace=True)
    ])
    parent = AgentSession(model=MODEL, session=mgr, registry=reg, tools=[gate])
    orch = attach_multi_agent(parent, role_registry=roles, max_concurrency=1,
                              supervision=SupervisionConfig(task_timeout_sec=2, cancel_grace_sec=0.1))
    return parent, orch


async def test_parent_cancel_stops_real_worker_and_preserves_unconfirmed_writes(tmp_path: Path) -> None:
    gate = _WriteGate()
    parent, orch = _writer_session(SessionManager.in_memory(cwd=str(tmp_path)), gate, "W")
    delegate = DelegateTaskTool(orch)
    try:
        first = await orch.spawn_child("writer", "write", wait=False)
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        queued = await orch.spawn_child("writer", "still queued", wait=False)
        assert (await asyncio.wait_for(orch.cancel_child(queued.agent_id), timeout=1)).state == "cancelled"
        result = await delegate.execute({"action": "cancel", "agent_id": first.agent_id})
        assert gate.stopped.is_set()
        assert result.is_error and result.details["state"] == "unknown"
        assert result.details["reconciliation_id"] == "rec_W"
        assert orch.records[-1].status == "unknown"
        gate.release.set()
        await asyncio.sleep(0)
        assert gate.writes == 0 and gate.calls == 1
        closed = await delegate.execute({"action": "close", "agent_id": first.agent_id})
        assert closed.details["outcome_unknown"]
    finally:
        gate.release.set()
        await parent.aclose()


@pytest.mark.parametrize("mode", ["wait", "persistent"])
async def test_uncertain_tool_results_survive_final_text_and_session_reopen(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "parent.jsonl"
    gate = _WriteGate(upstream_timeout=True)
    parent, orch = _writer_session(SessionManager.create(str(tmp_path), path), gate, "W1", "W2")
    try:
        result = await DelegateTaskTool(orch).execute({"execution": mode, "role": "writer", "task": "write twice"})
        assert result.is_error
        assert all(rid in str(result.content) for rid in ("rec_W1", "rec_W2"))
        rec = orch.records[-1]
        assert rec.status == "unknown" and rec.reconciliation_ids == ("rec_W1", "rec_W2")
        assert gate.calls == 2
    finally:
        await parent.aclose()

    reopened, restored = _writer_session(SessionManager.open(path), gate)
    try:
        outcome = restored.supervisor.get_outcome(rec.run_id)
        assert outcome and outcome.reconciliation_ids == rec.reconciliation_ids
        if mode == "persistent":
            aid = result.details["agent_id"]
            snap = restored.child_status(aid)
            assert snap.outcome_unknown and snap.reconciliation_id == "rec_W1"
            assert snap.last_summary == rec.summary
            with pytest.raises(RuntimeError, match="unknown"):
                await restored.assign_task(aid, "do not replay")
        restored.supervisor.reconcile(rec.run_id, succeeded=True, value="verified both")
        assert not restored.records[-1].outcome_unknown
        if mode == "persistent":
            assert restored.child_status(result.details["agent_id"]).state == "idle"
    finally:
        await reopened.aclose()

    final, checked = _writer_session(SessionManager.open(path), gate)
    try:
        assert checked.records[-1].status == "completed"
        assert checked.records[-1].summary == "verified both"
        assert gate.calls == 2
    finally:
        await final.aclose()


async def test_close_does_not_wait_forever_for_tool_that_ignores_cancel(tmp_path: Path) -> None:
    class Stubborn(_WriteGate):
        async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                await self.release.wait()
            self.stopped.set()
            return AgentToolResult.text("late")

    gate = Stubborn()
    parent, orch = _writer_session(SessionManager.in_memory(cwd=str(tmp_path)), gate, "W")
    try:
        snap = await orch.spawn_child("writer", "write", wait=False)
        await asyncio.wait_for(gate.started.wait(), 1)
        await asyncio.wait_for(orch.close_child(snap.agent_id), 1)
        stopped = orch.child_status(snap.agent_id)
        assert stopped.state == "unknown" and stopped.task_id
        assert not gate.stopped.is_set()
        with pytest.raises(RuntimeError, match="still running"):
            orch.supervisor.reconcile(stopped.task_id, succeeded=True)
        gate.release.set()
        await asyncio.wait_for(gate.stopped.wait(), 1)
        async with asyncio.timeout(1):
            while orch.supervisor.is_draining(stopped.task_id):
                await asyncio.sleep(0)
        assert orch.child_status(snap.agent_id).state == "unknown"
    finally:
        gate.release.set()
        await parent.aclose()


async def test_cancelled_wait_saves_unconfirmed_writes_before_propagating(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    gate = _WriteGate()
    parent, orch = _writer_session(SessionManager.create(str(tmp_path), path), gate, "W")
    try:
        task = asyncio.create_task(orch.run_task(SubagentTaskSpec("writer", "write")))
        await asyncio.wait_for(gate.started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.stopped.is_set() and gate.writes == 0
        saved = SessionManager.open(path).children[orch.records[-1].run_id]
        assert saved["record"]["reconciliation_id"] == "rec_W" and saved["status"] == "unknown"
    finally:
        gate.release.set()
        await parent.aclose()


async def test_outer_cancel_collects_supervised_worker() -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def worker(tracker: ProgressTracker, cancel: asyncio.Event) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    supervisor = TaskSupervisor()
    task = asyncio.create_task(supervisor.run(worker, task_id="test", side_effect="read_only"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()
    outcome = supervisor.get_outcome("test")
    assert outcome and outcome.state == "cancelled"
