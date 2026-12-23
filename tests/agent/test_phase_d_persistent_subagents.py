"""Phase D acceptance tests: persistent subagent lifecycle and controlled parent-child channel."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentRoleSpec,
    AgentSession,
    AgentToolResult,
    BudgetConfig,
    RoleRegistry,
    SubagentOrchestrator,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from stratum.ai.deferred import INVOKE, SEARCH
from stratum.plugins import CapabilityDiscoveryPlugin
from stratum.profiles import AgentProfile, assemble_agent
from stratum.session import SessionManager
from stratum.tools.multi_agent import attach_multi_agent

MODEL = ModelSpec("faux", "phase-d", "faux", context_window=64_000, max_output_tokens=4_096)


class _GateTool:
    description = "Pause until released"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    side_effect = "read_only"

    def __init__(self, name: str = "gate") -> None:
        self.name = name
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(
        self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
    ) -> AgentToolResult:
        del args
        self.started.set()
        if cancel_event is not None:
            wait_rel = asyncio.create_task(self.release.wait())
            wait_can = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {wait_rel, wait_can}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            if wait_can in done and cancel_event.is_set():
                return AgentToolResult.text("cancelled", is_error=True, details={"cancelled": True})
        else:
            await self.release.wait()
        return AgentToolResult.text("gate_passed")


def _msg(text: str, *, tokens: int = 10) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "faux", "phase-d", "faux", usage=Usage(input_tokens=tokens))


def _call_msg(call_id: str, name: str, args: dict[str, Any]) -> AssistantMessage:
    return AssistantMessage(
        (ToolCallContent(call_id, name, args),),
        "faux",
        "phase-d",
        "faux",
        stop_reason="tool_use",
    )


async def test_persistent_child_steer_blocked_reply_and_idle_context_continuation(
    tmp_path: Path,
) -> None:
    """Parent steers running child, answers blocked child, and assigns follow-up preserving child context."""
    gate = _GateTool("probe")
    seen_child_prompts: list[list[str]] = []

    def handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        texts = [
            m.text
            for m in req.messages
            if isinstance(m, (UserMessage, ToolResultMessage))
        ]
        seen_child_prompts.append(texts)
        last = req.messages[-1]
        # Task 1, turn 1: call gate tool so parent can steer mid-flight.
        if isinstance(last, UserMessage) and "Task 1" in last.text:
            return _call_msg("c_gate", "probe", {})
        # Task 1, turn 2: after gate completes and steering instruction arrives, report blocked!
        if isinstance(last, UserMessage) and "STEER: focus on roof" in last.text:
            return _call_msg(
                "c_block",
                "report_parent",
                {"kind": "blocked", "content": "Need target ceiling height?"},
            )
        # Task 1, turn 3: received parent reply -> finish Task 1 with secret fact remembered in child context.
        if isinstance(last, ToolResultMessage) and "3.2m" in last.text:
            return _msg("Task 1 done with roof=3.2m (secret_token=ALPHA42)")
        # Task 2 (after idle): verify child retained Task 1 context!
        if isinstance(last, UserMessage) and "Task 2" in last.text:
            all_text = "\n".join(
                m.text for m in req.messages if isinstance(m, (UserMessage, AssistantMessage, ToolResultMessage))
            )
            assert "ALPHA42" in all_text
            return _msg("Task 2 continued from ALPHA42")
        return _msg("fallback")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    parent = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=[gate],
        registry=reg,
    )
    roles = RoleRegistry.from_specs(
        [AgentRoleSpec("worker", "Persistent worker", "You are worker.", frozenset({"probe"}))]
    )
    orch = attach_multi_agent(parent, role_registry=roles, inject_guidance=False)

    try:
        # 1. Spawn persistent child asynchronously on Task 1.
        snap = await orch.spawn_child("worker", "Task 1: inspect structure", wait=False)
        agent_id = snap.agent_id
        await asyncio.wait_for(gate.started.wait(), timeout=3.0)

        # 2. Steer running child while tool is executing!
        steer_receipt = await orch.steer_child(agent_id, "STEER: focus on roof")
        gate.release.set()
        assert await asyncio.wait_for(steer_receipt, timeout=3.0) is True

        # 3. Wait until child enters `waiting_parent` via `report_parent(kind='blocked')`.
        for _ in range(100):
            if orch.channel.is_waiting_for_parent(agent_id):
                break
            await asyncio.sleep(0.01)
        assert orch.child_status(agent_id).state == "waiting_parent"
        blocked_msgs = [m for m in orch.channel.pending_for_parent(agent_id=agent_id) if m.kind == "blocked"]
        assert len(blocked_msgs) == 1 and "ceiling height" in blocked_msgs[0].content

        # 4. Parent replies -> child unblocks and completes Task 1, entering `idle`!
        orch.reply_child(agent_id, "Ceiling height is 3.2m.")
        rec1 = await orch.wait_child(agent_id, timeout=3.0)
        assert rec1 is not None and "ALPHA42" in rec1.summary
        assert orch.child_status(agent_id).state == "idle"
        assert orch.child_status(agent_id).task_id != agent_id

        # 5. Assign Task 2 to the idle child -> continues with prior isolated context!
        snap2 = await orch.assign_task(agent_id, "Task 2: verify previous token", wait=True)
        assert snap2.state == "idle"
        assert "ALPHA42" in snap2.last_summary
        # Parent's own message history stayed completely clean (zero child tool noise)!
        assert parent.active_messages == []

        # 6. Close child cleanly.
        await orch.close_child(agent_id)
        assert orch.child_status(agent_id).state == "closed"
    finally:
        await parent.aclose()


async def test_channel_security_blocks_forged_recipient_sibling_broadcast_cross_session_and_smuggling(
    tmp_path: Path,
) -> None:
    """Runtime rejects forged recipients, cross-session, sibling comms, broadcast, and nested delegation."""
    observed_child_tools: set[str] = set()

    def handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        names = {t.name for t in req.tools}
        if "You are worker." in (req.system_blocks[0].text if req.system_blocks else ""):
            observed_child_tools.update(names)
            # Attempt forged recipient via report_parent tool!
            if isinstance(req.messages[-1], UserMessage):
                return _call_msg(
                    "bad_rec",
                    "report_parent",
                    {"kind": "finding", "content": "hi sibling", "recipient": "agt_sibling"},
                )
            return _msg("done")
        return _msg("parent")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))

    # Give parent a CapabilityDiscoveryPlugin AND delegation tools to verify child gets NEITHER!
    class _PubTool:
        name = "pub_tool"
        side_effect = "read_only"
        description = "Public deferred tool"
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
            del args, cancel_event
            return AgentToolResult.text("ok")

    profile = AgentProfile("parent", "Parent prompt.", plugins=(CapabilityDiscoveryPlugin([_PubTool()]),))
    parent = assemble_agent(profile, cwd=tmp_path, model=MODEL, registry=reg).session
    roles = RoleRegistry.from_specs(
        [
            AgentRoleSpec(
                "worker",
                "Worker",
                "You are worker.",
                frozenset({"delegate_task", "delegate_parallel", "background_job", SEARCH, INVOKE}),
            )
        ]
    )
    orch = attach_multi_agent(parent, role_registry=roles, inject_guidance=False)

    try:
        c1 = await orch.spawn_child("worker", "Try smuggling", wait=True)
        c2 = await orch.spawn_child("worker", None, wait=True)

        # Child received ONLY `report_parent`, ZERO delegation or capability gateway tools!
        assert observed_child_tools == {"report_parent"}
        assert SEARCH not in observed_child_tools
        assert INVOKE not in observed_child_tools
        assert "delegate_task" not in observed_child_tools

        # Direct bus attempts: sibling, broadcast, forged recipient, cross-session ALL rejected!
        with pytest.raises(PermissionError, match="sibling"):
            orch.channel.send_from_child(
                agent_id=c1.agent_id, kind="finding", content="secret", recipient=c2.agent_id
            )
        with pytest.raises(PermissionError, match="broadcast"):
            orch.channel.send_from_child(
                agent_id=c1.agent_id, kind="finding", content="all", recipient="*"
            )
        with pytest.raises(PermissionError, match="Forged"):
            orch.channel.send_from_child(
                agent_id=c1.agent_id, kind="finding", content="spoof", recipient="other_parent"
            )
        with pytest.raises(PermissionError, match="Cross-session"):
            orch.channel.send_from_child(
                agent_id=c1.agent_id, kind="finding", content="x", session_id="foreign_session"
            )
        with pytest.raises(PermissionError, match="Cross-session"):
            orch.channel.send_from_parent(
                session_id="foreign_session", agent_id=c1.agent_id, kind="steer", content="hijack"
            )
    finally:
        await parent.aclose()


async def test_dedup_branch_visibility_persistence_restart_cancel_and_idle_wakeup_controls(
    tmp_path: Path,
) -> None:
    """Verify dedup, branch isolation, file-session restart recovery, cancellation, and wakeup limits."""
    path = tmp_path / "parent.jsonl"
    parent_calls = 0

    def handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        nonlocal parent_calls
        sys_txt = req.system_blocks[0].text if req.system_blocks else ""
        if "You are worker." in sys_txt:
            return _msg("child finished")
        parent_calls += 1
        return _msg("parent ack")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    session_mgr = SessionManager.create(str(tmp_path), path)
    root_entry = session_mgr.append_message(UserMessage("root"))
    branch_entry = session_mgr.append_message(UserMessage("branch A"))

    parent = AgentSession(model=MODEL, session=session_mgr, registry=reg)
    roles = RoleRegistry.from_specs([AgentRoleSpec("worker", "Worker", "You are worker.", frozenset())])
    orch = SubagentOrchestrator(parent, role_registry=roles, auto_wake_on_child_done=False)

    try:
        # 1. Spawn child on branch A; default auto_wake_on_child_done=False means 0 idle parent inference calls!
        snap = await orch.spawn_child("worker", "Compute A", wait=True)
        assert parent_calls == 0
        assert snap.state == "idle"

        # 2. Message deduplication by message_id.
        m1 = orch.channel.send_from_child(
            agent_id=snap.agent_id, kind="finding", content="dup", message_id="dup_1"
        )
        m2 = orch.channel.send_from_child(
            agent_id=snap.agent_id, kind="finding", content="dup", message_id="dup_1"
        )
        assert m1 == m2
        assert len([m for m in orch.channel.pending_for_parent() if m.message_id == "dup_1"]) == 1

        # 3. Switching branch back to root hides branch A child & messages!
        await parent.switch_branch(root_entry.id, summarize=False)
        assert orch.list_children() == []
        assert orch.channel.pending_for_parent() == []
        with pytest.raises(PermissionError, match="branch"):
            orch.channel.send_from_parent(
                session_id=session_mgr.header.id, agent_id=snap.agent_id, kind="assign", content="nope"
            )

        # Switch back to branch A -> visible again!
        await parent.switch_branch(branch_entry.id, summarize=False)
        assert len(orch.list_children()) == 1
    finally:
        await orch.aclose()
        await parent.aclose()

    # 4. Restart from disk: closed child stays closed; simulate an in-flight child on disk -> reloaded as `unknown`!
    channel_file = path.with_suffix(".children") / "channel.json"
    saved = channel_file.read_text(encoding="utf-8")
    import json

    raw = json.loads(saved)
    raw["bindings"].append(
        {
            "agent_id": "agt_inflight",
            "parent_session_id": session_mgr.header.id,
            "role": "worker",
            "branch_anchor": branch_entry.id,
            "state": "running",
            "persistent": True,
        }
    )
    channel_file.write_text(json.dumps(raw), encoding="utf-8")

    reopened_session = SessionManager.open(path)
    reopened_parent = AgentSession(
        model=MODEL,
        session=reopened_session,
        registry=reg,
        budget_config=BudgetConfig(max_turns=2),
    )
    # Opt-in auto_wake_on_child_done=True with max_auto_wakes=1!
    reopened_orch = SubagentOrchestrator(
        reopened_parent,
        role_registry=roles,
        auto_wake_on_child_done=True,
        max_auto_wakes=1,
    )
    try:
        assert reopened_orch.child_status("agt_inflight").state == "unknown"
        # First child completion wakes idle parent once; second completion respects max_auto_wakes=1!
        s1 = await reopened_orch.spawn_child("worker", "Wake 1", wait=True)
        await reopened_parent.wait_idle()
        assert parent_calls == 1
        s2 = await reopened_orch.spawn_child("worker", "Wake 2", wait=True)
        await reopened_parent.wait_idle()
        assert parent_calls == 1  # Capped at max_auto_wakes=1!
        assert s1.state == "idle" and s2.state == "idle"
    finally:
        await reopened_orch.aclose()
        await reopened_parent.aclose()


async def test_parent_model_autonomously_handles_blocked_child_and_reuses_context(
    tmp_path: Path,
) -> None:
    """
    P0-2 acceptance: parent LLM uses only standard attached tools (`delegate_task`) to spawn a
    persistent child, receive its `blocked` question without deadlock, reply autonomously (ZERO
    host intervention), receive completion, and reuse the idle child with preserved context.
    """
    parent_turn = 0
    child_turn = 0
    captured_agent_id: str | None = None

    def handler(request: LLMRequest, _idx: int) -> AssistantMessage:
        nonlocal parent_turn, child_turn, captured_agent_id
        is_child = any(t.name == "report_parent" for t in request.tools)
        if is_child:
            child_turn += 1
            msg_texts = [getattr(m, "text", "") for m in request.messages]
            if child_turn == 1:
                return _call_msg(
                    "rp_q1",
                    "report_parent",
                    {"kind": "blocked", "content": "请问客厅层高要求是多少?"},
                )
            if child_turn == 2:
                assert any("标准层高 3.0 米" in t for t in msg_texts)
                return _msg("已按 3.0 米层高完成客厅平面方案。")
            assert any("标准层高 3.0 米" in t for t in msg_texts)
            assert any("吊顶" in t for t in msg_texts)
            return _msg("基于 3.0 米层高, 建议吊顶净高 2.75 米。")

        parent_turn += 1
        parent_tool_names = {t.name for t in request.tools}
        assert parent_tool_names == {"delegate_task", "delegate_parallel", "background_job"}
        if parent_turn == 1:
            return _call_msg(
                "p1",
                "delegate_task",
                {"role": "worker", "task": "设计客厅布局", "execution": "persistent"},
            )
        if parent_turn == 2:
            last_res = request.messages[-1]
            assert isinstance(last_res, ToolResultMessage)
            assert "waiting_parent" in last_res.text
            assert "请问客厅层高要求是多少?" in last_res.text
            captured_agent_id = str(last_res.details["agent_id"])
            assert captured_agent_id
            return _call_msg(
                "p2",
                "delegate_task",
                {
                    "agent_id": captured_agent_id,
                    "action": "reply",
                    "reply": "标准层高 3.0 米",
                },
            )
        if parent_turn == 3:
            last_res = request.messages[-1]
            assert isinstance(last_res, ToolResultMessage)
            assert "state=idle" in last_res.text
            assert "已按 3.0 米层高完成客厅平面方案" in last_res.text
            assert captured_agent_id is not None
            return _call_msg(
                "p3",
                "delegate_task",
                {
                    "agent_id": captured_agent_id,
                    "task": "补充吊顶高度建议",
                },
            )
        last_res = request.messages[-1]
        assert isinstance(last_res, ToolResultMessage)
        assert "2.75 米" in last_res.text
        return _msg("客厅方案与吊顶建议均已完成 (3.0m / 2.75m)。")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    parent = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        registry=reg,
    )
    roles = RoleRegistry.from_specs(
        [AgentRoleSpec("worker", "Persistent worker", "Ask parent via report_parent when blocked.", frozenset())]
    )
    orch = attach_multi_agent(parent, role_registry=roles)
    try:
        msgs = await asyncio.wait_for(parent.prompt("帮我设计客厅并给吊顶建议").result(), timeout=5.0)
        final_text = next(
            m.text for m in reversed(msgs) if isinstance(m, AssistantMessage) and m.text
        )
        assert "2.75m" in final_text
        assert parent_turn == 4 and child_turn == 3
        assert captured_agent_id is not None
        assert orch.child_status(captured_agent_id).state == "idle"
    finally:
        await parent.aclose()


async def test_parent_cancel_and_blocked_timeout_clean_up_waiting_child(tmp_path: Path) -> None:
    """P0-2 edge cases: parent cancel and child blocked timeout both terminate cleanly without hanging."""

    def handler(request: LLMRequest, _idx: int) -> AssistantMessage:
        is_child = any(t.name == "report_parent" for t in request.tools)
        if is_child:
            if any(isinstance(m, ToolResultMessage) and m.is_error for m in request.messages):
                return _msg("超时未能获得回复, 停止任务。")
            return _call_msg(
                "rp_blk",
                "report_parent",
                {"kind": "blocked", "content": "需要确认关键参数"},
            )
        return _msg("parent ok")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    parent = AgentSession(
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        registry=reg,
    )
    roles = RoleRegistry.from_specs(
        [AgentRoleSpec("worker", "Worker", "Ask parent.", frozenset())]
    )
    orch = attach_multi_agent(parent, role_registry=roles, default_blocked_timeout_sec=0.08)
    try:
        # 1. Blocked timeout expires cleanly when parent never replies.
        snap = await orch.spawn_child("worker", "Need param", wait=True)
        assert snap.state == "waiting_parent" and snap.pending_question == "需要确认关键参数"
        rec = await asyncio.wait_for(orch.wait_child(snap.agent_id), timeout=2.0)
        assert rec is not None
        assert rec.status == "timed_out"
        assert orch.child_status(snap.agent_id).state == "timed_out"
        assert orch.channel.pending_for_parent() == []
        with pytest.raises(RuntimeError, match="no pending question"):
            orch.reply_child(snap.agent_id, "late answer")

        # 2. Parent cancel while waiting cancels child immediately.
        snap2 = await orch.spawn_child("worker", "Need param 2", wait=False)
        await asyncio.sleep(0.02)
        cancel_ev = asyncio.Event()
        cancel_ev.set()
        cancelled_snap = await orch.wait_child_until_event(snap2.agent_id, cancel_event=cancel_ev)
        assert cancelled_snap.state == "cancelled"
        assert orch.channel.pending_for_parent() == []
    finally:
        await parent.aclose()


async def test_acknowledged_tasks_do_not_consume_queue_or_overwrite_questions(tmp_path: Path) -> None:
    def handler(request: LLMRequest, index: int) -> AssistantMessage:
        if index == 130:
            return AssistantMessage(
                tuple(ToolCallContent(str(i), "report_parent", {"kind": "blocked", "content": f"Q{i}"})
                      for i in (1, 2)),
                "faux", "phase-d", "faux", stop_reason="tool_use",
            )
        if index == 131:
            results = [m for m in request.messages if isinstance(m, ToolResultMessage)]
            assert results[-2].details["parent_reply"] == "first answer"
            assert results[-1].details["pending_question"] is True
        return _msg("finished")

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    parent = AgentSession(model=MODEL, session=SessionManager.in_memory(cwd=str(tmp_path)), registry=reg)
    roles = RoleRegistry.from_specs([AgentRoleSpec("worker", "Worker", "Ask parent.")])
    orch = attach_multi_agent(parent, role_registry=roles, default_blocked_timeout_sec=1)
    try:
        snap = await orch.spawn_child("worker")
        for i in range(130):
            result = await orch.assign_task(snap.agent_id, f"task {i}")
            assert result.state == "idle" and result.last_summary == "finished"
            assert not orch.channel.pending_for_parent()
        blocked = await orch.assign_task(snap.agent_id, "two questions")
        assert blocked.pending_question == "Q1"
        assert len(orch.channel.pending_for_parent()) == 1
        reply = orch.reply_child(snap.agent_id, "first answer")
        assert reply.metadata["in_reply_to"] == blocked.pending_message_id
        assert (await orch.wait_child_until_event(snap.agent_id)).state == "idle"
        assert not orch.channel.pending_for_parent()
    finally:
        await parent.aclose()
