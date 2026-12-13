from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AgentSession,
    AgentToolResult,
    BudgetConfig,
    SubagentOrchestrator,
    SubagentTaskSpec,
    TraceRecorder,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from stratum.policy import ApprovalRequest, WorkspacePolicyGuard
from stratum.profiles.coding_roles import coding_role_registry
from stratum.recovery import CheckpointManager
from stratum.session import SessionManager
from stratum.tools import PlanTracker, create_default_tools

MODEL = ModelSpec("faux", "recovery", "faux")
DONE = AssistantMessage((TextContent("done"),), "faux", "recovery", "faux", usage=Usage(output_tokens=7))
WRITE = ToolCallContent("first", "write", {"path": "result.txt", "content": "saved"})


def request(*calls: ToolCallContent) -> AssistantMessage:
    return AssistantMessage(calls, "faux", "recovery", "faux", stop_reason="tool_use", usage=Usage(input_tokens=30))


def make_agent(root: Path, provider: FauxProvider, **options: Any) -> AgentSession:
    path = root / "session.jsonl"
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return AgentSession(
        session=SessionManager.open(path) if path.exists() else SessionManager.create(str(root), path),
        registry=registry, model=MODEL, checkpoint_manager=CheckpointManager(root),
        tools=options.pop("tools", create_default_tools(root, include_semantic=False, enable_diagnostics=False)),
        **options,
    )


class InterruptedWrite:
    name = "write"
    description = "Write once, then stop before returning"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    def __init__(self, root: Path, *, hard_exit: bool) -> None:
        self.root = root
        self.started = asyncio.Event()
        self.hard_exit = hard_exit

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        (self.root / args["path"]).write_text("already written", encoding="utf-8")
        if self.hard_exit:
            os._exit(37)
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("stalled tool should be cancelled")


async def crash_after_write(root: Path) -> None:
    agent = make_agent(root, FauxProvider([request(WRITE)]), tools=[InterruptedWrite(root, hard_exit=True)])
    await agent.prompt("Finish the report").result()


@pytest.mark.parametrize("hard_exit", [True, False])
async def test_stop_after_side_effect_does_not_repeat_write(tmp_path: Path, hard_exit: bool) -> None:
    if hard_exit:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(tmp_path)], timeout=20, check=False,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
        )
        assert result.returncode == 37
    else:
        tool = InterruptedWrite(tmp_path, hard_exit=False)
        agent = make_agent(tmp_path, FauxProvider([request(WRITE)]), tools=[tool])
        stream = agent.prompt("Finish the report")
        await asyncio.wait_for(tool.started.wait(), 3)
        await stream.aclose()
        await agent.aclose()

    approvals: list[ApprovalRequest] = []

    def deny(approval: ApprovalRequest) -> bool:
        approvals.append(approval)
        return False

    trace = TraceRecorder()
    provider = FauxProvider([request(WRITE), DONE])
    restored = make_agent(tmp_path, provider, policy_guard=WorkspacePolicyGuard(tmp_path, approval_callback=deny), trace=trace)
    info = restored.recovery_info()
    assert info and info["status"] == ("interrupted" if hard_exit else "paused")
    assert info["turns"] == info["tool_calls"] == 1 and info["tokens"] == 30
    assert info["pending_tools"] == ["write"] and info["files"] == {"result.txt": "outcome_unknown"}
    assert not provider.requests
    await restored.resume("Keep existing work").result()
    first = provider.requests[0].messages
    assert sum(isinstance(msg, ToolResultMessage) for msg in first) == 1
    assert isinstance(first[-2], ToolResultMessage) and first[-2].details["cancelled"]
    assert "Keep existing work" in first[-1].text
    assert len(approvals) == 1 and (tmp_path / "result.txt").read_text() == "already written"
    assert restored.cumulative_usage().total_tokens == 67
    assert any(span.kind == "recovery" and span.name == "resume" for span in trace.spans)
    reopened = SessionManager.open(tmp_path / "session.jsonl")
    assert reopened.run and reopened.run.run_id == info["run_id"] and reopened.run.status == "completed"
    await restored.aclose()


async def test_reopen_budget_preserves_usage_and_only_extends_exhausted_limit(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, FauxProvider([request(WRITE)]), budget_config=BudgetConfig(max_turns=1, max_total_tokens=40))
    await agent.prompt("save").result()
    await agent.aclose()
    provider = FauxProvider([DONE])
    restored = make_agent(tmp_path, provider)
    assert restored.session.run and restored.session.run.status == "budget_exhausted"
    with pytest.raises(ValueError, match="max_turns"):
        restored.prompt("continue")
    with pytest.raises(ValueError, match="higher"):
        restored.resume(new_limit=1)
    assert not provider.requests
    await restored.resume(new_limit=3).result()
    assert restored.session.run.limits["max_turns"] == 3 and restored.session.run.limits["max_total_tokens"] == 40
    assert restored.cumulative_usage().total_tokens == 37
    assert restored.recovery_info() is None
    await restored.aclose()


async def test_detached_and_compaction_usage_survive_abandon_and_restart(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, FauxProvider([]), budget_config=BudgetConfig(max_total_tokens=40))
    await agent.prompt("old").result()
    assert agent.session.run
    agent.session.append_compaction(summary="keep", first_kept_entry_id=agent.session.run.run_id,
                                    tokens_before=1000, usage=Usage(input_tokens=25))
    agent.session.record_detached_usage([Usage(input_tokens=16)])
    await agent.aclose()
    provider = FauxProvider([DONE])
    restored = make_agent(tmp_path, provider)
    with pytest.raises(ValueError, match="41 tokens"):
        restored.resume()
    assert not provider.requests
    restored.abandon()
    assert restored.session.run and restored.session.run.status == "cancelled"
    await restored.prompt("new").result()
    assert restored.session.run.run_id != agent.session.run.run_id
    assert restored.cumulative_usage().total_tokens == 48
    await restored.aclose()


async def test_rollback_after_restart_preserves_external_edits(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"original\r\n")
    second = ToolCallContent("second", "write", {"path": "other.txt", "content": "other"})
    agent = make_agent(tmp_path, FauxProvider([request(WRITE, second), DONE]))
    anchor = agent.session.append_message(UserMessage("baseline"))
    await agent.prompt("work").result()
    await agent.aclose()
    restored = make_agent(tmp_path, FauxProvider([]))
    target.write_text("user edit")
    with pytest.raises(ValueError, match="Refusing rollback"):
        restored.rollback(anchor.id)
    assert target.read_text() == "user edit" and (tmp_path / "other.txt").is_file()
    target.write_text("saved")
    restored.rollback(anchor.id)
    assert target.read_bytes() == b"original\r\n" and not (tmp_path / "other.txt").exists()
    reopened = make_agent(tmp_path, FauxProvider([]))
    assert reopened.session.leaf_id == anchor.id and not reopened.session.snapshots
    await restored.aclose()
    await reopened.aclose()


async def test_interrupted_child_keeps_role_progress_and_usage(tmp_path: Path) -> None:
    read = ToolCallContent("read1", "read", {"path": "input.txt"})
    (tmp_path / "input.txt").write_text("use this finding")
    parent = make_agent(tmp_path, FauxProvider([request(read)]))
    parent.session.append_message(UserMessage("inspect"))
    first = await SubagentOrchestrator(parent, role_registry=coding_role_registry()).run_task(
        SubagentTaskSpec("explorer", "inspect input")
    )
    assert first.status == "error" and first.total_tokens == 30
    await parent.aclose()
    provider = FauxProvider([DONE])
    restored = make_agent(tmp_path, provider)
    orchestrator = SubagentOrchestrator(restored, role_registry=coding_role_registry())
    with pytest.raises(ValueError, match="non-resumable"):
        await orchestrator.run_task(SubagentTaskSpec("coder", "change", resume_id=first.run_id))
    result = await orchestrator.run_task(SubagentTaskSpec("explorer", "continue", resume_id=first.run_id))
    assert result.status == "completed" and len(orchestrator.records) == 1
    assert any("use this finding" in msg.text for msg in provider.requests[0].messages)
    assert restored.cumulative_usage(include_subagents=True).total_tokens == 37
    with pytest.raises(ValueError, match="non-resumable"):
        await orchestrator.run_task(SubagentTaskSpec("explorer", "again", resume_id=first.run_id))
    await restored.aclose()


async def test_interrupted_child_accounting_reconciles_from_child_log(tmp_path: Path) -> None:
    parent = make_agent(tmp_path, FauxProvider([]), budget_config=BudgetConfig(max_total_tokens=5))
    await parent.prompt("inspect").result()
    parent.session.save_child("sub_12345678", anchor=parent.session.leaf_id, task="inspect", role="explorer", status="running")
    await parent.aclose()
    child_path = tmp_path / "session.children" / "sub_12345678.jsonl"
    child = SessionManager.create(str(tmp_path), child_path)
    registry = ProviderRegistry()
    registry.register("faux", FauxProvider([DONE]))
    isolated = AgentSession(session=child, model=MODEL, registry=registry)
    await isolated.prompt("inspect").result()
    await isolated.aclose()
    restored = make_agent(tmp_path, FauxProvider([]))
    info = restored.recovery_info()
    assert info and info["tokens"] == 7 and info["children"]["sub_12345678"]["status"] == "completed"
    with pytest.raises(ValueError, match="7 tokens"):
        restored.resume()
    await restored.aclose()


async def test_external_changes_require_review_before_a_new_write(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, FauxProvider([request(WRITE)]))
    await agent.prompt("save").result()
    await agent.aclose()
    (tmp_path / "result.txt").write_text("manually updated")
    provider = FauxProvider([request(WRITE), DONE])
    restored = make_agent(tmp_path, provider, policy_guard=WorkspacePolicyGuard(tmp_path))
    await restored.resume().result()
    result = provider.requests[-1].messages[-1]
    assert isinstance(result, ToolResultMessage) and result.details["requires_approval"]
    assert (tmp_path / "result.txt").read_text() == "manually updated"
    await restored.aclose()


async def test_branch_round_trip_restores_plan_and_paused_task(tmp_path: Path) -> None:
    plan = PlanTracker()
    update = ToolCallContent("p1", "update_plan", {"goal": "goal", "steps": [{"title": "test", "status": "blocked"}]})
    agent = make_agent(tmp_path, FauxProvider([request(update)]), plan_tracker=plan,
                       tools=create_default_tools(tmp_path, plan_tracker=plan))
    anchor = agent.session.append_message(UserMessage("start"))
    await agent.prompt("plan").result()
    leaf = agent.session.leaf_id
    assert leaf and agent.recovery_info()
    await agent.switch_branch(anchor.id, summarize=False)
    assert not plan.steps and not agent.recovery_info()
    await agent.aclose()
    restored_plan = PlanTracker()
    restored = make_agent(tmp_path, FauxProvider([DONE]), plan_tracker=restored_plan)
    await restored.switch_branch(leaf, summarize=False)
    info = restored.recovery_info()
    assert info and info["goal"] == "plan" and info["tokens"] == 30
    assert restored_plan.goal == "goal" and restored_plan.steps[0].status == "blocked"
    await restored.resume().result()
    await restored.aclose()


if __name__ == "__main__":
    asyncio.run(crash_after_write(Path(sys.argv[1])))
