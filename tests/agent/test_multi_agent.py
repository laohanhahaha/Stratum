"""Unit & integration tests for context-isolated multi-agent orchestration."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from stratum.agent import (
    DELEGATION_TOOL_NAMES,
    AgentSession,
    BaseHarnessHook,
    BeforeToolCallResult,
    SubagentOrchestrator,
    SubagentTaskSpec,
    default_scout_model_for,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    UserMessage,
    compute_usage,
    resolve_model,
)
from stratum.policy import WorkspacePolicyGuard
from stratum.profiles.coding_roles import coding_role_registry
from stratum.recovery import CheckpointManager
from stratum.session import SessionManager
from stratum.tools import attach_multi_agent, create_default_tools

TEST_MODEL = ModelSpec(
    provider="faux",
    model_id="multi-test",
    api="faux",
    context_window=64_000,
    max_output_tokens=4_096,
)


def _make_parent_agent(
    tmp_path: Path,
    handler,
) -> tuple[AgentSession, CheckpointManager]:
    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=handler))
    ckpt = CheckpointManager(tmp_path)
    guard = WorkspacePolicyGuard(tmp_path)
    tools = create_default_tools(tmp_path, include_semantic=True, enable_diagnostics=False)
    agent = AgentSession(
        model=TEST_MODEL,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=tools,
        registry=reg,
        policy_guard=guard,
        checkpoint_manager=ckpt,
    )
    return agent, ckpt


@pytest.mark.asyncio
async def test_subagent_least_privilege_and_recursion_guard(tmp_path: Path) -> None:
    observed_tool_names: dict[str, set[str]] = {}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        names = {t.name for t in req.tools}
        if "Explorer subagent" in sys_text:
            observed_tool_names["explorer"] = names
        elif "Reviewer & Verifier subagent" in sys_text:
            observed_tool_names["reviewer"] = names
        elif "Coder subagent" in sys_text:
            observed_tool_names["coder"] = names
        return AssistantMessage(
            content=(TextContent(text="Done inspecting."),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=compute_usage(input_tokens=100, output_tokens=20),
            stop_reason="stop",
        )

    parent, _ = _make_parent_agent(tmp_path, _handler)
    orch = attach_multi_agent(parent)

    # Parent has delegation tools and explicit delegation guidance in Zone A static prompt
    parent_names = {t.name for t in parent.tools}
    assert DELEGATION_TOOL_NAMES.issubset(parent_names)
    assert "Multi-Agent Delegation Policy" in parent.static_system_prompt
    assert "delegate_parallel" in parent.system_blocks[0].text

    # Run all three roles
    await orch.run_task(SubagentTaskSpec(role="explorer", task="Scout files"))
    await orch.run_task(SubagentTaskSpec(role="reviewer", task="Verify code"))
    await orch.run_task(SubagentTaskSpec(role="coder", task="Edit code"))

    # Explorer is strictly read-only and has no delegation tools
    assert "read" in observed_tool_names["explorer"]
    assert "write" not in observed_tool_names["explorer"]
    assert "edit" not in observed_tool_names["explorer"]
    assert "bash" not in observed_tool_names["explorer"]
    assert observed_tool_names["explorer"].isdisjoint(DELEGATION_TOOL_NAMES)

    # Reviewer has bash + read-only, no write/edit, no delegation
    assert "bash" in observed_tool_names["reviewer"]
    assert "write" not in observed_tool_names["reviewer"]
    assert "edit" not in observed_tool_names["reviewer"]
    assert observed_tool_names["reviewer"].isdisjoint(DELEGATION_TOOL_NAMES)

    # Coder has write/edit/bash, still NO delegation tools (recursion depth capped at 1)
    assert {"write", "edit", "bash"}.issubset(observed_tool_names["coder"])
    assert observed_tool_names["coder"].isdisjoint(DELEGATION_TOOL_NAMES)


@pytest.mark.asyncio
async def test_parallel_fanout_context_isolation_and_events(tmp_path: Path) -> None:
    (tmp_path / "noisy.txt").write_text("NOISE_LINE\n" * 200, encoding="utf-8")

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last_msg = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=150, output_tokens=30)

        # Subagent: reads noisy file inside isolated session, returns compact summary
        if "Explorer subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(ToolCallContent(id="sub_read_1", name="read", arguments={"path": "noisy.txt"}),),
                    provider="faux",
                    model="multi-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="Explorer concise brief: noisy.txt has 200 lines."),),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if "Reviewer & Verifier subagent" in sys_text:
            return AssistantMessage(
                content=(TextContent(text="Reviewer brief: no issues found."),),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        # Coordinator calls delegate_parallel on turn 1, summarizes on turn 2
        if isinstance(last_msg, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="coord_par_1",
                        name="delegate_parallel",
                        arguments={
                            "tasks": [
                                {"role": "explorer", "task": "Inspect noisy.txt"},
                                {"role": "reviewer", "task": "Review workspace"},
                            ]
                        },
                    ),
                ),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Coordinator final answer synthesized from 2 subagents."),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    events: list[dict[str, object]] = []
    parent, _ = _make_parent_agent(tmp_path, _handler)
    orch = attach_multi_agent(parent, max_concurrency=2, event_sink=lambda ev: events.append(ev))

    stream = parent.prompt("Audit the workspace using parallel subagents")
    await stream.result()

    # 2 subagent runs recorded in order
    assert len(orch.records) == 2
    assert {r.role for r in orch.records} == {"explorer", "reviewer"}
    assert all(r.status == "completed" for r in orch.records)

    # Lifecycle events streamed for both subagents
    ev_types = [str(e["type"]) for e in events]
    assert ev_types.count("subagent_start") == 2
    assert ev_types.count("subagent_end") == 2
    assert "subagent_tool" in ev_types

    # Context isolation: raw NOISE_LINE content stayed inside explorer's ephemeral session,
    # never leaked into Coordinator's active messages
    parent_all_text = "\n".join(m.text for m in parent.active_messages)
    assert "NOISE_LINE" not in parent_all_text
    assert "Explorer concise brief" in parent_all_text
    assert "Reviewer brief" in parent_all_text


@pytest.mark.asyncio
async def test_coder_subagent_edits_roll_back_atomically_via_parent(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last_msg = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=100, output_tokens=20)

        if "Coder subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        ToolCallContent(
                            id="coder_edit_1",
                            name="edit",
                            arguments={"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 99"},
                        ),
                    ),
                    provider="faux",
                    model="multi-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="Updated VALUE to 99 in app.py."),),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if isinstance(last_msg, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="coord_del_1",
                        name="delegate_task",
                        arguments={"role": "coder", "task": "Change VALUE to 99 in app.py"},
                    ),
                ),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Delegated edit complete."),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    parent, _ = _make_parent_agent(tmp_path, _handler)
    attach_multi_agent(parent)

    # Seed initial entry so we have a rollback target before the delegated edit
    seed = parent.session.append_message(UserMessage(content="initial checkpoint"))
    stream = parent.prompt("Delegate edit to coder subagent")
    await stream.result()

    assert target.read_text(encoding="utf-8") == "VALUE = 99\n"

    # Parent rollback reverts the file edited by the child coder subagent
    rb = parent.rollback(seed.id)
    assert "app.py" in rb.restored_files
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"


@pytest.mark.asyncio
async def test_subagent_respects_shared_cancel_event(tmp_path: Path) -> None:
    def _handler(_req: LLMRequest, _idx: int) -> AssistantMessage:
        return AssistantMessage(
            content=(TextContent(text="should not run"),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=compute_usage(input_tokens=10, output_tokens=5),
            stop_reason="stop",
        )

    parent, _ = _make_parent_agent(tmp_path, _handler)
    orch = SubagentOrchestrator(parent, role_registry=coding_role_registry())
    cancel = asyncio.Event()
    cancel.set()

    rec = await orch.run_task(SubagentTaskSpec(role="explorer", task="Scout"), cancel_event=cancel)
    assert rec.status == "cancelled"
    assert rec.turns == 0


@pytest.mark.asyncio
async def test_heterogeneous_model_routing_and_role_overrides(tmp_path: Path) -> None:
    sonnet = resolve_model("anthropic/claude-sonnet-4-5")
    haiku = resolve_model("anthropic/claude-haiku-4-5")
    assert default_scout_model_for(sonnet).key == haiku.key

    seen_models: dict[str, str] = {}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        if "Explorer subagent" in sys_text:
            seen_models["explorer"] = req.model.key
        elif "Reviewer & Verifier subagent" in sys_text:
            seen_models["reviewer"] = req.model.key
        elif "Coder subagent" in sys_text:
            seen_models["coder"] = req.model.key
        return AssistantMessage(
            content=(TextContent(text=f"Handled by {req.model.key}"),),
            provider=req.model.provider,
            model=req.model.model_id,
            api=req.model.api,
            usage=compute_usage(input_tokens=1000, output_tokens=100, cost_spec=req.model.cost),
            stop_reason="stop",
        )

    cheap_faux = ModelSpec(
        provider="faux",
        model_id="cheap-scout",
        api="faux",
        context_window=64_000,
        max_output_tokens=4_096,
        cost=ModelCost(input=0.4, output=1.6),
    )
    strong_faux = ModelSpec(
        provider="faux",
        model_id="strong-coord",
        api="faux",
        context_window=64_000,
        max_output_tokens=4_096,
        cost=ModelCost(input=3.0, output=15.0),
    )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    parent = AgentSession(
        model=strong_faux,
        session=SessionManager.in_memory(cwd=str(tmp_path)),
        tools=create_default_tools(tmp_path, include_semantic=False, enable_diagnostics=False),
        registry=reg,
    )
    orch = attach_multi_agent(
        parent,
        role_models={"explorer": cheap_faux, "reviewer": cheap_faux},
        auto_heterogeneous_routing=True,
    )

    rec_exp = await orch.run_task(SubagentTaskSpec(role="explorer", task="Scout"))
    rec_rev = await orch.run_task(SubagentTaskSpec(role="reviewer", task="Review"))
    rec_cod = await orch.run_task(SubagentTaskSpec(role="coder", task="Code"))

    assert seen_models == {
        "explorer": "faux/cheap-scout",
        "reviewer": "faux/cheap-scout",
        "coder": "faux/strong-coord",
    }
    assert rec_exp.model_key == "faux/cheap-scout"
    assert rec_rev.model_key == "faux/cheap-scout"
    assert rec_cod.model_key == "faux/strong-coord"
    assert rec_exp.cost_usd < rec_cod.cost_usd
    assert orch.totals()["by_role"]["explorer"]["models"] == ["faux/cheap-scout"]


@pytest.mark.asyncio
async def test_subagent_budget_exceeded_recovers_partial_findings(tmp_path: Path) -> None:
    (tmp_path / "clues.py").write_text("SECRET_BUG_MARKER = 42\n", encoding="utf-8")

    def _always_tool_handler(_req: LLMRequest, idx: int) -> AssistantMessage:
        # Always issues tool calls without producing a final text summary -> hits max_turns=1
        return AssistantMessage(
            content=(ToolCallContent(id=f"tc_{idx}", name="read", arguments={"path": "clues.py"}),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=compute_usage(input_tokens=100, output_tokens=20),
            stop_reason="tool_use",
        )

    parent, _ = _make_parent_agent(tmp_path, _always_tool_handler)
    orch = SubagentOrchestrator(parent, role_registry=coding_role_registry())

    rec = await orch.run_task(SubagentTaskSpec(role="explorer", task="Find the marker", max_turns=1))
    assert rec.status == "budget_exceeded"
    assert rec.partial_fallback_used is True
    assert "[PARTIAL FALLBACK:" in rec.summary
    assert "clues.py" in rec.summary
    assert "SECRET_BUG_MARKER" in rec.summary


@pytest.mark.asyncio
async def test_subagent_budget_exceeded_recovers_findings_even_with_pre_tool_chatter(tmp_path: Path) -> None:
    (tmp_path / "clues.py").write_text("SECRET_BUG_MARKER = 99\n", encoding="utf-8")

    def _chatty_tool_handler(_req: LLMRequest, idx: int) -> AssistantMessage:
        # Emits pre-tool text alongside the tool call (common in reasoning models) before hitting max_turns=1
        return AssistantMessage(
            content=(
                TextContent(text="I will read clues.py first to inspect the marker."),
                ToolCallContent(id=f"tc_{idx}", name="read", arguments={"path": "clues.py"}),
            ),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=compute_usage(input_tokens=100, output_tokens=20),
            stop_reason="tool_use",
        )

    parent, _ = _make_parent_agent(tmp_path, _chatty_tool_handler)
    orch = SubagentOrchestrator(parent, role_registry=coding_role_registry())

    rec = await orch.run_task(SubagentTaskSpec(role="explorer", task="Find the marker", max_turns=1))
    assert rec.status == "budget_exceeded"
    assert rec.partial_fallback_used is True
    assert "[PARTIAL FALLBACK:" in rec.summary
    assert "SECRET_BUG_MARKER = 99" in rec.summary
    assert "Last assistant note:" in rec.summary


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["parent", "child"])
@pytest.mark.parametrize("mode", ["late_veto", "prepare_failure", "write_success"])
async def test_parent_and_child_share_identical_write_lifecycle_ordering(
    tmp_path: Path,
    target: str,
    mode: str,
) -> None:
    """Both parent and mutating child agents run before_tool -> on_tool_allowed (with undo) -> execute."""
    file_path = tmp_path / "target.py"
    file_path.write_text("VALUE = 1\n", encoding="utf-8")

    class LateGateHook(BaseHarnessHook):
        name = "late_gate"
        priority = 200  # Deliberately runs after PolicyHook (10) and CheckpointHook (30)

        async def before_tool(
            self,
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
        ) -> BeforeToolCallResult | None:
            if mode == "late_veto" and tool_call.name == "edit":
                return BeforeToolCallResult.deny("Late gate rejected edit")
            return None

        async def on_tool_allowed(
            self,
            assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
        ) -> None:
            if mode == "prepare_failure" and tool_call.name == "edit":
                raise RuntimeError("Preparation step failed after checkpoint")
            return None

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last_msg = req.messages[-1] if req.messages else None
        usage = compute_usage(input_tokens=60, output_tokens=15)

        if "Coder subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        ToolCallContent(
                            id="child_edit",
                            name="edit",
                            arguments={"path": "target.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"},
                        ),
                    ),
                    provider="faux",
                    model="multi-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="Child finished."),),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if target == "parent":
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        ToolCallContent(
                            id="parent_edit",
                            name="edit",
                            arguments={"path": "target.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"},
                        ),
                    ),
                    provider="faux",
                    model="multi-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="Parent finished."),),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if isinstance(last_msg, UserMessage):
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="delegate_coder",
                        name="delegate_task",
                        arguments={"role": "coder", "task": "Change VALUE to 2 in target.py"},
                    ),
                ),
                provider="faux",
                model="multi-test",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Coordinator finished."),),
            provider="faux",
            model="multi-test",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    parent, ckpt = _make_parent_agent(tmp_path, _handler)
    baseline = parent.session.append_message(UserMessage(content="baseline anchor"))
    if target == "parent" and mode in ("late_veto", "prepare_failure"):
        parent.add_hook(LateGateHook())
    if target == "child":
        attach_multi_agent(
            parent,
            child_hooks_factory=(
                lambda spec: [LateGateHook()]
                if (spec.can_mutate_workspace and mode in ("late_veto", "prepare_failure"))
                else []
            ),
        )

    await parent.prompt("Update target.py").result()

    if mode in ("late_veto", "prepare_failure"):
        assert file_path.read_text(encoding="utf-8") == "VALUE = 1\n"
        assert len(ckpt.records) == 0
    else:
        assert file_path.read_text(encoding="utf-8") == "VALUE = 2\n"
        assert len(ckpt.records) == 1
        rb = parent.rollback(baseline.id)
        assert "target.py" in rb.restored_files
        assert file_path.read_text(encoding="utf-8") == "VALUE = 1\n"
