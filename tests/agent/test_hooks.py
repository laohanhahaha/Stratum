"""Unit tests for the pluggable Harness Hook pipeline, 3-state tool gate, RoleRegistry, and UsageLedger."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import (
    AgentRoleSpec,
    AgentSession,
    BaseHarnessHook,
    BeforeToolCallResult,
    DiffDiagnosticsHook,
    HookPipeline,
    RoleRegistry,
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
    ToolResultMessage,
    compute_usage,
)
from stratum.policy import PolicyConfig, WorkspacePolicyGuard
from stratum.recovery import CheckpointManager
from stratum.session import MessageEntry, SessionManager
from stratum.tools import EditTool, MultiAgentHook, ReadTool, WriteTool


def _make_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="harness-test",
        api="faux",
        context_window=64_000,
        max_output_tokens=2_048,
        cost=ModelCost(input=1.0, output=2.0),
    )


@pytest.mark.asyncio
async def test_hook_pipeline_priority_and_three_state_approval_gate(tmp_path: Path) -> None:
    order: list[str] = []

    class TraceHook(BaseHarnessHook):
        def __init__(self, name: str, priority: int, *, decision: BeforeToolCallResult | None = None) -> None:
            self.name = name
            self.priority = priority
            self._decision = decision

        async def before_tool(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent) -> BeforeToolCallResult | None:
            order.append(self.name)
            return self._decision

    pipe = HookPipeline(
        [
            TraceHook("late", 50),
            TraceHook("gate", 20, decision=BeforeToolCallResult.require_approval("Needs HITL confirmation")),
            TraceHook("early", 10),
        ]
    )
    assert pipe.names() == ("early", "gate", "late")

    # Verify 3-state approval flows cleanly through AgentSession -> loop.py -> ToolResultMessage.details
    (tmp_path / "demo.py").write_text("x = 1\n", encoding="utf-8")
    call_idx = {"n": 0}

    def _handler(_req: LLMRequest, _i: int) -> AssistantMessage:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return AssistantMessage(
                content=(ToolCallContent(id="tc1", name="bash", arguments={"command": "git push origin main"}),),
                provider="faux",
                model="harness-test",
                api="faux",
                usage=compute_usage(input_tokens=50, output_tokens=10),
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Awaiting approval."),),
            provider="faux",
            model="harness-test",
            api="faux",
            usage=compute_usage(input_tokens=60, output_tokens=10),
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    guard = WorkspacePolicyGuard(
        tmp_path,
        config=PolicyConfig(require_shell_confirmation=True),
        approval_callback=None,  # No handler -> triggers require_approval 3rd state
    )
    session = AgentSession(
        model=_make_model(),
        session=SessionManager.in_memory(str(tmp_path)),
        tools=[ReadTool(tmp_path)],
        registry=reg,
        policy_guard=guard,
    )
    assert "policy" in session.hooks.names()
    assert "context_governance" in session.hooks.names()

    stream = session.prompt("Push changes")
    msgs = await stream.result()
    tool_res = next(m for m in msgs if isinstance(m, ToolResultMessage))
    assert tool_res.is_error is True
    assert tool_res.details["blocked"] is True
    assert tool_res.details["decision"] == "require_approval"
    assert tool_res.details["requires_approval"] is True


@pytest.mark.asyncio
async def test_diff_diagnostics_hook_decoupled_from_edit_tool(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    target.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")

    # EditTool has inline diagnostics disabled; DiffDiagnosticsHook handles verification in after_tool
    edit_tool = EditTool(tmp_path, enable_diagnostics=False)
    step = {"n": 0}

    def _handler(_req: LLMRequest, _i: int) -> AssistantMessage:
        step["n"] += 1
        if step["n"] == 1:
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="e1",
                        name="edit",
                        arguments={
                            "path": "broken.py",
                            "old_text": "    return 1",
                            "new_text": "    return (",
                        },
                    ),
                ),
                provider="faux",
                model="harness-test",
                api="faux",
                usage=compute_usage(input_tokens=40, output_tokens=10),
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Done."),),
            provider="faux",
            model="harness-test",
            api="faux",
            usage=compute_usage(input_tokens=50, output_tokens=10),
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    ckpt = CheckpointManager(tmp_path)
    session = AgentSession(
        model=_make_model(),
        session=SessionManager.in_memory(str(tmp_path)),
        tools=[edit_tool, WriteTool(tmp_path, enable_diagnostics=False)],
        registry=reg,
        checkpoint_manager=ckpt,
        hooks=[DiffDiagnosticsHook(tmp_path)],
    )

    stream = session.prompt("Break syntax")
    msgs = await stream.result()
    tool_res = next(m for m in msgs if isinstance(m, ToolResultMessage))
    assert tool_res.details["diagnostics_checked"] is True
    assert tool_res.details["diagnostics_count"] >= 1
    assert "<diagnostics>" in tool_res.text

    # CheckpointHook also captured pre-edit snapshot anchored to the session branch
    first_user_id = next(
        e.id for e in session.session.get_branch() if isinstance(e, MessageEntry) and e.message.role == "user"
    )
    rb = session.rollback(first_user_id)
    assert "broken.py" in rb.restored_files
    assert target.read_text(encoding="utf-8") == "def ok() -> int:\n    return 1\n"


@pytest.mark.asyncio
async def test_declarative_role_registry_and_shared_usage_ledger(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("API_KEY = 'demo'\n", encoding="utf-8")
    custom_registry = RoleRegistry.default()
    custom_registry.register(
        AgentRoleSpec(
            role="security_auditor",
            description="Audits workspace files for hardcoded credentials.",
            system_prompt="You are a read-only Security Auditor subagent.",
            allowed_tools=frozenset({"read"}),
            default_max_turns=3,
            can_mutate_workspace=False,
        )
    )
    assert "security_auditor" in custom_registry
    assert "security_auditor (read-only)" in custom_registry.render_directory()

    seen_roles: list[str] = []

    def _handler(req: LLMRequest, _i: int) -> AssistantMessage:
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        if "Security Auditor" in sys_text:
            seen_roles.append("security_auditor")
            return AssistantMessage(
                content=(TextContent(text="Found 1 hardcoded secret in app.py:1."),),
                provider="faux",
                model="harness-test",
                api="faux",
                usage=compute_usage(input_tokens=200, output_tokens=40, cost_spec=_make_model().cost),
                stop_reason="stop",
            )
        if not seen_roles:
            return AssistantMessage(
                content=(
                    ToolCallContent(
                        id="d1",
                        name="delegate_task",
                        arguments={"role": "security_auditor", "task": "Audit app.py"},
                    ),
                ),
                provider="faux",
                model="harness-test",
                api="faux",
                usage=compute_usage(input_tokens=100, output_tokens=20, cost_spec=_make_model().cost),
                stop_reason="tool_use",
            )
        return AssistantMessage(
            content=(TextContent(text="Audit complete."),),
            provider="faux",
            model="harness-test",
            api="faux",
            usage=compute_usage(input_tokens=150, output_tokens=20, cost_spec=_make_model().cost),
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))
    ma_hook = MultiAgentHook(role_registry=custom_registry)
    session = AgentSession(
        model=_make_model(),
        session=SessionManager.in_memory(str(tmp_path)),
        tools=[ReadTool(tmp_path)],
        registry=reg,
        hooks=[ma_hook],
    )
    assert "multi_agent" in session.hooks.names()

    stream = session.prompt("Run security audit")
    await stream.result()

    assert seen_roles == ["security_auditor"]
    parent_only = session.cumulative_usage(include_subagents=False)
    combined = session.cumulative_usage(include_subagents=True)
    assert parent_only.input_tokens == 250
    assert combined.input_tokens == 450
    assert combined.cost.total > parent_only.cost.total
    assert "subagent:security_auditor" in session.usage_ledger.by_source()
