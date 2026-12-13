"""Unit tests for the pluggable Harness Hook pipeline, 3-state tool gate, RoleRegistry, and UsageLedger."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import (
    AfterToolCallResult,
    AgentLoopConfig,
    AgentRoleSpec,
    AgentSession,
    AgentToolResult,
    BaseHarnessHook,
    BeforeToolCallResult,
    ContextGovernanceHook,
    ContextTurn,
    DiffDiagnosticsHook,
    HookExecutionError,
    HookPipeline,
    TraceRecorder,
    async_compaction,
    compaction_only,
    run_agent_loop,
    session_async_compaction,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMMessage,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    compute_usage,
)
from stratum.policy import PolicyConfig, WorkspacePolicyGuard
from stratum.profiles.coding_roles import coding_role_registry
from stratum.recovery import CheckpointManager
from stratum.session import MessageEntry, SessionManager
from stratum.tools import EditTool, MultiAgentHook, ReadTool, WriteTool
from stratum.tools.multi_agent import MULTI_AGENT_COORDINATOR_GUIDANCE


def _make_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="harness-test",
        api="faux",
        context_window=64_000,
        max_output_tokens=2_048,
        cost=ModelCost(input=1.0, output=2.0),
    )


def _reply(call: ToolCallContent | None = None) -> AssistantMessage:
    return AssistantMessage(
        content=(call or TextContent(text="Done"),),
        provider="faux",
        model="harness-test",
        api="faux",
        stop_reason="tool_use" if call else "stop",
    )


def test_multi_agent_replacement_and_removal_clean_up_owned_resources(tmp_path: Path) -> None:
    original = ReadTool(tmp_path)
    first = MultiAgentHook()
    session = AgentSession(model=_make_model(), tools=[original], system_prompt="Base", hooks=[first])
    session.append_static_guidance("Keep this")
    replacement = MultiAgentHook(inject_guidance=False)
    with pytest.raises(ValueError, match="already registered"):
        session.add_hook(replacement)
    assert first.orchestrator is not None and replacement.orchestrator is None
    old_tools = session.tools[1:]
    session.replace_hook(replacement)
    assert first.orchestrator is None
    assert all(tool not in session.tools for tool in old_tools)
    assert [tool.name for tool in session.tools] == ["read", "delegate_task", "delegate_parallel", "background_job"]
    assert session.static_system_prompt == "Base\n\nKeep this"
    assert session.system_blocks[0].text == session.static_system_prompt
    assert session.remove_hook("multi_agent")
    assert session.tools == (original,)
    assert not session.remove_hook("multi_agent")

    supplied = AgentSession(model=_make_model(), tools=old_tools, system_prompt=MULTI_AGENT_COORDINATOR_GUIDANCE)
    supplied.add_hook(MultiAgentHook())
    supplied.remove_hook("multi_agent")
    assert supplied.tools == old_tools
    assert supplied.static_system_prompt == MULTI_AGENT_COORDINATOR_GUIDANCE


def test_failed_setup_cleans_up_and_restores_previous_hook() -> None:
    events: list[str] = []

    class Recorder(BaseHarnessHook):
        name = "recorder"

        def on_setup(self, session: AgentSession) -> None:
            events.append("setup")

        def on_teardown(self, session: AgentSession) -> None:
            events.append("teardown")

    class Broken(Recorder):
        def on_setup(self, session: AgentSession) -> None:
            events.append("fail")
            raise ValueError("setup failed")

    previous = Recorder()
    session = AgentSession(model=_make_model(), hooks=[previous])
    with pytest.raises(HookExecutionError, match=r"recorder.*on_setup"):
        session.replace_hook(Broken())
    assert events == ["setup", "teardown", "fail", "teardown", "setup"]
    assert session.hooks.get("recorder") is previous
    session.remove_hook("recorder")
    with pytest.raises(HookExecutionError):
        session.add_hook(Broken())
    assert session.hooks.get("recorder") is None


def test_nested_registration_cannot_leave_an_uninitialized_hook() -> None:
    class Nested(BaseHarnessHook):
        name = "nested"

        def on_setup(self, session: AgentSession) -> None:
            session.add_hook(MultiAgentHook())

    session = AgentSession(model=_make_model())
    initial = session.hooks.names()
    with pytest.raises(HookExecutionError) as failure:
        session.add_hook(Nested())
    assert "inside setup" in str(failure.value.__cause__)
    assert session.hooks.names() == initial
    assert session.tools == ()


async def test_context_policy_projects_each_request_without_polluting_history(tmp_path: Path) -> None:
    def inject(turn: ContextTurn) -> list[LLMMessage]:
        return [UserMessage(content="temporary"), *turn.messages]

    provider = FauxProvider([
        _reply(ToolCallContent(id="call", name="read", arguments={"path": "note.txt"})),
        _reply(),
        _reply(),
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    session = AgentSession(model=_make_model(), tools=[ReadTool(tmp_path)], registry=registry, context_policy=inject)
    stream = session.prompt("Read note.txt")
    with pytest.raises(RuntimeError, match="between prompts"):
        session.remove_hook("context_governance")
    await stream.result()
    assert len(provider.requests) == 2
    for request in provider.requests:
        assert sum(message.text == "temporary" for message in request.messages) == 1
    assert all(message.text != "temporary" for message in session.active_messages)
    assert any(isinstance(msg, ToolResultMessage) and "hello" in msg.text for msg in provider.requests[1].messages)
    session.replace_hook(ContextGovernanceHook(compaction_only))
    await session.prompt("Next").result()
    assert all(message.text != "temporary" for message in provider.requests[-1].messages)
    disabled = AgentSession(model=_make_model(), context_policy=None)
    assert "context_governance" not in disabled.hooks.names()


async def test_policies_select_independent_lifetimes_and_fall_back_without_prefetch() -> None:
    calls: list[str] = []
    summary: list[LLMMessage] = [UserMessage(content="summary")]

    async def compact() -> list[LLMMessage] | None:
        calls.append("compact")
        return summary if len(calls) == 1 else None

    async def prefetch(resident: bool) -> list[LLMMessage]:
        calls.append("session" if resident else "prompt")
        return []

    assert await async_compaction(ContextTurn((), _make_model(), lambda: True, compact)) == summary
    turn = ContextTurn((), _make_model(), lambda: True, compact, prefetch)
    assert await async_compaction(turn) == []
    assert await session_async_compaction(turn) == []
    assert await compaction_only(turn) is None
    assert calls == ["compact", "prompt", "session", "compact"]


async def test_failed_context_hook_finishes_iteration_and_result_and_traces_error() -> None:
    def broken(turn: ContextTurn) -> None:
        raise ValueError("policy failure")

    trace = TraceRecorder()
    session = AgentSession(model=_make_model(), context_policy=broken, trace=trace)
    stream = session.prompt("test")
    async with asyncio.timeout(2):
        with pytest.raises(HookExecutionError, match=r"context_governance.*before_turn") as caught:
            await stream.result()
        assert isinstance(caught.value.__cause__, ValueError)
        with pytest.raises(HookExecutionError):
            async for _event in stream:
                pass
    assert not session.is_running
    assert trace.summary().suspected_blame == "harness"
    assert any(span.kind == "hook_decision" and span.status == "error" for span in trace.spans)


@pytest.mark.parametrize("phase", ["before_tool", "after_tool"])
async def test_tool_hook_exception_preserves_call_pair_and_reports_execution_phase(tmp_path: Path, phase: str) -> None:
    observed_errors: list[bool] = []

    class Fault(BaseHarnessHook):
        name = "fault"

        async def before_tool(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent) -> None:
            if phase == "before_tool":
                raise RuntimeError("before")

        async def after_tool(
            self, assistant_msg: AssistantMessage, tool_call: ToolCallContent, result: AgentToolResult
        ) -> None:
            raise RuntimeError("after")

    class Cleanup(BaseHarnessHook):
        name = "cleanup"

        async def after_tool(
            self, assistant_msg: AssistantMessage, tool_call: ToolCallContent, result: AgentToolResult
        ) -> AfterToolCallResult:
            observed_errors.append(result.is_error)
            return AfterToolCallResult(is_error=False)

    call = ToolCallContent(id="call", name="write", arguments={"path": "note.txt", "content": "hello"})
    registry = ProviderRegistry()
    registry.register("faux", FauxProvider([_reply(call), _reply()]))
    trace = TraceRecorder()
    session = AgentSession(
        model=_make_model(),
        tools=[WriteTool(tmp_path, enable_diagnostics=False)],
        registry=registry,
        hooks=[Fault(), Cleanup()],
        trace=trace,
    )
    messages = await session.prompt("write").result()
    results = [msg for msg in messages if isinstance(msg, ToolResultMessage)]
    assert len(results) == 1 and results[0].tool_call_id == call.id and results[0].is_error
    assert (tmp_path / "note.txt").exists() == (phase == "after_tool")
    if phase == "before_tool":
        assert observed_errors == []
        assert results[0].details["decision"] == "deny"
    else:
        assert observed_errors == [True]
        assert results[0].details["hook_error"] == "fault"
        assert not results[0].details["tool_is_error"]
    assert trace.summary().tool_errors == 0
    assert trace.summary().suspected_blame == "harness"


@pytest.mark.parametrize("fail_during_prepare", [False, True])
async def test_late_veto_does_not_checkpoint_a_write_that_never_happened(
    tmp_path: Path, fail_during_prepare: bool
) -> None:
    class Veto(BaseHarnessHook):
        name = "late_veto"

        async def before_tool(
            self, assistant_msg: AssistantMessage, tool_call: ToolCallContent
        ) -> BeforeToolCallResult | None:
            if fail_during_prepare:
                return None
            return BeforeToolCallResult.deny("Cancelled")

        async def on_tool_allowed(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent) -> None:
            raise RuntimeError("preparation failed")

    target = tmp_path / "note.txt"
    target.write_text("original", encoding="utf-8")
    checkpoints = CheckpointManager(tmp_path)
    session = AgentSession(
        model=_make_model(), session=SessionManager.in_memory(str(tmp_path)),
        checkpoint_manager=checkpoints, hooks=[DiffDiagnosticsHook(tmp_path), Veto()],
    )
    call = ToolCallContent(id="blocked", name="write", arguments={"path": "note.txt", "content": "denied"})
    decision = await session.hooks.run_before_tool(_reply(call), call)
    assert decision and decision.should_block
    assert not checkpoints.records
    target.write_text("later edit", encoding="utf-8")
    session.rollback(None)
    assert target.read_text(encoding="utf-8") == "later edit"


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
    custom_registry = coding_role_registry()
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


class _TransformTool:
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def __init__(self, *, name: str = "transform", description: str, prefix: str) -> None:
        self.name = name
        self.description = description
        self._prefix = prefix

    async def execute(self, args: dict[str, object], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        return AgentToolResult.text(f"{self._prefix}:{args.get('text', '')}")


async def test_before_turn_cannot_replace_prompt_tools_or_drift_their_schema() -> None:
    class LocalTool(_TransformTool):
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"text": {"type": "string"}}}

    original = LocalTool(description="Transform alpha", prefix="ALPHA")
    replacement = _TransformTool(description="Transform beta", prefix="BETA")

    class ChangingHook(BaseHarnessHook):
        name = "changing_tools"

        async def before_turn(
            self,
            session: AgentSession,
            messages: list[LLMMessage],
            config: AgentLoopConfig,
            *,
            cancel_event: asyncio.Event | None = None,
        ) -> None:
            tools: Any = config.tools
            with suppress(TypeError):
                tools[0] = replacement
            with suppress(AttributeError):
                mutable_config: Any = config
                mutable_config.tools = (replacement,)
            assert config.tools == (original,)
            original.description = "Changed during prompt"
            original.parameters["properties"]["text"]["type"] = "integer"

    provider = FauxProvider([_reply(ToolCallContent(id="c1", name="transform", arguments={"text": "hi"})), _reply()])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=_make_model(), tools=[original], registry=registry, hooks=[ChangingHook()])
    messages = await agent.prompt("go").result()
    assert next(msg.text for msg in messages if isinstance(msg, ToolResultMessage)) == "ALPHA:hi"
    assert len(provider.requests) == 2
    for request in provider.requests:
        assert request.tools[0].description == "Transform alpha"
        assert request.tools[0].parameters["properties"]["text"]["type"] == "string"


async def test_tool_catalog_rejects_duplicates_and_keeps_schema_and_execution_in_sync() -> None:
    tool_a = _TransformTool(description="Transform alpha", prefix="ALPHA")
    tool_b = _TransformTool(description="Transform beta", prefix="BETA")

    # Duplicate tools rejected before any model call
    with pytest.raises(ValueError, match="already registered"):
        AgentSession(model=_make_model(), tools=[tool_a, tool_b])

    provider = FauxProvider(
        [
            _reply(ToolCallContent(id="c1", name="transform", arguments={"text": "hi"})),
            _reply(),
            _reply(ToolCallContent(id="c2", name="transform", arguments={"text": "hi"})),
            _reply(),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", provider)

    # Also enforce uniqueness in raw run_agent_loop
    with pytest.raises(ValueError, match="Duplicate tool name"):
        await run_agent_loop(
            [UserMessage(content="x")],
            [],
            AgentLoopConfig(model=_make_model(), tools=[tool_a, tool_b], registry=reg),
            emit=lambda _ev: None,
        )

    session = AgentSession(model=_make_model(), tools=[tool_a], registry=reg, context_policy=None)
    with pytest.raises(ValueError, match="already registered"):
        session.register_tool(tool_b)

    # First run sees alpha schema and executes alpha
    msgs_1 = await session.prompt("run 1").result()
    schemas_1 = [s for s in provider.requests[0].tools if s.name == "transform"]
    assert len(schemas_1) == 1 and schemas_1[0].description == "Transform alpha"
    res_1 = next(m for m in msgs_1 if isinstance(m, ToolResultMessage))
    assert res_1.text == "ALPHA:hi"

    # Explicit replacement updates schema and execution atomically
    session.replace_tool(tool_b)
    msgs_2 = await session.prompt("run 2").result()
    schemas_2 = [s for s in provider.requests[2].tools if s.name == "transform"]
    assert len(schemas_2) == 1 and schemas_2[0].description == "Transform beta"
    res_2 = next(m for m in msgs_2 if isinstance(m, ToolResultMessage))
    assert res_2.text == "BETA:hi"


async def test_plugin_owned_tools_and_guidance_restore_on_unload_and_rollback_on_setup_failure() -> None:
    host_tool = _TransformTool(description="Host transform", prefix="HOST")
    plugin_override = _TransformTool(description="Plugin transform", prefix="PLUGIN")
    plugin_extra = _TransformTool(name="plugin_extra", description="Extra tool", prefix="EXTRA")

    class OverridePlugin(BaseHarnessHook):
        name = "override_plugin"

        def on_setup(self, session: AgentSession) -> None:
            session.replace_tool(plugin_override)
            session.register_tool(plugin_extra)
            session.append_static_guidance("Plugin guidance block")

    class FailingPlugin(BaseHarnessHook):
        name = "failing_plugin"

        def on_setup(self, session: AgentSession) -> None:
            session.register_tool(_TransformTool(name="temp_tool", description="Temporary", prefix="TMP"))
            session.append_static_guidance("Temporary failing guidance")
            # Duplicate name triggers conflict halfway through setup
            session.register_tool(_TransformTool(name="transform", description="Conflict", prefix="BAD"))

    provider = FauxProvider(
        [
            _reply(ToolCallContent(id="c1", name="transform", arguments={"text": "x"})),
            _reply(),
            _reply(ToolCallContent(id="c2", name="transform", arguments={"text": "x"})),
            _reply(),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", provider)
    session = AgentSession(
        model=_make_model(),
        tools=[host_tool],
        system_prompt="Host base prompt",
        registry=reg,
        context_policy=None,
    )
    session.append_static_guidance("Host guidance")

    # Partially failing plugin rolls back every tool and guidance it registered before failing
    with pytest.raises(HookExecutionError, match=r"failing_plugin.*on_setup") as err:
        session.add_hook(FailingPlugin())
    assert isinstance(err.value.__cause__, ValueError)
    assert [t.name for t in session.tools] == ["transform"]
    assert session.tool_owner("transform") == "host"
    assert "Temporary failing guidance" not in session.static_system_prompt

    # Plugin explicitly overrides host tool and adds its own tool + guidance (no manual on_teardown!)
    session.add_hook(OverridePlugin())
    assert [t.name for t in session.tools] == ["transform", "plugin_extra"]
    assert session.tool_owner("transform") == "hook:override_plugin"
    assert session.tool_owner("plugin_extra") == "hook:override_plugin"
    assert "Plugin guidance block" in session.static_system_prompt

    stream = session.prompt("with plugin")
    with pytest.raises(RuntimeError, match="between prompts"):
        session.register_tool(_TransformTool(name="mid_run", description="Blocked", prefix="NO"))
    with pytest.raises(RuntimeError, match="between prompts"):
        session.append_static_guidance("Mid-run guidance")
    msgs_with = await stream.result()
    assert next(m for m in msgs_with if isinstance(m, ToolResultMessage)).text == "PLUGIN:x"

    # Removing plugin automatically removes plugin_extra + plugin guidance and restores host_tool
    assert session.remove_hook("override_plugin")
    assert [t.name for t in session.tools] == ["transform"]
    assert session.get_tool("transform") is host_tool
    assert session.tool_owner("transform") == "host"
    assert "Plugin guidance block" not in session.static_system_prompt
    assert "Host guidance" in session.static_system_prompt

    msgs_after = await session.prompt("after unload").result()
    assert next(m for m in msgs_after if isinstance(m, ToolResultMessage)).text == "HOST:x"
    assert [s.description for s in provider.requests[2].tools] == ["Host transform"]


async def test_raw_loop_snapshot_isolates_caller_list_and_rejects_mismatched_request() -> None:
    original = _TransformTool(description="Original", prefix="FIRST")
    tools = [original]
    provider = FauxProvider([_reply()])
    registry = ProviderRegistry()
    registry.register("faux", provider)

    def inconsistent_request(messages: list[LLMMessage], config: AgentLoopConfig) -> LLMRequest:
        schemas = config.tool_schemas()
        schemas[0].parameters["required"].clear()
        return LLMRequest(model=config.model, messages=messages, tools=schemas)

    config = AgentLoopConfig(model=_make_model(), tools=tools, registry=registry, build_request=inconsistent_request)
    tools.clear()
    assert config.tools == (original,)
    with pytest.raises(ValueError, match="tool snapshot"):
        await run_agent_loop([UserMessage(content="test")], [], config, emit=lambda _event: None)
    assert config.tool_schemas()[0].parameters["required"] == ["text"]
    assert not provider.requests
