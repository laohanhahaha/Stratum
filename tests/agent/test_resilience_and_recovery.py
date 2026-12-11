"""Tests for LLM retry/fallback, BudgetGuard, WorkspacePolicyGuard (HITL), and CheckpointManager rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import (
    AgentLoopConfig,
    AgentSession,
    BudgetConfig,
    BudgetExceededEvent,
    run_agent_loop,
)
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    RetryConfig,
    TextContent,
    ToolCallContent,
    UserMessage,
    compute_usage,
    stream_with_retry,
)
from stratum.policy import ApprovalRequest, WorkspacePolicyGuard
from stratum.recovery import CheckpointManager
from stratum.session import SessionManager
from stratum.tools import create_default_tools


def _model(model_id: str = "primary") -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id=model_id,
        api="faux",
        cost=ModelCost(input=10.0, output=20.0, cache_read=1.0, cache_write=10.0),
    )


@pytest.mark.asyncio
async def test_stream_with_retry_handles_429_fallback_and_stops_on_401() -> None:
    primary = _model("primary")
    backup = _model("backup")
    calls: list[str] = []

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        calls.append(req.model.model_id)
        if req.model.model_id == "primary":
            return AssistantMessage(
                content=(),
                provider="faux",
                model="primary",
                api="faux",
                stop_reason="error",
                error_message="HTTP 429: rate limit exceeded",
            )
        return AssistantMessage(
            content=(TextContent(text="Recovered via backup"),),
            provider="faux",
            model="backup",
            api="faux",
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))

    sleeps: list[float] = []

    async def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    stream = stream_with_retry(
        reg,
        LLMRequest(model=primary, messages=[UserMessage(content="hi")]),
        retry_config=RetryConfig(max_retries=2, base_delay_sec=0.1, jitter_ratio=0.0),
        fallback_models=[backup],
        sleep_fn=_fake_sleep,
    )
    msg = await stream.result()
    assert msg.stop_reason == "stop"
    assert msg.model == "backup"
    assert calls == ["primary", "primary", "primary", "backup"]
    assert len(sleeps) == 2

    # Non-retryable HTTP 401 must fail immediately without retries or fallback
    auth_calls: list[str] = []

    def _auth_err(req: LLMRequest, _idx: int) -> AssistantMessage:
        auth_calls.append(req.model.model_id)
        return AssistantMessage(
            content=(),
            provider="faux",
            model=req.model.model_id,
            api="faux",
            stop_reason="error",
            error_message="HTTP 401: invalid api key",
        )

    reg2 = ProviderRegistry()
    reg2.register("faux", FauxProvider(handler=_auth_err))
    err_stream = stream_with_retry(
        reg2,
        LLMRequest(model=primary, messages=[UserMessage(content="hi")]),
        retry_config=RetryConfig(max_retries=3),
        fallback_models=[backup],
        sleep_fn=_fake_sleep,
    )
    err_msg = await err_stream.result()
    assert err_msg.stop_reason == "error"
    assert auth_calls == ["primary"]


@pytest.mark.asyncio
async def test_stream_with_retry_retries_typed_httpx_network_exceptions() -> None:
    """Empty-message httpx exceptions (e.g. ReadTimeout / ReadError) still carry class names and retry."""
    primary = _model("primary")
    attempts = 0

    def _handler(_req: LLMRequest, _idx: int) -> AssistantMessage:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return AssistantMessage(
                content=(),
                provider="faux",
                model="primary",
                api="faux",
                stop_reason="error",
                error_message="OpenAI completions error: ReadTimeout",
            )
        if attempts == 2:
            return AssistantMessage(
                content=(),
                provider="faux",
                model="primary",
                api="faux",
                stop_reason="error",
                error_message="OpenAI completions error: ReadError",
            )
        return AssistantMessage(
            content=(TextContent(text="Recovered after transient httpx errors"),),
            provider="faux",
            model="primary",
            api="faux",
            stop_reason="stop",
        )

    reg = ProviderRegistry()
    reg.register("faux", FauxProvider(handler=_handler))

    async def _no_sleep(_sec: float) -> None:
        return None

    stream = stream_with_retry(
        reg,
        LLMRequest(model=primary, messages=[UserMessage(content="hi")]),
        retry_config=RetryConfig(max_retries=3, base_delay_sec=0.0, jitter_ratio=0.0),
        sleep_fn=_no_sleep,
    )
    msg = await stream.result()
    assert msg.stop_reason == "stop"
    assert attempts == 3


@pytest.mark.asyncio
async def test_budget_guard_detects_stuck_loop_and_cost_cap(tmp_path: Path) -> None:
    model = _model()

    # 1. Stuck loop: repeating identical failing tool call 3 times
    faux_stuck = FauxProvider(
        handler=lambda _req, i: AssistantMessage(
            content=(ToolCallContent(id=f"c_{i}", name="read", arguments={"path": "nonexistent.py"}),),
            provider="faux",
            model="primary",
            api="faux",
            stop_reason="tool_use",
        )
    )
    reg = ProviderRegistry()
    reg.register("faux", faux_stuck)

    events = []
    cfg = AgentLoopConfig(
        model=model,
        tools=create_default_tools(tmp_path, include_semantic=False),
        registry=reg,
        budget=BudgetConfig(max_turns=20, max_consecutive_identical_errors=3),
    )
    await run_agent_loop([UserMessage(content="Read missing")], [], cfg, events.append)
    budget_events = [e for e in events if isinstance(e, BudgetExceededEvent)]
    assert len(budget_events) == 1
    assert budget_events[0].reason == "stuck_loop"

    # 2. Cost cap: stop after 1 turn exceeds max_cost_usd
    expensive = FauxProvider(
        handler=lambda _req, i: AssistantMessage(
            content=(ToolCallContent(id=f"e_{i}", name="grep", arguments={"pattern": "x"}),),
            provider="faux",
            model="primary",
            api="faux",
            stop_reason="tool_use",
            usage=compute_usage(input_tokens=50_000, output_tokens=1_000, cost_spec=model.cost),
        )
    )
    reg2 = ProviderRegistry()
    reg2.register("faux", expensive)
    events2 = []
    cfg2 = AgentLoopConfig(
        model=model,
        tools=create_default_tools(tmp_path, include_semantic=False),
        registry=reg2,
        budget=BudgetConfig(max_turns=20, max_cost_usd=0.10),
    )
    await run_agent_loop([UserMessage(content="Spend")], [], cfg2, events2.append)
    budget_events2 = [e for e in events2 if isinstance(e, BudgetExceededEvent)]
    assert len(budget_events2) == 1
    assert budget_events2[0].reason == "max_cost_usd"


@pytest.mark.asyncio
async def test_policy_guard_blocks_escape_secrets_and_supports_hitl(tmp_path: Path) -> None:
    approved_requests: list[ApprovalRequest] = []
    allow_flag = {"ok": False}

    def _approve(req: ApprovalRequest) -> bool:
        approved_requests.append(req)
        return allow_flag["ok"]

    guard = WorkspacePolicyGuard(tmp_path, approval_callback=_approve)
    dummy_msg = AssistantMessage(content=(), provider="faux", model="m", api="faux")

    # Path escape blocked
    res_escape = await guard.before_tool_call(
        dummy_msg, ToolCallContent(id="1", name="read", arguments={"path": "../secret.txt"})
    )
    assert res_escape is not None and res_escape.block

    # Secret file inside workspace blocked
    res_env = await guard.before_tool_call(
        dummy_msg, ToolCallContent(id="2", name="read", arguments={"path": ".env"})
    )
    assert res_env is not None and res_env.block

    # Dangerous shell command denied outright (never prompts user)
    res_rmrf = await guard.before_tool_call(
        dummy_msg, ToolCallContent(id="3", name="bash", arguments={"command": "rm -rf /tmp/foo"})
    )
    assert res_rmrf is not None and res_rmrf.block
    assert len(approved_requests) == 0

    # Risky shell command triggers HITL confirmation: denied first, then approved
    tc_commit = ToolCallContent(id="4", name="bash", arguments={"command": "git commit -m 'x'"})
    res_denied = await guard.before_tool_call(dummy_msg, tc_commit)
    assert res_denied is not None and res_denied.block
    assert len(approved_requests) == 1

    allow_flag["ok"] = True
    res_allowed = await guard.before_tool_call(dummy_msg, tc_commit)
    assert res_allowed is None


@pytest.mark.asyncio
async def test_checkpoint_manager_atomic_disk_and_session_rollback(tmp_path: Path) -> None:
    driver = tmp_path / "driver.c"
    original_code = "void init_adc(void) { /* v1 */ }\n"
    driver.write_text(original_code, encoding="utf-8")

    model = _model()
    faux = FauxProvider(
        responses=[
            AssistantMessage(
                content=(
                    ToolCallContent(
                        id="c1",
                        name="edit",
                        arguments={"path": "driver.c", "old_text": "/* v1 */", "new_text": "/* broken */"},
                    ),
                    ToolCallContent(
                        id="c2",
                        name="write",
                        arguments={"path": "inc/new_reg.h", "content": "#define ADC_CR2 0x08\n"},
                    ),
                ),
                provider="faux",
                model="primary",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(TextContent(text="Modified driver.c and created inc/new_reg.h"),),
                provider="faux",
                model="primary",
                api="faux",
                stop_reason="stop",
            ),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", faux)

    session_mgr = SessionManager.in_memory(str(tmp_path))
    ckpt = CheckpointManager(tmp_path)
    agent = AgentSession(
        model=model,
        session=session_mgr,
        tools=create_default_tools(tmp_path, include_semantic=False, enable_diagnostics=False),
        registry=reg,
        checkpoint_manager=ckpt,
    )

    # Seed an anchor entry before the mutation prompt
    anchor = session_mgr.append_message(UserMessage(content="baseline checkpoint"))

    await agent.prompt("Modify driver and create header").result()
    assert "broken" in driver.read_text(encoding="utf-8")
    assert (tmp_path / "inc" / "new_reg.h").exists()

    # Rollback atomically reverts disk files AND session leaf back to anchor
    rb = agent.rollback(anchor.id)
    assert rb.target_entry_id == anchor.id
    assert "driver.c" in rb.restored_files
    assert "inc/new_reg.h" in rb.deleted_files
    assert driver.read_text(encoding="utf-8") == original_code
    assert not (tmp_path / "inc" / "new_reg.h").exists()
    assert not (tmp_path / "inc").exists()
    assert session_mgr.leaf_id == anchor.id
