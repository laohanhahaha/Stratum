"""End-to-end acceptance tests for Stratum's pluggable Harness architecture invariants."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import pytest
from evals.legacy_masking import MaskingPolicy, plan_epoch_collapse

from stratum.agent import AgentSession, AgentToolResult
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.plugins import RepoMapContributor
from stratum.session import SessionManager
from stratum.tools import SessionRecallTool


def _make_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="acceptance-test",
        api="faux",
        context_window=64_000,
        max_output_tokens=2_048,
    )


class _UppercaseTool:
    name = "uppercase"
    description = "Convert input text to uppercase."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        return AgentToolResult.text(str(args.get("text", "")).upper())


@pytest.mark.asyncio
async def test_minimal_non_coding_agent_runs_with_zero_hooks() -> None:
    """Acceptance: disabling all optional hooks and coding plugins still executes inference + tools."""
    provider = FauxProvider(
        [
            AssistantMessage(
                content=(ToolCallContent(id="u1", name="uppercase", arguments={"text": "abc"}),),
                provider="faux",
                model="acceptance-test",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(TextContent(text="Result is ABC"),),
                provider="faux",
                model="acceptance-test",
                api="faux",
                stop_reason="stop",
            ),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", provider)

    agent = AgentSession(
        model=_make_model(),
        tools=[_UppercaseTool()],
        system_prompt="You are a minimal general-purpose assistant.",
        registry=reg,
        context_policy=None,
        policy_guard=None,
        checkpoint_manager=None,
        hooks=(),
    )
    assert agent.hooks.names() == ()

    produced = await agent.prompt("Uppercase abc").result()
    tool_res = next(m for m in produced if isinstance(m, ToolResultMessage))
    assert tool_res.text == "ABC"
    assert isinstance(produced[-1], AssistantMessage)
    assert produced[-1].text == "Result is ABC"
    assert len(provider.requests) == 2


@pytest.mark.asyncio
async def test_compacted_history_replay_matches_installed_tools() -> None:
    """Acceptance: same persisted history omits coding/recall hints without those tools, and includes them when installed."""
    history = SessionManager.in_memory()
    u1 = history.append_message(UserMessage(content="Earlier turn"))
    history.append_message(
        AssistantMessage(
            content=(TextContent(text="Earlier reply"),),
            provider="faux",
            model="acceptance-test",
            api="faux",
            stop_reason="stop",
        )
    )
    u2 = history.append_message(UserMessage(content="Recent kept turn"))
    history.append_compaction(
        summary="Prior conversation summarized.",
        first_kept_entry_id=u2.id,
        tokens_before=4_000,
        details={"repo_map": "app.py:\n  def main()"},
    )
    assert u1.id != u2.id

    # 1. General-purpose zero-tool assistant replaying the exact same history
    plain_provider = FauxProvider(
        [
            AssistantMessage(
                content=(TextContent(text="Understood."),),
                provider="faux",
                model="acceptance-test",
                api="faux",
                stop_reason="stop",
            )
        ]
    )
    plain_reg = ProviderRegistry()
    plain_reg.register("faux", plain_provider)
    plain_agent = AgentSession(
        model=_make_model(),
        session=history,
        tools=[],
        system_prompt="You are a general assistant with no tools.",
        registry=plain_reg,
        context_policy=None,
    )
    await plain_agent.prompt("Continue").result()
    plain_compaction_msg = plain_provider.requests[0].messages[0]
    assert isinstance(plain_compaction_msg, UserMessage)
    assert "<compaction_summary>" in plain_compaction_msg.text
    assert "session_recall" not in plain_compaction_msg.text
    assert "<repository_map>" not in plain_compaction_msg.text

    # 2. Coding assistant with SessionRecallTool + RepoMap enabled replaying the exact same history
    coding_provider = FauxProvider(
        [
            AssistantMessage(
                content=(TextContent(text="Understood with tools."),),
                provider="faux",
                model="acceptance-test",
                api="faux",
                stop_reason="stop",
            )
        ]
    )
    coding_reg = ProviderRegistry()
    coding_reg.register("faux", coding_provider)
    coding_agent = AgentSession(
        model=_make_model(),
        session=history,
        tools=[SessionRecallTool(history)],
        registry=coding_reg,
        context_policy=None,
        context_contributors=[RepoMapContributor()],
    )
    await coding_agent.prompt("Continue with recall").result()
    coding_compaction_msg = coding_provider.requests[0].messages[0]
    assert isinstance(coding_compaction_msg, UserMessage)
    assert "<compaction_summary>" in coding_compaction_msg.text
    assert "session_recall" in coding_compaction_msg.text
    assert "<repository_map>" in coding_compaction_msg.text


def test_epoch_collapse_stubs_adapt_to_session_recall_availability() -> None:
    """Historical comparators only advertise registered tools."""
    def _seed_verbose_session() -> SessionManager:
        mgr = SessionManager.in_memory()
        mgr.append_message(UserMessage(content="Run check"))
        call = ToolCallContent(id="c1", name="bash", arguments={"command": "echo hi"})
        mgr.append_message(
            AssistantMessage(
                content=(call,),
                provider="faux",
                model="acceptance-test",
                api="faux",
                stop_reason="tool_use",
            )
        )
        mgr.append_message(
            ToolResultMessage(
                tool_call_id="c1",
                tool_name="bash",
                content=(TextContent(text="output line\n" * 600),),
            )
        )
        return mgr

    policy = MaskingPolicy(
        enabled=True,
        protect_recent_turns=0,
        verbose_log_token_threshold=100,
        epoch_reclaim_threshold_tokens=100,
        soft_context_ceiling_tokens=1,
    )

    # Without session_recall installed
    s_without = _seed_verbose_session()
    entry_without = plan_epoch_collapse(s_without.get_branch(), policy=policy, available_tools=())
    assert entry_without is not None
    assert "session_recall" not in entry_without.collapsed[0].stub_text

    # With session_recall installed
    s_with = _seed_verbose_session()
    entry_with = plan_epoch_collapse(s_with.get_branch(), policy=policy, available_tools=("session_recall",))
    assert entry_with is not None
    assert "session_recall(entry_id=" in entry_with.collapsed[0].stub_text
