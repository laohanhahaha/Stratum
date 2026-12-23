from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from stratum.agent import AgentSession, async_compaction, compaction_only, session_async_compaction
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    UserMessage,
)
from stratum.ai.stream import EventStream
from stratum.cli.main import (
    _compaction_status,
    _open_session,
    _print_tree,
    _prompt_events,
    _run_interactive,
    build_parser,
)
from stratum.context import CompactionSettings
from stratum.session import SessionManager


def test_default_sessions_never_truncate_and_explicit_resume_checks_workspace(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(ValueError, match="No previous"):
        _open_session(parser.parse_args(["--resume"]), tmp_path)
    legacy_path = tmp_path / ".stratum" / "sessions" / "latest.jsonl"
    old = SessionManager.create(str(tmp_path), legacy_path)
    old.append_message(UserMessage("retained"))
    assert _open_session(parser.parse_args(["--resume"]), tmp_path).header == old.header
    current = _open_session(parser.parse_args([]), tmp_path)
    assert current.path != legacy_path and SessionManager.open(legacy_path).leaf_id == old.leaf_id
    with pytest.raises(ValueError, match="original workspace"):
        _open_session(parser.parse_args(["--session", str(legacy_path)]), tmp_path / "elsewhere")


async def test_cli_resume_waits_for_explicit_input(tmp_path: Path) -> None:
    args = build_parser().parse_args(["--resume", "--cwd", str(tmp_path)])
    session = _open_session(build_parser().parse_args([]), tmp_path)
    session.save_settings(model="faux/local", compaction_policy="session", plan_mode=True)
    registry = ProviderRegistry()
    registry.register("faux", FauxProvider([]))
    agent = AgentSession(session=session, model=ModelSpec("faux", "local", "faux"), registry=registry)
    await agent.prompt("previous").result()
    await agent.aclose()
    assert session.path
    with patch("stratum.cli.main.PromptSession") as prompt, patch("stratum.cli.main.AgentSession.resume") as resume:
        prompt.return_value.prompt_async = AsyncMock(side_effect=["/exit"])
        assert await _run_interactive(args) == 0
        resume.assert_not_called()
    reopened = SessionManager.open(session.path)
    assert reopened.run and reopened.run.resumable
    assert reopened.settings["plan_mode"] and reopened.settings["model"] == "faux/local"


async def test_cli_deferred_mcp_pins_only_explicit_tools_on_reopen(tmp_path: Path) -> None:
    parser = build_parser()
    pinned = MagicMock()
    pinned.name = "mcp__demo__lookup"
    other = MagicMock()
    other.name = "mcp__demo__set"
    for options in (["--mcp-loading", "deferred", "--mcp-pin", pinned.name], ["--resume"]):
        args = parser.parse_args(["--cwd", str(tmp_path), *options])
        with (
            patch("stratum.cli.main.PromptSession") as prompt,
            patch("stratum.application.factory.build_coding_agent") as build,
            patch("stratum.application.resources.MCPManager", autospec=True) as mcp,
            patch("stratum.cli.main._print_usage"),
        ):
            mcp.return_value.connect_from_configs.return_value = {}
            mcp.return_value.get_agent_tools.return_value = [pinned, other]
            build.return_value.session.aclose = AsyncMock()
            prompt.return_value.prompt_async = AsyncMock(return_value="/exit")
            assert await _run_interactive(args) == 0
            config = build.call_args.args[0]
            assert list(config.mcp_tools) == [pinned]
            assert config.extra_plugins[0].tools == (other,)


@pytest.mark.parametrize(
    ("option", "policy"),
    [(None, compaction_only), ("request", async_compaction), ("session", session_async_compaction)],
)
async def test_cli_configures_compaction_and_closes_at_exit(tmp_path: Path, option: str | None, policy: object) -> None:
    argv = ["--cwd", str(tmp_path), "--max-context-tokens", "128000"]
    if option:
        argv.extend(["--compaction-policy", option])
    args = build_parser().parse_args(argv)
    with (
        patch("stratum.cli.main.PromptSession") as prompt,
        patch("stratum.application.factory.build_coding_agent") as build,
        patch("stratum.application.resources.MCPManager", autospec=True) as mcp,
        patch("stratum.cli.main._print_usage"),
    ):
        mcp.return_value.connect_from_configs.return_value = {}
        agent = build.return_value.session
        agent.aclose = AsyncMock()
        agent.waiting_for_compaction = False
        streams = [EventStream(), EventStream()]
        for stream in streams:
            stream.end([])
        agent.prompt.side_effect = streams
        prompt.return_value.prompt_async = AsyncMock(side_effect=["first", "second", "/exit"])
        assert await _run_interactive(args) == 0
        config = build.call_args.args[0]
        assert config.context_policy is policy
        assert config.compaction_settings.max_context_tokens == 128_000
        assert config.compaction_settings.guard_window
        assert config.compaction_settings.target_ratio == 0.35
        assert agent.prompt.call_count == 2
        agent.aclose.assert_awaited_once()
        assert mcp.return_value.close_all.await_count == 2


async def test_cli_compaction_status_is_transient_and_only_shown_for_slow_waits() -> None:
    console = MagicMock()
    agent = MagicMock(waiting_for_compaction=True)
    async with _compaction_status(console, agent):
        await asyncio.sleep(0.01)
    console.status.assert_not_called()

    visible = asyncio.Event()
    console.status.return_value.__enter__.side_effect = visible.set
    with pytest.raises(RuntimeError, match="interrupted"):
        async with _compaction_status(console, agent):
            await asyncio.wait_for(visible.wait(), timeout=4)
            raise RuntimeError("interrupted")
    console.status.assert_called_once()
    console.status.return_value.__exit__.assert_called_once()


async def test_cli_oversized_input_does_not_end_the_session() -> None:
    console = MagicMock()
    registry = ProviderRegistry()
    provider = FauxProvider([AssistantMessage((TextContent("OK"),), "faux", "local", "faux")])
    registry.register("faux", provider)
    agent = AgentSession(
        model=ModelSpec("faux", "local", "faux", context_window=128_000),
        registry=registry,
        context_policy=session_async_compaction,
        compaction_settings=CompactionSettings(guard_window=True),
    )
    try:
        async for _ in _prompt_events(console, agent, "oversized " * 60_000):
            pass
        assert "safe limit" in console.print.call_args.args[0]
        assert not agent.is_running and not agent.waiting_for_compaction
        assert not agent.active_messages and not provider.requests
        async for _ in _prompt_events(console, agent, "continue"):
            pass
        assert [message.text for message in agent.active_messages] == ["continue", "OK"]
        console.status.assert_not_called()
    finally:
        await agent.aclose()


def test_cli_prints_deep_history_without_recursive_walk() -> None:
    session = SessionManager.in_memory()
    for _ in range(1_100):
        session.append_message(UserMessage(content="Continue"))
    console = MagicMock()
    _print_tree(console, session)
    assert console.print.call_count == 1_100
    assert session.leaf_id in console.print.call_args.args[0]
