"""Multi-turn memory invariants at the provider boundary."""

from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from stratum.agent import CodingAgentConfig, build_coding_agent
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    UserMessage,
)
from stratum.cli.main import _run_interactive, build_parser
from stratum.context.compaction import CompactionSettings, ContextWindowError
from stratum.context.prefix_builder import compute_prefix_fingerprint
from stratum.memory import ProjectMemory, RankingPolicy
from stratum.memory_semantic import SemanticBatch
from stratum.plugins import MemoryPlugin
from stratum.session import SessionManager

MODEL = ModelSpec("faux", "local", "faux", context_window=64000, max_output_tokens=2048)


async def test_cli_batches_semantic_candidates_for_review(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["--cwd", str(tmp_path), "--memory-semantic", "--memory-batch-size", "2"]
    )
    provider = FauxProvider(
        [reply(), reply(), reply('[{"key":"lint","text":"use ruff"}]'), reply()]
    )
    with (
        patch("stratum.cli.main.PromptSession") as prompt,
        patch("stratum.cli.main.resolve_model", return_value=MODEL),
        patch.object(ProviderRegistry, "stream", side_effect=provider.stream),
    ):
        prompt.return_value.prompt_async = AsyncMock(
            side_effect=[
                "check code style",
                "validate formatting",
                "lint",
                "/memory accept lint",
                "/exit",
            ]
        )
        assert await _run_interactive(args) == 0
    assert len(provider.requests) == 4
    batch = provider.requests[2]
    assert not batch.tools and "check code style" in batch.messages[0].text
    assert "validate formatting" in batch.messages[0].text
    assert "use ruff" not in str(provider.requests[3].messages)
    with closing(ProjectMemory(tmp_path)) as memory:
        assert memory.search("lint") == {"lint": "use ruff"}


def reply(text: str = "ok") -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "faux", "local", "faux")


async def test_rejected_prompt_and_per_turn_limit(tmp_path: Path) -> None:
    provider = FauxProvider([reply(), reply()])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    with closing(ProjectMemory(tmp_path)) as memory:
        for index in range(5):
            memory.save(f"test{index}", f"runner config_{index}")
        agent = build_coding_agent(
            CodingAgentConfig(
                cwd=tmp_path,
                model=MODEL,
                registry=registry,
                extra_plugins=[MemoryPlugin(memory)],
                compaction_settings=CompactionSettings(enabled=False, guard_window=True),
            )
        ).session
        try:
            with pytest.raises(ContextWindowError):
                await agent.prompt("runner " + "x" * 260000).result()
            assert not provider.requests and not agent.session.entries
            await agent.prompt("runner").result()
            await agent.prompt("runner").result()
            assert provider.requests[0].messages[0].text.count("config_") == 3
            assert provider.requests[1].messages[-1].text.count("config_") == 2
            assert_stable(provider)
        finally:
            await agent.aclose()


def build(memory: ProjectMemory, provider: FauxProvider, session: SessionManager | None = None):
    registry = ProviderRegistry()
    registry.register("faux", provider)
    return build_coding_agent(
        CodingAgentConfig(
            cwd=memory.cwd,
            model=MODEL,
            registry=registry,
            session=session,
            extra_plugins=[MemoryPlugin(memory)],
        )
    ).session


def assert_stable(provider: FauxProvider) -> None:
    for left, right in zip(provider.requests, provider.requests[1:], strict=False):
        assert compute_prefix_fingerprint(left) == compute_prefix_fingerprint(
            right, prefix_message_count=len(left.messages)
        )


async def test_prefix_update_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    provider = FauxProvider([reply()] * 4)
    with closing(ProjectMemory(tmp_path)) as memory:
        memory.save("runner", "previous_runner")
        agent = build(memory, provider, SessionManager.create(str(tmp_path), path))
        try:
            await agent.prompt("runner").result()
            await agent.prompt("runner again").result()
            memory.update("runner", "updated_runner")
            await agent.prompt("unrelated").result()
        finally:
            await agent.aclose()
    with closing(ProjectMemory(tmp_path)) as memory:
        agent = build(memory, provider, SessionManager.open(path))
        try:
            await agent.prompt("runner").result()
            assert_stable(provider)
            messages = provider.requests[-1].messages
            assert "previous_runner" in messages[0].text
            assert messages[2].text == "runner again"
            assert "updated_runner" in messages[4].text and '"op":"update"' in messages[4].text
            assert messages[6].text == "runner"
            assert "updated_runner" not in path.read_text(encoding="utf-8")
        finally:
            await agent.aclose()


async def test_expiry_branch_and_compaction(tmp_path: Path) -> None:
    clock = 0.0
    provider = FauxProvider([reply()] * 5)
    with closing(ProjectMemory(tmp_path, clock=lambda: clock)) as memory:
        memory.save("runner", "runner_one", ttl_seconds=10)
        memory.save("lint", "lint_only")
        agent = build(memory, provider)
        try:
            await agent.prompt("runner").result()
            root = agent.session.leaf_id
            assert root
            await agent.prompt("lint").result()
            await agent.switch_branch(root, summarize=False)
            clock += 11
            await agent.prompt("another").result()
            msgs = provider.requests[-1].messages
            assert all("lint_only" not in m.text for m in msgs)
            assert '"op":"revoke"' in msgs[-1].text and "runner_one" in msgs[0].text
            agent.session.append_compaction(
                summary="recap", first_kept_entry_id=root, tokens_before=100
            )
            await agent.prompt("lint").result()
            await agent.prompt("lint").result()
            msgs = provider.requests[-1].messages
            assert all("runner_one" not in m.text for m in msgs)
            assert sum("lint_only" in m.text for m in msgs) == 1
        finally:
            await agent.aclose()


async def test_real_search_result_invalidated(tmp_path: Path) -> None:
    call = AssistantMessage(
        (ToolCallContent("c", "memory_search", {"query": "runner"}),),
        "faux",
        "local",
        "faux",
        stop_reason="tool_use",
    )
    provider = FauxProvider([call, reply(), reply()])
    with closing(ProjectMemory(tmp_path)) as memory:
        memory.save("runner", "special_runner")
        agent = build(memory, provider)
        try:
            await agent.prompt("look deeper").result()
            assert provider.requests[0].messages[0].text == "look deeper"
            result = provider.requests[1].messages[-1]
            assert result.role == "tool_result" and "special_runner" in result.text
            memory.forget("runner")
            await agent.prompt("continue").result()
            assert all("special_runner" not in m.text for m in provider.requests[-1].messages)
        finally:
            await agent.aclose()


def test_decay_feedback_and_review(tmp_path: Path) -> None:
    clock = 1.0
    with closing(
        ProjectMemory(tmp_path, clock=lambda: clock, ranking=RankingPolicy(half_life_days=1))
    ) as memory:
        memory.save("a", "runner")
        clock += 864000
        memory.save("b", "runner")
        for _ in range(8):
            assert list(memory.search("runner")) == ["b", "a"]
        note = memory.get("a")
        assert note
        memory.feedback("a", version=note.version, verified=True)
        assert list(memory.search("runner")) == ["a", "b"]
        memory.update("a", "runner again")
        with pytest.raises(ValueError):
            memory.feedback("a", version=note.version)
        assert not memory.suggest([UserMessage("这次用 npm"), reply()])
        (candidate,) = memory.suggest([UserMessage("以后这个项目都用 npm"), reply()])
        assert candidate.suggestion.key == "package-manager" and not memory.get("package-manager")


async def test_semantic_batch_review_and_delayed_result(tmp_path: Path) -> None:
    provider = FauxProvider(
        [
            reply(
                '[{"key":"runner","text":"old"},{"key":"lint","text":"run ruff"},{"key":"password","text":"no"}]'
            )
        ]
    )
    with closing(ProjectMemory(tmp_path)) as memory:
        agent = build(memory, provider)
        batch = SemanticBatch(memory, batch_size=2)
        try:
            batch.observe([UserMessage("this time only"), reply()])
            batch.observe([UserMessage("check local tests"), reply()])
            assert not await batch.flush(agent) and not provider.requests
            memory.save("runner", "new")
            memory.forget("runner")
            batch.observe([UserMessage("check lint"), reply()])
            (item,) = await batch.flush(agent)
            assert item.suggestion.source == "semantic" and item.suggestion.key == "lint"
            assert not memory.keys()
            memory.accept("lint")
            assert memory.search("ruff") == {"lint": "run ruff"}
            assert (
                not provider.requests[0].tools
                and "this time" not in provider.requests[0].messages[0].text
            )
            assert len(agent.session.detached_usage) == 1
        finally:
            await agent.aclose()


async def test_sensitive_forget_filters_echoes_and_summaries_across_resume(tmp_path: Path) -> None:
    path = tmp_path / "private.jsonl"
    provider = FauxProvider([reply("echo precise_phrase"), reply(), reply()])
    with closing(ProjectMemory(tmp_path)) as memory:
        memory.save("x", "precise_phrase")
        agent = build(memory, provider, SessionManager.create(str(tmp_path), path))
        try:
            await agent.prompt("x").result()
            memory.forget("x", sensitive=True)
            await agent.prompt("next").result()
            assert all("precise_phrase" not in m.text for m in provider.requests[1].messages)
            root = agent.session.leaf_id
            assert root
            agent.session.append_compaction(
                summary="summary precise_phrase", first_kept_entry_id=root, tokens_before=100
            )
        finally:
            await agent.aclose()
    assert "precise_phrase" in path.read_text(encoding="utf-8")
    with closing(ProjectMemory(tmp_path)) as memory:
        agent = build(memory, provider, SessionManager.open(path))
        try:
            await agent.prompt("next").result()
            assert "summary [redacted]" in provider.requests[2].messages[0].text
        finally:
            await agent.aclose()


async def test_compaction_keeps_only_live_versions_on_retained_path(tmp_path: Path) -> None:
    provider = FauxProvider([reply()] * 4)
    with closing(ProjectMemory(tmp_path)) as memory:
        memory.save("runner", "version_one")
        agent = build(memory, provider)
        try:
            await agent.prompt("runner").result()
            first = agent.session.get_branch()[0].id
            memory.update("runner", "version_two")
            await agent.prompt("continue").result()
            agent.session.append_compaction(
                summary="summary", first_kept_entry_id=first, tokens_before=100
            )
            await agent.prompt("unrelated").result()
            assert "version_one" not in str(provider.requests[2].messages)
            assert "version_two" in str(provider.requests[2].messages)
            memory.update("runner", "version_three")
            await agent.prompt("next").result()
            assert "version_three" in provider.requests[3].messages[-1].text
            assert compute_prefix_fingerprint(provider.requests[2]) == compute_prefix_fingerprint(
                provider.requests[3], prefix_message_count=len(provider.requests[2].messages)
            )
        finally:
            await agent.aclose()
