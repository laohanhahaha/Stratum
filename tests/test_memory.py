"""Project memory end-to-end tests with isolated stores and a simulated provider."""

from collections.abc import Sequence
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
)
from stratum.cli.main import _memory_command, _run_interactive, build_parser
from stratum.memory import ProjectMemory
from stratum.plugins import MemoryPlugin
from stratum.rag import KnowledgeStore
from stratum.session import SessionManager

MODEL = ModelSpec("faux", "local", "faux", context_window=64_000, max_output_tokens=2048)
DONE = AssistantMessage((TextContent("Done"),), "faux", "local", "faux")


def test_notes_are_isolated_replaceable_and_removable(tmp_path: Path) -> None:
    with closing(ProjectMemory(tmp_path)) as memory:
        memory.save("测试", "运行 old_runner")
        memory.save("测试", "运行 new_runner")
        assert memory.keys() == ["测试"]
        assert not memory.search("old_runner")
        assert memory.search("如何测试代码") == {"测试": "运行 new_runner"}
        assert memory.search("new_runner") == memory.search("测试")
        for key, body in [("", "x"), ("two words", "x"), ("test", " "), ("test", "x" * 1001)]:
            with pytest.raises(ValueError):
                memory.save(key, body)
    with closing(KnowledgeStore(tmp_path / ".stratum" / "knowledge.sqlite")) as docs:
        assert not docs.search("new_runner")
        docs.index_text("manual", "document_only")
    with closing(ProjectMemory(tmp_path / "other")) as other:
        assert not other.keys()
        with pytest.raises(ValueError, match="different workspace"):
            build_coding_agent(
                CodingAgentConfig(cwd=tmp_path, model=MODEL, extra_plugins=[MemoryPlugin(other)])
            )
    with closing(ProjectMemory(tmp_path)) as memory:
        assert not memory.search("document_only")
        assert memory.forget("测试")
        assert not memory.forget("测试")
        assert not memory.search("new_runner")
        assert not memory.keys()


def test_vectors_recall_synonyms_and_exclude_unrelated_notes(tmp_path: Path) -> None:
    class Embedder:
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            return [
                [1.0, 0.0] if "pytest" in text or "testing" in text else [0.0, 1.0]
                for text in texts
            ]

    with closing(ProjectMemory(tmp_path, embedder=Embedder())) as memory:
        memory.save("checks", "pytest")
        memory.save("editor", "vim")
        assert memory.search("testing") == {"checks": "pytest"}
        assert memory.search("vim") == {"editor": "vim"}


async def test_cli_save_then_recall_in_new_session_and_tool_loop(tmp_path: Path) -> None:
    args = build_parser().parse_args(["--cwd", str(tmp_path), "--memory"])
    with patch("stratum.cli.main.PromptSession") as prompt:
        prompt.return_value.prompt_async = AsyncMock(
            side_effect=["/memory save ci 测试命令是 project_runner", "/exit"]
        )
        assert await _run_interactive(args) == 0
    assert len(list((tmp_path / ".stratum" / "sessions").glob("*.jsonl"))) == 1
    path = tmp_path / "fresh.jsonl"
    session = SessionManager.create(str(tmp_path), path)
    tool_call = AssistantMessage(
        (ToolCallContent("r1", "session_recall", {"query": "如何测试"}),),
        "faux",
        "local",
        "faux",
        stop_reason="tool_use",
    )
    provider = FauxProvider([tool_call, DONE, DONE])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    with closing(ProjectMemory(tmp_path)) as memory:
        agent = build_coding_agent(
            CodingAgentConfig(
                cwd=tmp_path,
                model=MODEL,
                session=session,
                registry=registry,
                extra_plugins=[MemoryPlugin(memory)],
            )
        ).session
        try:
            with patch.object(memory, "search", wraps=memory.search) as lookup:
                await agent.prompt("如何测试?").result()
                assert lookup.call_count == 1
            assert len(provider.requests) == 2
            for request in provider.requests:
                assert request.messages[0].text.count("project_runner") == 1
                assert request.messages[0].text.endswith("如何测试?")
                assert all("project_runner" not in block.text for block in request.system_blocks)
            recalled = provider.requests[1].messages[-1].text
            assert "[user]" in recalled and "如何测试?" in recalled
            assert "project_runner" not in recalled
            assert "测试命令是" not in path.read_text(encoding="utf-8")
            assert memory.forget("ci")
            await agent.prompt("如何测试?").result()
            assert provider.requests[-1].messages[0].text == "如何测试?"
            assert provider.requests[-1].messages[-1].text == "如何测试?"
        finally:
            await agent.aclose()


async def test_memory_is_optional_bounded_and_fails_open(tmp_path: Path) -> None:
    assert not build_parser().parse_args([]).memory
    assert "off" in _memory_command(None, "/memory save x private", plan_mode=False)
    assert not (tmp_path / ".stratum" / "memory.sqlite").exists()
    provider = FauxProvider([DONE, DONE])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    with closing(ProjectMemory(tmp_path)) as memory:
        assert "read-only" in _memory_command(memory, "/memory save a test", plan_mode=True)
        assert not memory.keys()
        memory.save("ci", "test " + "x" * 600)
        assert "x" * 600 in _memory_command(memory, "/memory search test", plan_mode=True)
        assert _memory_command(memory, "/memory list", plan_mode=True) == "ci"
        assert "read-only" in _memory_command(memory, "/memory forget ci", plan_mode=True)
        agent = build_coding_agent(
            CodingAgentConfig(
                cwd=tmp_path,
                model=MODEL,
                registry=registry,
                extra_plugins=[MemoryPlugin(memory, max_tokens=64)],
            )
        ).session
        try:
            await agent.prompt("test").result()
            with patch.object(memory, "search", side_effect=RuntimeError("offline")):
                await agent.prompt("ci").result()
            assert [r.messages[-1].text for r in provider.requests] == ["test", "ci"]
        finally:
            await agent.aclose()
        assert "Forgot" in _memory_command(memory, "/memory forget ci", plan_mode=False)
