from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from stratum.agent import AgentSession, AgentToolResult
from stratum.ai import (
    AssistantMessage,
    CacheBreakpoint,
    FauxProvider,
    ImageContent,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    llm_message_from_dict,
    resolve_model,
)
from stratum.ai.providers.anthropic import build_anthropic_payload
from stratum.ai.providers.gemini import build_gemini_payload
from stratum.ai.providers.openai_compat import build_completions_payload, build_responses_payload
from stratum.context.compaction import serialize_conversation
from stratum.context.token_counter import ESTIMATED_IMAGE_TOKENS, estimate_message_tokens
from stratum.context.window import ToolOutputBudget
from stratum.session import SessionManager

IMAGE = ImageContent("https://example.org/asset/abc.png", alt="release chart")
BLOCKS = (TextContent("inspect"), IMAGE)
USER = UserMessage(BLOCKS)
RESULT = ToolResultMessage("one", "chart", BLOCKS)


@pytest.mark.parametrize("url", ["data:image/png;base64,AAAA", "file:///tmp/test.png", "https://key@host/", "https:///", "http://host/"])
def test_reject_inline_or_non_https_references(url: str) -> None:
    with pytest.raises(ValueError):
        ImageContent(url)


def test_roundtrip_projection_and_context_budget() -> None:
    for message in (USER, RESULT):
        assert llm_message_from_dict(message.to_dict()) == message
        assert estimate_message_tokens(message) >= ESTIMATED_IMAGE_TOKENS
    transcript = serialize_conversation([USER, RESULT])
    assert transcript.count("release chart") == 2 and IMAGE.url not in transcript
    assert ToolOutputBudget(100, 1, 100).preview(RESULT) is not None
    assert ToolOutputBudget(4000, 1, 4000).preview(RESULT) is None
    for build in (build_completions_payload, build_responses_payload, build_anthropic_payload, build_gemini_payload):
        payload = build(LLMRequest(resolve_model("deepseek/deepseek-flash"), messages=[USER, RESULT]))
        assert IMAGE.url not in json.dumps(payload) and "release chart" in json.dumps(payload)


def test_native_inputs_and_tool_images_preserve_call_groups() -> None:
    calls = AssistantMessage((ToolCallContent("one", "chart"), ToolCallContent("two", "chart")), "faux", "test", "faux")
    other = ToolResultMessage("two", "chart", (TextContent("ok"),))
    request = LLMRequest(resolve_model("openai/gpt-4.1"), messages=[USER, calls, RESULT, other])
    chat = build_completions_payload(request)["messages"]
    assert [entry["role"] for entry in chat] == ["user", "assistant", "tool", "tool", "user"]
    assert chat[0]["content"][1]["image_url"]["url"] == chat[-1]["content"][1]["image_url"]["url"] == IMAGE.url
    response = build_responses_payload(request)["input"]
    assert response[0]["content"][1]["type"] == "input_image"
    assert response[-2]["output"][1]["image_url"] == IMAGE.url
    request.model = resolve_model("anthropic/claude-haiku-4-5")
    request.messages[0] = UserMessage(BLOCKS, cache_breakpoint=CacheBreakpoint("semi_static_boundary"))
    anthropic = build_anthropic_payload(request)["messages"]
    assert anthropic[0]["content"][1]["source"]["url"] == IMAGE.url
    assert "cache_control" in anthropic[0]["content"][1] and "cache_control" not in anthropic[0]["content"][0]
    assert anthropic[-1]["content"][0]["content"][1]["type"] == "image"
    request.model = resolve_model("google/gemini-2.5-flash")
    gemini = build_gemini_payload(request)["contents"]
    assert gemini[0]["parts"][1]["fileData"] == {"fileUri": IMAGE.url, "mimeType": IMAGE.mime_type}
    assert [part["functionResponse"]["name"] for part in gemini[-1]["parts"][:2]] == ["chart", "chart"]
    assert gemini[-1]["parts"][-1]["fileData"]["fileUri"] == IMAGE.url


class ChartTool:
    name = "chart"
    description = "Return a chart reference"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        return AgentToolResult(BLOCKS)


async def test_native_image_survives_tool_loop_and_session_restart(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    model = ModelSpec("faux", "visual", "faux", supports_images=True)
    provider = FauxProvider([
        AssistantMessage((ToolCallContent("one", "chart"),), "faux", "visual", "faux", stop_reason="tool_use"),
        AssistantMessage((TextContent("done"),), "faux", "visual", "faux"),
    ])
    registry = ProviderRegistry()
    registry.register("faux", provider)
    agent = AgentSession(model=model, tools=[ChartTool()], registry=registry, session=SessionManager.create(str(tmp_path), path))
    produced = await agent.prompt(BLOCKS).result()
    assert provider.requests[-1].messages[-1].content == BLOCKS
    await agent.aclose()
    assert SessionManager.open(path).build_active_messages() == produced
    assert path.read_text(encoding="utf-8").count(IMAGE.url) == 2
