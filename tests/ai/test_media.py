from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest

from stratum.agent import AgentSession, AgentToolResult, TraceRecorder, async_compaction
from stratum.ai import (
    AssistantMessage,
    AudioContent,
    FauxProvider,
    GoogleGeminiAdapter,
    ImageContent,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    RetryConfig,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    VideoContent,
    resolve_model,
)
from stratum.ai.providers.anthropic import build_anthropic_payload
from stratum.ai.providers.gemini import build_gemini_payload
from stratum.ai.providers.openai_compat import build_completions_payload, build_responses_payload
from stratum.context import (
    CompactionSettings,
    ContextWindowError,
    estimate_message_tokens,
    serialize_conversation,
)
from stratum.context.token_counter import estimate_input_tokens, estimate_text_tokens
from stratum.context.window import ToolOutputBudget, guard_request
from stratum.session import MessageEntry, SessionManager

GEMINI = resolve_model("google/gemini-2.5-flash")
TEXT = ModelSpec("faux", "text", "faux")
AUDIO = AudioContent("https://example.org/audio.wav", alt="short interview", duration_seconds=2.5)
VIDEO = VideoContent("https://example.org/video.mp4", duration_seconds=60, alt="first scene")
IMAGE = ImageContent("https://example.org/frame.png", width=300, height=200)
BLOCKS = (TextContent("compare"), IMAGE, AUDIO, VIDEO)
USER = UserMessage(BLOCKS)
TOOL = ToolResultMessage("id", "inspect", BLOCKS)


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), True])
def test_media_metadata_validation(seconds: float) -> None:
    with pytest.raises(ValueError):
        replace(AUDIO, duration_seconds=seconds)
    with pytest.raises(ValueError):
        replace(VIDEO, mime_type="image/png")
    with pytest.raises(ValueError):
        replace(VIDEO, url="data:video/mp4;base64,data")
    with pytest.raises(ValueError):
        replace(IMAGE, height=None)


def test_mixed_history_and_text_summary(tmp_path: Path) -> None:
    path = tmp_path / "media.jsonl"
    session = SessionManager.create(str(tmp_path), path)
    session.append_message(USER)
    session.append_message(TOOL)
    assert [entry.message for entry in SessionManager.open(path).get_branch() if isinstance(entry, MessageEntry)] == [USER, TOOL]
    transcript = serialize_conversation([USER, TOOL])
    assert AUDIO.alt in transcript and VIDEO.alt in transcript and "https" not in transcript
    assert GEMINI.input_modalities == {"text", "image", "audio", "video"}
    assert resolve_model(GEMINI.key, base_url="https://example.org").input_modalities == GEMINI.input_modalities


@pytest.mark.parametrize("model_key,build", [
    ("openai/gpt-4.1", build_completions_payload), ("openai/gpt-4.1", build_responses_payload),
    ("anthropic/claude-haiku-4-5", build_anthropic_payload), (GEMINI.key, build_gemini_payload),
])
def test_projection_is_per_block_for_users_and_tools(model_key, build) -> None:
    model = replace(resolve_model(model_key), input_modalities=frozenset({"text", "image"}),
                    media_fallback=lambda media: f"transcript for {media.type}")
    for message in (USER, TOOL):
        data = json.dumps(build(LLMRequest(model, messages=[message])))
        assert IMAGE.url in data and AUDIO.url not in data and VIDEO.url not in data
        assert "transcript for audio" in data and "transcript for video" in data
        with pytest.raises(ValueError, match="audio input"):
            build(LLMRequest(replace(model, media_fallback="reject"), messages=[message]))


async def test_gemini_http_request_preserves_media_and_function_response_order() -> None:
    def inspect(request: httpx.Request) -> httpx.Response:
        parts = json.loads(request.content)["contents"][0]["parts"]
        assert [part["fileData"]["fileUri"] for part in parts if "fileData" in part] == [IMAGE.url, AUDIO.url, VIDEO.url] * 2
        assert parts[4]["functionResponse"]["name"] == "inspect"
        assert parts[5]["functionResponse"]["name"] == "second"
        assert parts[-1]["fileData"]["mimeType"] == "video/mp4"
        return httpx.Response(200, text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n')

    request = LLMRequest(GEMINI, messages=[USER, TOOL, ToolResultMessage("other", "second", (TextContent("next"),))])
    async with httpx.AsyncClient(transport=httpx.MockTransport(inspect)) as client:
        reply = await GoogleGeminiAdapter().stream(request, client=client, api_key="offline").result()
    assert reply.text == "ok", reply.error_message


def test_media_budget_follows_projection_in_window_and_tool_guard() -> None:
    assert estimate_input_tokens(USER, TEXT) == estimate_text_tokens(USER.text)
    assert estimate_input_tokens(USER, GEMINI) == 258 + 80 + 18000 + estimate_text_tokens("compare")
    override = replace(GEMINI, media_estimator=lambda block: 60)
    assert estimate_input_tokens(USER, override) == 180 + estimate_text_tokens("compare")
    assert estimate_message_tokens(TOOL, GEMINI) > estimate_message_tokens(TOOL, TEXT)
    settings = CompactionSettings(guard_window=True, max_context_tokens=12000)
    with pytest.raises(ContextWindowError):
        guard_request(LLMRequest(GEMINI, messages=[USER]), settings)
    guard_request(LLMRequest(TEXT, messages=[USER]), settings)
    assert ToolOutputBudget(4000, 1, 4000).preview(TOOL, TEXT) is None
    assert ToolOutputBudget(4000, 1, 4000).preview(TOOL, GEMINI) is not None


@pytest.mark.parametrize("native", [True, False])
async def test_media_governs_prefetch_and_trace(native: bool) -> None:
    model = replace(TEXT, input_modalities=frozenset({"video"})) if native else TEXT
    trace = TraceRecorder()
    registry = ProviderRegistry()
    reply = AssistantMessage((TextContent("ok"),), "faux", "text", "faux", Usage(input_tokens=7300))
    registry.register("faux", FauxProvider([reply, reply]))
    agent = AgentSession(model=model, registry=registry, trace=trace, context_policy=async_compaction,
                         compaction_settings=CompactionSettings(max_context_tokens=10000, reserve_tokens=1000, keep_recent_tokens=1))
    agent.session.append_message(UserMessage("previous request"))
    agent.session.append_message(reply)
    await agent.prompt((replace(VIDEO, duration_seconds=1),)).result()
    assert any(span.kind == "context_prefetch" and span.name == "started" for span in trace.spans) is native
    attrs = next(span.attributes for span in trace.spans if span.kind == "llm_call")
    assert attrs["media_tokens_estimated"] == (300 if native else 0)
    assert attrs["media_fallback_count"] == int(not native)
    assert attrs["actual_input_tokens"] == 7300 and "estimation_error_ratio" in attrs
    await agent.aclose()


async def test_strict_model_rejects_before_history_changes() -> None:
    agent = AgentSession(model=replace(TEXT, media_fallback="reject"))
    with pytest.raises(ValueError, match="audio input"):
        agent.prompt((AUDIO,))
    assert agent.session.leaf_id is None and not agent.is_running
    await agent.aclose()


async def test_strict_tool_rejection_preserves_pairs_and_does_not_forward_media() -> None:
    class MediaTool:
        name = "media"
        description = "Get reference"
        parameters: ClassVar[dict[str, Any]] = {"type": "object"}

        async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
            return AgentToolResult((VIDEO,))

    registry = ProviderRegistry()
    provider = FauxProvider([
        AssistantMessage((ToolCallContent("request", "media"),), "faux", "text", "faux", stop_reason="tool_use"),
        AssistantMessage((TextContent("done"),), "faux", "text", "faux"),
    ])
    registry.register("faux", provider)
    agent = AgentSession(model=replace(TEXT, media_fallback="reject"), registry=registry, tools=[MediaTool()])
    await agent.prompt("inspect").result()
    result = provider.requests[1].messages[-1]
    assert isinstance(result, ToolResultMessage) and result.tool_call_id == "request"
    assert result.is_error and result.details["media_rejected"] and VIDEO.url not in result.text
    await agent.aclose()


async def test_retry_skips_incompatible_model_and_traces_effective_projection() -> None:
    registry = ProviderRegistry()
    provider = FauxProvider([
        AssistantMessage((), "faux", "video", "faux", stop_reason="error", error_message="HTTP 503"),
        AssistantMessage((TextContent("ok"),), "faux", "text", "faux", Usage(input_tokens=50)),
    ])
    registry.register("faux", provider)
    primary = replace(TEXT, model_id="video", input_modalities=frozenset({"video"}))
    trace = TraceRecorder()
    agent = AgentSession(model=primary, registry=registry, trace=trace, retry_config=RetryConfig(max_retries=0),
                         fallback_models=[replace(TEXT, model_id="strict", media_fallback="reject"), TEXT])
    await agent.prompt((VIDEO,)).result()
    assert [request.model for request in provider.requests] == [primary, TEXT]
    attrs = next(span.attributes for span in trace.spans if span.kind == "llm_call")
    assert attrs["media_fallback_count"] == 1 and attrs["media_tokens_estimated"] == 0
    await agent.aclose()
