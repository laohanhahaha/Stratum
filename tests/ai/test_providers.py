"""Deterministic SSE and payload tests for all three major LLM protocols."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from stratum.ai.pricing import resolve_model
from stratum.ai.providers.anthropic import AnthropicMessagesAdapter, build_anthropic_payload
from stratum.ai.providers.gemini import GoogleGeminiAdapter, build_gemini_payload
from stratum.ai.providers.openai_compat import (
    OpenAICompletionsAdapter,
    OpenAIResponsesAdapter,
    build_completions_payload,
    build_responses_payload,
)
from stratum.ai.types import (
    CacheBreakpoint,
    LLMRequest,
    SystemBlock,
    ToolSchema,
    UserMessage,
)


def _mock_sse_client(
    sse_body: str,
    *,
    status_code: int = 200,
    captured: list[dict[str, Any]] | None = None,
) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(
                {
                    "url": str(request.url),
                    "headers": dict(request.headers),
                    "json": json.loads(request.content.decode("utf-8")),
                }
            )
        return httpx.Response(
            status_code=status_code,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _sample_tool() -> ToolSchema:
    return ToolSchema(
        name="read",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    )


def test_deepseek_capped_summary_uses_native_limit_without_spending_it_on_reasoning() -> None:
    request = LLMRequest(model=resolve_model("deepseek/deepseek-flash"), max_output_tokens=384)
    payload = build_completions_payload(request)
    assert payload["max_tokens"] == 384
    assert payload["thinking"] == {"type": "disabled"}
    assert "max_completion_tokens" not in payload
    request.thinking_level = "high"
    assert build_completions_payload(request).get("thinking") != {"type": "disabled"}
    request.model = resolve_model("openai/gpt-4o")
    payload = build_completions_payload(request)
    assert payload["max_completion_tokens"] == 384
    assert "max_tokens" not in payload and "thinking" not in payload


@pytest.mark.asyncio
async def test_openai_completions_stream_tool_calls_and_cache_usage() -> None:
    model = resolve_model("openai/gpt-4o")
    req = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text="You are concise.", cache_breakpoint=CacheBreakpoint(zone="static_prefix"))],
        messages=[UserMessage(content="Read app.py")],
        tools=[_sample_tool()],
        cache_key="sess-123",
    )

    payload = build_completions_payload(req)
    assert payload["prompt_cache_key"] == "sess-123"
    assert payload["stream_options"] == {"include_usage": True}

    sse = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"Let me "},"finish_reason":null}]}',
            "",
            'data: {"choices":[{"delta":{"content":"check."},"finish_reason":null}]}',
            "",
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":"{\\"pa"}}]},"finish_reason":null}]}',
            "",
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\\":\\"app.py\\"}"}}]},"finish_reason":"tool_calls"}]}',
            "",
            'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":800}}}',
            "",
            "data: [DONE]",
            "",
        ]
    )

    captured: list[dict[str, Any]] = []
    async with _mock_sse_client(sse, captured=captured) as client:
        stream = OpenAICompletionsAdapter().stream(req, api_key="test-key", client=client)
        events = [ev async for ev in stream]
        msg = await stream.result()

    assert captured[0]["url"].endswith("/chat/completions")
    assert msg.stop_reason == "tool_use"
    assert msg.text == "Let me check."
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_1"
    assert msg.tool_calls[0].arguments == {"path": "app.py"}
    assert msg.usage.input_tokens == 200
    assert msg.usage.cache_read_tokens == 800
    assert msg.usage.prompt_tokens == 1000
    assert msg.usage.output_tokens == 50
    assert any(ev.type == "done" for ev in events)


@pytest.mark.asyncio
async def test_openai_responses_stream_and_error_contract() -> None:
    model = resolve_model("openai/gpt-4.1")
    req = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text="System instructions")],
        messages=[UserMessage(content="Inspect repo")],
        tools=[_sample_tool()],
        cache_key="sess-resp",
    )
    payload = build_responses_payload(req)
    assert payload["instructions"] == "System instructions"
    assert payload["prompt_cache_key"] == "sess-resp"

    sse = "\n".join(
        [
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Checking..."}',
            "",
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_abc","name":"read","arguments":""}}',
            "",
            'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"path\\":\\"README.md\\"}"}',
            "",
            'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":500,"output_tokens":30,"input_tokens_details":{"cached_tokens":400}}}}',
            "",
        ]
    )
    async with _mock_sse_client(sse) as client:
        stream = OpenAIResponsesAdapter().stream(req, api_key="test-key", client=client)
        msg = await stream.result()

    assert msg.stop_reason == "tool_use"
    assert msg.text == "Checking..."
    assert msg.tool_calls[0].id == "call_abc"
    assert msg.tool_calls[0].arguments == {"path": "README.md"}
    assert msg.usage.input_tokens == 100
    assert msg.usage.cache_read_tokens == 400

    # HTTP error should return stop_reason="error" instead of throwing
    async with _mock_sse_client('{"error":"rate_limited"}', status_code=429) as err_client:
        err_stream = OpenAIResponsesAdapter().stream(req, api_key="test-key", client=err_client)
        err_msg = await err_stream.result()
    assert err_msg.stop_reason == "error"
    assert err_msg.error_message is not None and "429" in err_msg.error_message


@pytest.mark.asyncio
async def test_anthropic_messages_cache_control_and_stream() -> None:
    model = resolve_model("anthropic/claude-sonnet-4-5")
    req = LLMRequest(
        model=model,
        system_blocks=[
            SystemBlock(text="Static system rules", cache_breakpoint=CacheBreakpoint(zone="static_prefix", ttl="short"))
        ],
        messages=[
            UserMessage(
                content="Summarize context",
                cache_breakpoint=CacheBreakpoint(zone="semi_static_boundary", ttl="long"),
            )
        ],
        tools=[_sample_tool()],
    )

    payload = build_anthropic_payload(req)
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    sse = "\n".join(
        [
            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":2000,"cache_creation_input_tokens":300,"output_tokens":0}}}',
            "",
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
            "",
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Plan first"}}',
            "",
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            "",
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}',
            "",
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"main.py\\"}"}}',
            "",
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            "",
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}',
            "",
            'event: message_stop\ndata: {"type":"message_stop"}',
            "",
        ]
    )

    async with _mock_sse_client(sse) as client:
        stream = AnthropicMessagesAdapter().stream(req, api_key="ant-key", client=client)
        msg = await stream.result()

    assert msg.stop_reason == "tool_use"
    assert msg.thinking == "Plan first"
    assert msg.tool_calls[0].id == "toolu_1"
    assert msg.tool_calls[0].arguments == {"path": "main.py"}
    assert msg.usage.input_tokens == 120
    assert msg.usage.cache_read_tokens == 2000
    assert msg.usage.cache_write_tokens == 300
    assert msg.usage.output_tokens == 42
    assert msg.usage.cost.total > 0


@pytest.mark.asyncio
async def test_google_gemini_stream_and_cached_usage() -> None:
    model = resolve_model("google/gemini-2.5-flash")
    req = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text="System rule")],
        messages=[UserMessage(content="Read test.py")],
        tools=[_sample_tool()],
    )
    payload = build_gemini_payload(req)
    assert payload["systemInstruction"]["parts"] == [{"text": "System rule"}]
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "read"

    sse = "\n".join(
        [
            'data: {"candidates":[{"content":{"parts":[{"text":"Opening file."}]}}]}',
            "",
            'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"test.py"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":900,"cachedContentTokenCount":600,"candidatesTokenCount":25,"thoughtsTokenCount":10}}',
            "",
        ]
    )

    captured: list[dict[str, Any]] = []
    async with _mock_sse_client(sse, captured=captured) as client:
        stream = GoogleGeminiAdapter().stream(req, api_key="gem-key", client=client)
        msg = await stream.result()

    assert ":streamGenerateContent?alt=sse" in captured[0]["url"]
    assert msg.stop_reason == "tool_use"
    assert msg.text == "Opening file."
    assert msg.tool_calls[0].name == "read"
    assert msg.tool_calls[0].arguments == {"path": "test.py"}
    assert msg.usage.input_tokens == 300
    assert msg.usage.cache_read_tokens == 600
    assert msg.usage.reasoning_tokens == 10
    assert msg.usage.output_tokens == 25
