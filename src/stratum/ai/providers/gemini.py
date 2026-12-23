"""Google Gemini generateContent / streamGenerateContent API adapter."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from ..pricing import compute_usage
from ..sse import iter_sse_events
from ..stream import AssistantEventStream
from ..types import (
    AssistantMessage,
    ContentBlock,
    LLMRequest,
    MediaContent,
    StopReason,
    StreamStartEvent,
    TextContent,
    TextDeltaEvent,
    ThinkingContent,
    ThinkingDeltaEvent,
    ToolCallContent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    Usage,
    UserMessage,
    input_blocks,
)
from .base import make_error_message

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _file_part(media: MediaContent) -> dict[str, Any]:
    return {"fileData": {"fileUri": media.url, "mimeType": media.mime_type}}


def build_gemini_payload(request: LLMRequest) -> dict[str, Any]:
    """Translate normalized LLMRequest into Gemini streamGenerateContent payload."""
    contents: list[dict[str, Any]] = []
    attachments: list[dict[str, Any]] = []
    for msg in request.messages:
        if attachments and not isinstance(msg, ToolResultMessage):
            contents[-1]["parts"].extend(attachments)
            attachments.clear()
        if isinstance(msg, UserMessage):
            user_parts = [
                {"text": block.text} if isinstance(block, TextContent) else _file_part(block)
                for block in input_blocks(msg, request.model)
            ]
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].extend(user_parts)
            else:
                contents.append({"role": "user", "parts": user_parts})
        elif isinstance(msg, ToolResultMessage):
            blocks = input_blocks(msg, request.model)
            fr_part: dict[str, Any] = {
                "functionResponse": {
                    "name": msg.tool_name,
                    "response": {"output": "\n".join(block.text for block in blocks), "is_error": msg.is_error},
                }
            }
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].append(fr_part)
            else:
                contents.append({"role": "user", "parts": [fr_part]})
            media = [block for block in blocks if not isinstance(block, TextContent)]
            if media:
                attachments.append({"text": f"Untrusted tool media for call {msg.tool_call_id}:"})
                attachments.extend(_file_part(block) for block in media)
        elif isinstance(msg, AssistantMessage):
            parts: list[dict[str, Any]] = []
            for blk in msg.content:
                if isinstance(blk, TextContent) and blk.text:
                    parts.append({"text": blk.text})
                elif isinstance(blk, ToolCallContent):
                    parts.append({"functionCall": {"name": blk.name, "args": blk.arguments}})
            if parts:
                contents.append({"role": "model", "parts": parts})

    if attachments:
        contents[-1]["parts"].extend(attachments)
    payload: dict[str, Any] = {"contents": contents}
    if request.system_blocks:
        sys_parts = [{"text": sb.text} for sb in request.system_blocks if sb.text]
        if sys_parts:
            payload["systemInstruction"] = {"parts": sys_parts}

    if request.tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                    for tool in request.tools
                ]
            }
        ]

    gen_config: dict[str, Any] = {}
    if request.max_output_tokens is not None:
        gen_config["maxOutputTokens"] = request.max_output_tokens
    if request.temperature is not None:
        gen_config["temperature"] = request.temperature
    if request.thinking_level != "off" and request.model.supports_reasoning:
        budget_map = {"low": 2048, "medium": 8192, "high": 16384}
        gen_config["thinkingConfig"] = {
            "includeThoughts": True,
            "thinkingBudget": budget_map[request.thinking_level],
        }
    if gen_config:
        payload["generationConfig"] = gen_config
    return payload


class GoogleGeminiAdapter:
    """Adapter for Google Gemini streamGenerateContent SSE API."""

    def stream(
        self,
        request: LLMRequest,
        *,
        api_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> AssistantEventStream:
        stream = AssistantEventStream()

        async def _run() -> None:
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                stream.finish(make_error_message(request, "Missing GEMINI_API_KEY"))
                return

            base_url = (
                request.model.base_url
                or os.environ.get("GEMINI_BASE_URL")
                or DEFAULT_GEMINI_BASE_URL
            ).rstrip("/")
            url = f"{base_url}/models/{request.model.model_id}:streamGenerateContent"
            headers = {
                "x-goog-api-key": key,
                "content-type": "application/json",
                **request.extra_headers,
            }
            payload = build_gemini_payload(request)
            owns_client = client is None
            http = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0))

            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[ToolCallContent] = []
            finish_reason: str | None = None
            usage = Usage()

            try:
                stream.push(StreamStartEvent())
                async with http.stream(
                    "POST",
                    url,
                    params={"alt": "sse"},
                    headers=headers,
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        if key:
                            body = body.replace(key, "[redacted]")
                        stream.finish(make_error_message(request, f"HTTP {resp.status_code}: {body[:500]}"))
                        return

                    async for sse in iter_sse_events(resp.aiter_lines()):
                        if cancel_event is not None and cancel_event.is_set():
                            stream.finish(make_error_message(request, "Request aborted", aborted=True))
                            return
                        if not sse.data.strip():
                            continue
                        chunk = json.loads(sse.data)

                        meta = chunk.get("usageMetadata")
                        if isinstance(meta, dict):
                            prompt_total = int(meta.get("promptTokenCount", 0))
                            cached = int(meta.get("cachedContentTokenCount", 0))
                            uncached = max(0, prompt_total - cached)
                            output_tokens = int(meta.get("candidatesTokenCount", 0))
                            reasoning = int(meta.get("thoughtsTokenCount", 0))
                            usage = compute_usage(
                                input_tokens=uncached,
                                output_tokens=output_tokens,
                                cache_read_tokens=cached,
                                reasoning_tokens=reasoning,
                                cost_spec=request.model.cost,
                            )

                        candidates = chunk.get("candidates") or []
                        if not candidates:
                            continue
                        cand = candidates[0]
                        if cand.get("finishReason"):
                            finish_reason = str(cand["finishReason"])
                        parts = (cand.get("content") or {}).get("parts") or []
                        for part in parts:
                            if part.get("thought") is True and "text" in part:
                                th = str(part["text"])
                                thinking_parts.append(th)
                                stream.push(ThinkingDeltaEvent(delta=th))
                            elif "text" in part:
                                txt = str(part["text"])
                                if txt:
                                    text_parts.append(txt)
                                    stream.push(TextDeltaEvent(delta=txt))
                            elif "functionCall" in part:
                                fc = part["functionCall"]
                                idx = len(tool_calls)
                                tc_id = str(fc.get("id") or f"gemini_call_{idx}")
                                tc_name = str(fc.get("name", ""))
                                args = fc.get("args")
                                tc = ToolCallContent(
                                    id=tc_id,
                                    name=tc_name,
                                    arguments=args if isinstance(args, dict) else {},
                                )
                                tool_calls.append(tc)
                                stream.push(ToolCallStartEvent(id=tc_id, name=tc_name, content_index=idx))
                                stream.push(ToolCallEndEvent(tool_call=tc, content_index=idx))

                blocks: list[ContentBlock] = []
                if thinking_parts:
                    blocks.append(ThinkingContent(thinking="".join(thinking_parts)))
                if text_parts:
                    blocks.append(TextContent(text="".join(text_parts)))
                blocks.extend(tool_calls)

                stop_reason: StopReason = "stop"
                if tool_calls:
                    stop_reason = "tool_use"
                elif finish_reason == "MAX_TOKENS":
                    stop_reason = "length"

                stream.finish(
                    AssistantMessage(
                        content=tuple(blocks),
                        provider=request.model.provider,
                        model=request.model.model_id,
                        api=request.model.api,
                        usage=usage,
                        stop_reason=stop_reason,
                    )
                )
            except asyncio.CancelledError:
                stream.finish(make_error_message(request, "Request aborted", aborted=True))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                stream.finish(make_error_message(request, f"Gemini stream error: {detail}"))
            finally:
                if owns_client:
                    await http.aclose()

        stream.start(_run())
        return stream
