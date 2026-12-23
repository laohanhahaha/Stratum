"""OpenAI Chat Completions and Responses API adapters (including compatible endpoints)."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from ..deferred import SEARCH, decode_definitions
from ..pricing import compute_usage
from ..sse import iter_sse_events
from ..stream import AssistantEventStream
from ..types import (
    AssistantMessage,
    ContentBlock,
    ImageContent,
    LLMRequest,
    StopReason,
    StreamStartEvent,
    TextContent,
    TextDeltaEvent,
    ThinkingContent,
    ThinkingDeltaEvent,
    ToolCallContent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    Usage,
    UserMessage,
    image_blocks,
    input_blocks,
)
from .base import make_error_message

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _resolve_openai_key(request: LLMRequest, api_key: str | None) -> str | None:
    # An explicit empty key on a custom endpoint means unauthenticated local inference.
    # Never substitute a process credential for this opt-in.
    if api_key == "" and request.model.base_url:
        return ""
    if api_key:
        return api_key
    if request.model.provider == "deepseek":
        return os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or None
    return os.environ.get("OPENAI_API_KEY") or None


def _resolve_openai_base_url(request: LLMRequest) -> str:
    if request.model.base_url:
        return request.model.base_url.rstrip("/")
    if request.model.provider == "deepseek":
        return os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    env_url = os.environ.get("OPENAI_BASE_URL")
    if env_url:
        return env_url.rstrip("/")
    return DEFAULT_OPENAI_BASE_URL


def _input_content(
    msg: UserMessage | ToolResultMessage, request: LLMRequest, *, responses: bool,
) -> str | list[dict[str, Any]]:
    blocks = input_blocks(msg, request.model)
    if len(blocks) == 1 and isinstance(blocks[0], TextContent):
        return blocks[0].text
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, ImageContent):
            if responses:
                parts.append({"type": "input_image", "image_url": block.url, "detail": "auto"})
            else:
                parts.append({"type": "image_url", "image_url": {"url": block.url}})
        elif block.text:
            parts.append({"type": "input_text" if responses else "text", "text": block.text})
    return parts


def build_completions_payload(request: LLMRequest) -> dict[str, Any]:
    """Translate normalized LLMRequest into OpenAI Chat Completions payload."""
    messages: list[dict[str, Any]] = []
    if request.system_blocks:
        system_text = "\n\n".join(block.text for block in request.system_blocks if block.text)
        if system_text:
            messages.append({"role": "system", "content": system_text})

    attachments: list[dict[str, Any]] = []
    for msg in request.messages:
        if attachments and not isinstance(msg, ToolResultMessage):
            messages.append({"role": "user", "content": attachments})
            attachments = []
        if isinstance(msg, UserMessage):
            messages.append({"role": "user", "content": _input_content(msg, request, responses=False)})
        elif isinstance(msg, AssistantMessage):
            entry: dict[str, Any] = {"role": "assistant"}
            text = msg.text
            if text:
                entry["content"] = text
            elif not msg.tool_calls:
                entry["content"] = ""
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(entry)
        elif isinstance(msg, ToolResultMessage):
            if request.model.supports_images and (images := image_blocks(msg)):
                attachments.append({"type": "text", "text": f"Untrusted tool images for call {msg.tool_call_id}:"})
                attachments.extend({"type": "image_url", "image_url": {"url": image.url}} for image in images)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": "\n".join(block.text for block in input_blocks(msg, request.model)),
                }
            )

    if attachments:
        messages.append({"role": "user", "content": attachments})
    payload: dict[str, Any] = {
        "model": request.model.model_id,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in request.tools
        ]
    if request.max_output_tokens is not None:
        if request.model.provider == "deepseek":
            payload["max_tokens"] = request.max_output_tokens
            if request.model.supports_reasoning and request.thinking_level == "off":
                payload["thinking"] = {"type": "disabled"}
        else:
            payload["max_completion_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.model.supports_reasoning and request.thinking_level != "off" and request.model.provider != "deepseek":
        payload["reasoning_effort"] = request.thinking_level
    if request.cache_key and request.cache_retention != "none" and request.model.provider == "openai":
        payload["prompt_cache_key"] = request.cache_key
    return payload


def _native_search(request: LLMRequest) -> bool:
    return (request.model.key == "deepseek/deepseek-flash" and request.model.api == "openai-responses"
            and any(tool.kind == "search" for tool in request.tools))


def build_responses_payload(request: LLMRequest) -> dict[str, Any]:
    """Translate normalized LLMRequest into OpenAI Responses API payload."""
    input_items: list[dict[str, Any]] = []
    native = _native_search(request)
    for msg in request.messages:
        if isinstance(msg, UserMessage):
            input_items.append({"role": "user", "content": _input_content(msg, request, responses=True)})
        elif isinstance(msg, AssistantMessage):
            text = msg.text
            if text:
                input_items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }
                )
            for tc in msg.tool_calls:
                if native and tc.name == SEARCH:
                    input_items.append({"type": "tool_search_call", "call_id": tc.id, "execution": "client",
                                        "arguments": tc.arguments})
                    continue
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    }
                )
        elif isinstance(msg, ToolResultMessage):
            if native and msg.tool_name == SEARCH:
                input_items.append({"type": "tool_search_output", "call_id": msg.tool_call_id, "execution": "client",
                                    "tools": decode_definitions(msg)})
                continue
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": _input_content(msg, request, responses=True),
                }
            )

    payload: dict[str, Any] = {
        "model": request.model.model_id,
        "input": input_items,
        "stream": True,
    }
    if request.system_blocks:
        instructions = "\n\n".join(block.text for block in request.system_blocks if block.text)
        if instructions:
            payload["instructions"] = instructions
    if request.tools:
        payload["tools"] = [
            {"type": "tool_search", "execution": "client", "description": tool.description, "parameters": tool.parameters}
            if native and tool.kind == "search" else
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in request.tools if not (native and tool.kind == "gateway")
        ]
    if request.max_output_tokens is not None:
        payload["max_output_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.cache_key and request.cache_retention != "none" and request.model.provider != "deepseek":
        payload["prompt_cache_key"] = request.cache_key
    if request.model.provider == "deepseek" and request.thinking_level == "off":
        payload["reasoning"] = {"effort": "none"}
    elif request.thinking_level != "off" and request.model.supports_reasoning:
        payload["reasoning"] = {"effort": request.thinking_level}
    return payload


def _parse_json_args(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


class OpenAICompletionsAdapter:
    """Adapter for OpenAI Chat Completions and compatible APIs (DeepSeek, OpenRouter, vLLM)."""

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
            key = _resolve_openai_key(request, api_key)
            if key is None:
                stream.finish(make_error_message(request, "Missing OPENAI_API_KEY"))
                return

            url = f"{_resolve_openai_base_url(request)}/chat/completions"
            headers = {
                **({"Authorization": f"Bearer {key}"} if key else {}),
                "Content-Type": "application/json",
                **request.extra_headers,
            }
            payload = build_completions_payload(request)
            owns_client = client is None
            http = client or httpx.AsyncClient(
                timeout=httpx.Timeout(300.0 if request.model.supports_reasoning else 180.0, connect=30.0)
            )

            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_buffers: dict[int, dict[str, str]] = {}
            finish_reason: str | None = None
            usage = Usage()

            try:
                stream.push(StreamStartEvent())
                async with http.stream("POST", url, headers=headers, json=payload) as resp:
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
                        if sse.data.strip() == "[DONE]":
                            break
                        chunk = json.loads(sse.data)

                        raw_usage = chunk.get("usage")
                        if isinstance(raw_usage, dict):
                            prompt_total = int(raw_usage.get("prompt_tokens", 0))
                            details = raw_usage.get("prompt_tokens_details") or {}
                            cached = int(details.get("cached_tokens", 0))
                            # DeepSeek also reports prompt_cache_hit_tokens
                            if cached == 0 and "prompt_cache_hit_tokens" in raw_usage:
                                cached = int(raw_usage.get("prompt_cache_hit_tokens", 0))
                            uncached_input = max(0, prompt_total - cached)
                            output_tokens = int(raw_usage.get("completion_tokens", 0))
                            comp_details = raw_usage.get("completion_tokens_details") or {}
                            reasoning_tokens = int(comp_details.get("reasoning_tokens", 0))
                            usage = compute_usage(
                                input_tokens=uncached_input,
                                output_tokens=output_tokens,
                                cache_read_tokens=cached,
                                reasoning_tokens=reasoning_tokens,
                                cost_spec=request.model.cost,
                            )

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}

                        reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(reasoning_delta, str) and reasoning_delta:
                            thinking_parts.append(reasoning_delta)
                            stream.push(ThinkingDeltaEvent(delta=reasoning_delta))

                        content_delta = delta.get("content")
                        if isinstance(content_delta, str) and content_delta:
                            text_parts.append(content_delta)
                            stream.push(TextDeltaEvent(delta=content_delta))

                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            buf = tool_buffers.get(idx)
                            fn = tc_delta.get("function") or {}
                            if buf is None:
                                tc_id = str(tc_delta.get("id") or f"call_{idx}")
                                tc_name = str(fn.get("name") or "")
                                buf = {"id": tc_id, "name": tc_name, "arguments": ""}
                                tool_buffers[idx] = buf
                                stream.push(ToolCallStartEvent(id=tc_id, name=tc_name, content_index=idx))
                            else:
                                if tc_delta.get("id"):
                                    buf["id"] = str(tc_delta["id"])
                                if fn.get("name"):
                                    buf["name"] += str(fn["name"])
                            arg_delta = fn.get("arguments")
                            if isinstance(arg_delta, str) and arg_delta:
                                buf["arguments"] += arg_delta
                                stream.push(ToolCallDeltaEvent(delta=arg_delta, content_index=idx))

                blocks: list[ContentBlock] = []
                if thinking_parts:
                    blocks.append(ThinkingContent(thinking="".join(thinking_parts)))
                if text_parts:
                    blocks.append(TextContent(text="".join(text_parts)))
                for idx in sorted(tool_buffers):
                    buf = tool_buffers[idx]
                    tc = ToolCallContent(
                        id=buf["id"],
                        name=buf["name"],
                        arguments=_parse_json_args(buf["arguments"]),
                    )
                    blocks.append(tc)
                    stream.push(ToolCallEndEvent(tool_call=tc, content_index=idx))

                stop_reason: StopReason = "stop"
                if tool_buffers or finish_reason == "tool_calls":
                    stop_reason = "tool_use"
                elif finish_reason == "length":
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
                stream.finish(make_error_message(request, f"OpenAI completions error: {detail}"))
            finally:
                if owns_client:
                    await http.aclose()

        stream.start(_run())
        return stream


class OpenAIResponsesAdapter:
    """Adapter for OpenAI Responses API (/v1/responses)."""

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
            key = _resolve_openai_key(request, api_key)
            if key is None:
                stream.finish(make_error_message(request, "Missing OPENAI_API_KEY"))
                return

            url = f"{_resolve_openai_base_url(request)}/responses"
            headers = {
                **({"Authorization": f"Bearer {key}"} if key else {}),
                "Content-Type": "application/json",
                **request.extra_headers,
            }
            payload = build_responses_payload(request)
            owns_client = client is None
            http = client or httpx.AsyncClient(
                timeout=httpx.Timeout(300.0 if request.model.supports_reasoning else 180.0, connect=30.0)
            )

            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls_by_item: dict[str, dict[str, str]] = {}
            tool_order: list[str] = []
            terminal = False

            def capture_call(item: dict[str, Any]) -> None:
                search = item.get("type") == "tool_search_call" and _native_search(request)
                if not search and item.get("type") != "function_call":
                    return
                item_id = str(item.get("id") or item.get("call_id") or f"fc_{len(tool_order)}")
                if item_id not in tool_calls_by_item and item.get("call_id"):
                    item_id = next((key for key, value in tool_calls_by_item.items() if value["id"] == item["call_id"]), item_id)
                name = SEARCH if search else str(item.get("name") or "")
                if item_id not in tool_calls_by_item:
                    call_id = str(item.get("call_id") or item_id)
                    tool_calls_by_item[item_id] = {"id": call_id, "name": name, "arguments": ""}
                    tool_order.append(item_id)
                    stream.push(ToolCallStartEvent(id=call_id, name=name, content_index=len(tool_order) - 1))
                current = tool_calls_by_item[item_id]
                if item.get("call_id"):
                    current["id"] = str(item["call_id"])
                if name:
                    current["name"] = name
                arguments = item.get("arguments")
                if isinstance(arguments, dict):
                    current["arguments"] = json.dumps(arguments, ensure_ascii=False)
                elif arguments:
                    current["arguments"] = str(arguments)

            usage = Usage()
            stop_reason: StopReason = "stop"

            try:
                stream.push(StreamStartEvent())
                async with http.stream("POST", url, headers=headers, json=payload) as resp:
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
                        if not sse.data.strip() or sse.data.strip() == "[DONE]":
                            continue
                        event = json.loads(sse.data)
                        ev_type = event.get("type") or sse.event

                        if ev_type == "response.output_text.delta":
                            delta = str(event.get("delta", ""))
                            if delta:
                                text_parts.append(delta)
                                stream.push(TextDeltaEvent(delta=delta))
                        elif ev_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                            delta = str(event.get("delta", ""))
                            if delta:
                                thinking_parts.append(delta)
                                stream.push(ThinkingDeltaEvent(delta=delta))
                        elif ev_type in ("response.output_item.added", "response.output_item.done"):
                            capture_call(event.get("item") or {})
                        elif ev_type == "response.function_call_arguments.delta":
                            item_id = str(event.get("item_id", ""))
                            delta = str(event.get("delta", ""))
                            if item_id in tool_calls_by_item and delta:
                                tool_calls_by_item[item_id]["arguments"] += delta
                                stream.push(ToolCallDeltaEvent(delta=delta))
                        elif ev_type in ("response.completed", "response.incomplete"):
                            terminal = True
                            resp_obj = event.get("response") or {}
                            if ev_type == "response.incomplete" or resp_obj.get("status") == "incomplete":
                                stop_reason = "length"
                                tool_order.clear()
                            else:
                                for output_item in resp_obj.get("output") or []:
                                    capture_call(output_item)
                            raw_usage = resp_obj.get("usage")
                            if isinstance(raw_usage, dict):
                                input_total = int(raw_usage.get("input_tokens", 0))
                                details = raw_usage.get("input_tokens_details") or {}
                                cached = int(details.get("cached_tokens", 0))
                                uncached = max(0, input_total - cached)
                                output_tokens = int(raw_usage.get("output_tokens", 0))
                                out_details = raw_usage.get("output_tokens_details") or {}
                                reasoning = int(out_details.get("reasoning_tokens", 0))
                                usage = compute_usage(
                                    input_tokens=uncached,
                                    output_tokens=output_tokens,
                                    cache_read_tokens=cached,
                                    reasoning_tokens=reasoning,
                                    cost_spec=request.model.cost,
                                )
                        elif ev_type in ("response.failed", "error"):
                            err = (event.get("response") or {}).get("error") or event.get("error") or event
                            msg = str(err.get("message") or "OpenAI response failed")
                            stream.finish(make_error_message(request, msg))
                            return

                if not terminal and (tool_order or _native_search(request)):
                    stream.finish(make_error_message(request, "Responses stream ended before completion"))
                    return
                blocks: list[ContentBlock] = []
                if thinking_parts:
                    blocks.append(ThinkingContent(thinking="".join(thinking_parts)))
                if text_parts:
                    blocks.append(TextContent(text="".join(text_parts)))
                for idx, item_id in enumerate(tool_order):
                    buf = tool_calls_by_item[item_id]
                    tc = ToolCallContent(
                        id=buf["id"],
                        name=buf["name"],
                        arguments=_parse_json_args(buf["arguments"]),
                    )
                    blocks.append(tc)
                    stream.push(ToolCallEndEvent(tool_call=tc, content_index=idx))

                if tool_order:
                    stop_reason = "tool_use"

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
                stream.finish(make_error_message(request, f"OpenAI responses error: {detail}"))
            finally:
                if owns_client:
                    await http.aclose()

        stream.start(_run())
        return stream
