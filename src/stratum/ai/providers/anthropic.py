"""Anthropic Messages API adapter with explicit prompt-cache breakpoint support."""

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
    CacheBreakpoint,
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
    UserMessage,
    image_blocks,
    input_blocks,
)
from .base import make_error_message

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"


def _cache_control_for(bp: CacheBreakpoint | None, *, retention: str) -> dict[str, Any] | None:
    if bp is None or retention == "none":
        return None
    ctrl: dict[str, Any] = {"type": "ephemeral"}
    if bp.ttl == "long" or retention == "long":
        ctrl["ttl"] = "1h"
    return ctrl


def _input_content(msg: UserMessage | ToolResultMessage, request: LLMRequest) -> list[dict[str, Any]]:
    return [
        {"type": "image", "source": {"type": "url", "url": block.url}}
        if isinstance(block, ImageContent) else block.to_dict()
        for block in input_blocks(msg, request.model)
    ]


def build_anthropic_payload(request: LLMRequest) -> dict[str, Any]:
    """Translate normalized LLMRequest into Anthropic /v1/messages payload."""
    system_blocks: list[dict[str, Any]] = []
    for sb in request.system_blocks:
        if not sb.text:
            continue
        block: dict[str, Any] = {"type": "text", "text": sb.text}
        ctrl = _cache_control_for(sb.cache_breakpoint, retention=request.cache_retention)
        if ctrl is not None:
            block["cache_control"] = ctrl
        system_blocks.append(block)

    messages: list[dict[str, Any]] = []
    for msg in request.messages:
        if isinstance(msg, UserMessage):
            content = _input_content(msg, request)
            ctrl = _cache_control_for(msg.cache_breakpoint, retention=request.cache_retention)
            if ctrl is not None:
                content[-1]["cache_control"] = ctrl
            # Merge adjacent user messages as Anthropic requires alternating roles
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].extend(content)
            else:
                messages.append({"role": "user", "content": content})
        elif isinstance(msg, ToolResultMessage):
            tr_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": _input_content(msg, request) if request.model.supports_images and image_blocks(msg) else input_blocks(msg, request.model)[0].text,
            }
            if msg.is_error:
                tr_block["is_error"] = True
            ctrl = _cache_control_for(msg.cache_breakpoint, retention=request.cache_retention)
            if ctrl is not None:
                tr_block["cache_control"] = ctrl
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].append(tr_block)
            else:
                messages.append({"role": "user", "content": [tr_block]})
        elif isinstance(msg, AssistantMessage):
            blocks: list[dict[str, Any]] = []
            for blk in msg.content:
                if isinstance(blk, ThinkingContent):
                    tb: dict[str, Any] = {"type": "thinking", "thinking": blk.thinking}
                    if blk.signature:
                        tb["signature"] = blk.signature
                    blocks.append(tb)
                elif isinstance(blk, TextContent):
                    if blk.text:
                        blocks.append({"type": "text", "text": blk.text})
                elif isinstance(blk, ToolCallContent):
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": blk.id,
                            "name": blk.name,
                            "input": blk.arguments,
                        }
                    )
            if blocks:
                messages.append({"role": "assistant", "content": blocks})

    payload: dict[str, Any] = {
        "model": request.model.model_id,
        "max_tokens": request.max_output_tokens or request.model.max_output_tokens,
        "messages": messages,
        "stream": True,
    }
    if system_blocks:
        payload["system"] = system_blocks
    if request.tools:
        tool_defs: list[dict[str, Any]] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in request.tools
        ]
        # Place static prefix cache breakpoint on the final tool schema when enabled
        if request.cache_retention != "none" and any(sb.cache_breakpoint for sb in request.system_blocks):
            tool_defs[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = tool_defs
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.thinking_level != "off" and request.model.supports_reasoning:
        budget_map = {"low": 2048, "medium": 8192, "high": 16384}
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget_map[request.thinking_level]}
    return payload


class AnthropicMessagesAdapter:
    """Adapter for Anthropic Messages streaming API."""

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
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                stream.finish(make_error_message(request, "Missing ANTHROPIC_API_KEY"))
                return

            base_url = (
                request.model.base_url
                or os.environ.get("ANTHROPIC_BASE_URL")
                or DEFAULT_ANTHROPIC_BASE_URL
            ).rstrip("/")
            url = f"{base_url}/v1/messages"
            headers = {
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
                **request.extra_headers,
            }
            payload = build_anthropic_payload(request)
            owns_client = client is None
            http = client or httpx.AsyncClient(
                timeout=httpx.Timeout(300.0 if request.model.supports_reasoning else 180.0, connect=30.0)
            )

            blocks_state: dict[int, dict[str, Any]] = {}
            input_tokens = 0
            output_tokens = 0
            cache_read = 0
            cache_write = 0
            raw_stop_reason: str | None = None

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
                        if not sse.data.strip():
                            continue
                        event = json.loads(sse.data)
                        ev_type = event.get("type") or sse.event

                        if ev_type == "message_start":
                            msg_usage = (event.get("message") or {}).get("usage") or {}
                            input_tokens = int(msg_usage.get("input_tokens", 0))
                            cache_read = int(msg_usage.get("cache_read_input_tokens", 0))
                            cache_write = int(msg_usage.get("cache_creation_input_tokens", 0))
                            output_tokens = int(msg_usage.get("output_tokens", 0))

                        elif ev_type == "content_block_start":
                            idx = int(event.get("index", 0))
                            blk = event.get("content_block") or {}
                            blk_type = blk.get("type")
                            if blk_type == "text":
                                blocks_state[idx] = {"type": "text", "text": str(blk.get("text", ""))}
                            elif blk_type == "thinking":
                                blocks_state[idx] = {
                                    "type": "thinking",
                                    "thinking": str(blk.get("thinking", "")),
                                    "signature": blk.get("signature"),
                                }
                            elif blk_type == "tool_use":
                                tc_id = str(blk.get("id", f"toolu_{idx}"))
                                tc_name = str(blk.get("name", ""))
                                blocks_state[idx] = {
                                    "type": "tool_call",
                                    "id": tc_id,
                                    "name": tc_name,
                                    "json_buf": "",
                                    "input": blk.get("input") if isinstance(blk.get("input"), dict) else {},
                                }
                                stream.push(ToolCallStartEvent(id=tc_id, name=tc_name, content_index=idx))

                        elif ev_type == "content_block_delta":
                            idx = int(event.get("index", 0))
                            delta = event.get("delta") or {}
                            d_type = delta.get("type")
                            state = blocks_state.get(idx)
                            if state is None:
                                continue
                            if d_type == "text_delta":
                                txt = str(delta.get("text", ""))
                                state["text"] += txt
                                stream.push(TextDeltaEvent(delta=txt, content_index=idx))
                            elif d_type == "thinking_delta":
                                th = str(delta.get("thinking", ""))
                                state["thinking"] += th
                                stream.push(ThinkingDeltaEvent(delta=th, content_index=idx))
                            elif d_type == "signature_delta":
                                state["signature"] = str(delta.get("signature", ""))
                            elif d_type == "input_json_delta":
                                partial = str(delta.get("partial_json", ""))
                                state["json_buf"] += partial
                                stream.push(ToolCallDeltaEvent(delta=partial, content_index=idx))

                        elif ev_type == "content_block_stop":
                            idx = int(event.get("index", 0))
                            state = blocks_state.get(idx)
                            if state and state["type"] == "tool_call":
                                raw_json = state["json_buf"]
                                if raw_json.strip():
                                    try:
                                        parsed = json.loads(raw_json)
                                        args = parsed if isinstance(parsed, dict) else {"value": parsed}
                                    except json.JSONDecodeError:
                                        args = {"_raw": raw_json}
                                else:
                                    args = state["input"]
                                tc = ToolCallContent(id=state["id"], name=state["name"], arguments=args)
                                state["tool_call"] = tc
                                stream.push(ToolCallEndEvent(tool_call=tc, content_index=idx))

                        elif ev_type == "message_delta":
                            delta = event.get("delta") or {}
                            if delta.get("stop_reason"):
                                raw_stop_reason = str(delta["stop_reason"])
                            delta_usage = event.get("usage") or {}
                            if "output_tokens" in delta_usage:
                                output_tokens = int(delta_usage["output_tokens"])

                        elif ev_type == "error":
                            err = event.get("error") or {}
                            stream.finish(make_error_message(request, str(err.get("message") or event)))
                            return

                blocks: list[ContentBlock] = []
                has_tools = False
                for idx in sorted(blocks_state):
                    state = blocks_state[idx]
                    if state["type"] == "thinking":
                        blocks.append(ThinkingContent(thinking=state["thinking"], signature=state.get("signature")))
                    elif state["type"] == "text":
                        blocks.append(TextContent(text=state["text"]))
                    elif state["type"] == "tool_call":
                        has_tools = True
                        tc = state.get("tool_call") or ToolCallContent(
                            id=state["id"],
                            name=state["name"],
                            arguments=state["input"],
                        )
                        blocks.append(tc)

                stop_reason: StopReason = "stop"
                if has_tools or raw_stop_reason == "tool_use":
                    stop_reason = "tool_use"
                elif raw_stop_reason == "max_tokens":
                    stop_reason = "length"

                usage = compute_usage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    cost_spec=request.model.cost,
                )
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
                stream.finish(make_error_message(request, f"Anthropic messages error: {detail}"))
            finally:
                if owns_client:
                    await http.aclose()

        stream.start(_run())
        return stream
