"""Persist tool definitions as ordinary, budgeted search results in message history."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .types import LLMMessage, ToolResultMessage

SEARCH = "search_capabilities"
INVOKE = "invoke_capability"


def encode_definitions(definitions: Sequence[dict[str, Any]]) -> str:
    return json.dumps(list(definitions), ensure_ascii=False, separators=(",", ":"))


def encode_search_result(
    definitions: Sequence[dict[str, Any]],
    *,
    skills: Sequence[dict[str, Any]] = (),
    mcp_servers: Sequence[dict[str, Any]] = (),
) -> str:
    """Encode search output as a plain definition list when only tools matched, or a structured envelope."""
    if not skills and not mcp_servers:
        return encode_definitions(definitions)
    payload: dict[str, Any] = {"tools": list(definitions)}
    if skills:
        payload["skills"] = list(skills)
    if mcp_servers:
        payload["mcp_servers"] = list(mcp_servers)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def decode_definitions(result: ToolResultMessage) -> list[dict[str, Any]]:
    if result.tool_name != SEARCH or result.is_error or result.details.get("truncated"):
        return []
    if not result.details.get("loaded_tools"):
        return []
    try:
        parsed = json.loads(result.text)
    except (ValueError, RecursionError):
        return []
    items = parsed.get("tools") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list) or not all(
        isinstance(item, dict) and item.get("type") == "function" and isinstance(item.get("name"), str)
        and isinstance(item.get("parameters"), dict) and isinstance(item.get("description"), str)
        for item in items
    ):
        return []
    return items if [item["name"] for item in items] == result.details["loaded_tools"] else []


def loaded_definitions(history: Sequence[LLMMessage]) -> dict[str, dict[str, Any]]:
    return {
        definition["name"]: definition
        for message in history if isinstance(message, ToolResultMessage) and message.tool_name == SEARCH
        for definition in decode_definitions(message)
    }
