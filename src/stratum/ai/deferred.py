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


def decode_definitions(result: ToolResultMessage) -> list[dict[str, Any]]:
    if result.tool_name != SEARCH or result.is_error or result.details.get("truncated"):
        return []
    if not result.details.get("loaded_tools"):
        return []
    try:
        items = json.loads(result.text)
    except (ValueError, RecursionError):
        return []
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
