"""Apply explicit exact-text forgetting to outbound session and summary requests."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from typing import Any

import httpx

from stratum.ai.providers.base import ProviderAdapter
from stratum.ai.registry import ProviderRegistry
from stratum.ai.stream import AssistantEventStream
from stratum.ai.types import LLMMessage, LLMRequest, TextContent, ThinkingContent, ToolCallContent
from stratum.memory import ProjectMemory


class MemoryRegistry(ProviderRegistry):
    """Session-local view. The shared registry and persisted messages remain unchanged."""

    def __init__(self, base: ProviderRegistry, memory: ProjectMemory) -> None:
        self.base = base
        self.memory = memory
        self._rules: dict[int, set[bytes]] = {}
        self._clean: set[bytes] = set()

    def register(self, api: str, adapter: ProviderAdapter) -> None:
        self.base.register(api, adapter)

    def get(self, api: str) -> ProviderAdapter | None:
        return self.base.get(api)

    def _filter(self, text: str) -> str:
        fingerprint = hashlib.sha256(text.encode()).digest()
        if fingerprint in self._clean:
            return text
        ranges = []
        for size, digests in self._rules.items():
            for start in range(len(text) - size + 1):
                if hashlib.sha256(text[start : start + size].encode()).digest() in digests:
                    ranges.append((start, start + size))
        if not ranges:
            if len(self._clean) >= 4096:
                self._clean.clear()
            self._clean.add(fingerprint)
            return text
        parts = []
        cursor = 0
        for start, end in sorted(ranges):
            if start >= cursor:
                parts.extend((text[cursor:start], "[redacted]"))
            cursor = max(cursor, end)
        return "".join(parts) + text[cursor:]

    def _arguments(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._filter(value)
        if isinstance(value, dict):
            return {k: self._arguments(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._arguments(v) for v in value]
        return value

    def _message(self, msg: LLMMessage) -> LLMMessage:
        if isinstance(msg.content, str):
            return replace(msg, content=self._filter(msg.content))
        blocks = []
        for block in msg.content:
            if isinstance(block, TextContent):
                block = replace(block, text=self._filter(block.text))
            elif isinstance(block, ThinkingContent):
                if self._filter(block.thinking) != block.thinking:
                    block = TextContent("[redacted]")
            elif isinstance(block, ToolCallContent):
                block = replace(block, arguments=self._arguments(block.arguments))
            blocks.append(block)
        return replace(msg, content=tuple(blocks))

    def stream(
        self,
        request: LLMRequest,
        *,
        api_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> AssistantEventStream:
        rules = self.memory.redactions()
        if rules != self._rules:
            self._rules = rules
            self._clean.clear()
        if rules:
            request = replace(
                request,
                messages=[self._message(m) for m in request.messages],
                system_blocks=[
                    replace(b, text=self._filter(b.text)) for b in request.system_blocks
                ],
            )
        return self.base.stream(request, api_key=api_key, cancel_event=cancel_event, client=client)
