"""Provider routing registry for stratum.ai."""

from __future__ import annotations

import asyncio

import httpx

from .providers.anthropic import AnthropicMessagesAdapter
from .providers.base import ProviderAdapter, make_error_message
from .providers.gemini import GoogleGeminiAdapter
from .providers.openai_compat import OpenAICompletionsAdapter, OpenAIResponsesAdapter
from .stream import AssistantEventStream
from .types import ApiType, LLMRequest


class ProviderRegistry:
    """Maps normalized ApiType strings to concrete ProviderAdapter instances."""

    def __init__(self) -> None:
        self._adapters: dict[str, ProviderAdapter] = {
            "openai-completions": OpenAICompletionsAdapter(),
            "openai-responses": OpenAIResponsesAdapter(),
            "anthropic-messages": AnthropicMessagesAdapter(),
            "google-genai": GoogleGeminiAdapter(),
        }

    def register(self, api: ApiType | str, adapter: ProviderAdapter) -> None:
        self._adapters[api] = adapter

    def get(self, api: ApiType | str) -> ProviderAdapter | None:
        return self._adapters.get(api)

    def stream(
        self,
        request: LLMRequest,
        *,
        api_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> AssistantEventStream:
        adapter = self._adapters.get(request.model.api)
        if adapter is None:
            stream = AssistantEventStream()
            stream.finish(make_error_message(request, f"No provider registered for api={request.model.api!r}"))
            return stream
        return adapter.stream(request, api_key=api_key, cancel_event=cancel_event, client=client)


DEFAULT_REGISTRY = ProviderRegistry()


def stream_llm(
    request: LLMRequest,
    *,
    registry: ProviderRegistry | None = None,
    api_key: str | None = None,
    cancel_event: asyncio.Event | None = None,
    client: httpx.AsyncClient | None = None,
) -> AssistantEventStream:
    reg = registry or DEFAULT_REGISTRY
    return reg.stream(request, api_key=api_key, cancel_event=cancel_event, client=client)
