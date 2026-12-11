"""Exponential backoff retry and fallback-model wrapper for LLM provider calls."""

from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace

import httpx

from .registry import ProviderRegistry
from .stream import AssistantEventStream
from .types import (
    AssistantMessage,
    AssistantStreamEvent,
    DoneEvent,
    ErrorEvent,
    LLMRequest,
    ModelSpec,
)

HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b")
TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "connecterror",
    "readerror",
    "writeerror",
    "remoteprotocolerror",
    "protocolerror",
    "temporarily unavailable",
    "server disconnected",
    "incomplete chunked read",
    "broken pipe",
    "reset by peer",
)


@dataclass(frozen=True, slots=True)
class RetryConfig:
    max_retries: int = 3
    base_delay_sec: float = 0.5
    max_delay_sec: float = 15.0
    jitter_ratio: float = 0.1
    retryable_status_codes: tuple[int, ...] = (429, 500, 502, 503, 504)


def is_retryable_message(message: AssistantMessage, config: RetryConfig) -> bool:
    """Return True only for transient HTTP (429/5xx) or network errors, never 4xx auth/schema errors."""
    if message.stop_reason != "error":
        return False
    err = (message.error_message or "").strip()
    if not err:
        return False
    m = HTTP_STATUS_RE.search(err)
    if m is not None:
        return int(m.group(1)) in config.retryable_status_codes
    lowered = err.lower()
    return any(marker in lowered for marker in TRANSIENT_MARKERS)


def compute_backoff_delay(attempt_index: int, config: RetryConfig) -> float:
    raw = min(config.max_delay_sec, config.base_delay_sec * (2**attempt_index))
    if config.jitter_ratio > 0:
        jitter = raw * config.jitter_ratio * random.random()
        return min(config.max_delay_sec, raw + jitter)
    return raw


SleepFn = Callable[[float], Awaitable[None]]


def stream_with_retry(
    registry: ProviderRegistry,
    request: LLMRequest,
    *,
    retry_config: RetryConfig | None = None,
    fallback_models: Sequence[ModelSpec] = (),
    api_key: str | None = None,
    cancel_event: asyncio.Event | None = None,
    client: httpx.AsyncClient | None = None,
    sleep_fn: SleepFn = asyncio.sleep,
) -> AssistantEventStream:
    """
    Execute an LLM streaming request with bounded exponential backoff retries and optional
    fallback models. Buffers non-terminal events per attempt only until first failure/success
    boundary so retried failures never pollute caller streams with duplicate deltas.
    """
    cfg = retry_config or RetryConfig()
    models_to_try = [request.model, *fallback_models]
    out_stream = AssistantEventStream()

    async def _run() -> None:
        last_message: AssistantMessage | None = None

        for model_spec in models_to_try:
            current_req = replace(request, model=model_spec)
            for attempt in range(cfg.max_retries + 1):
                if cancel_event is not None and cancel_event.is_set():
                    out_stream.finish(
                        AssistantMessage(
                            content=(),
                            provider=model_spec.provider,
                            model=model_spec.model_id,
                            api=model_spec.api,
                            stop_reason="aborted",
                            error_message="Request aborted",
                        )
                    )
                    return

                inner = registry.stream(
                    current_req,
                    api_key=api_key,
                    cancel_event=cancel_event,
                    client=client,
                )
                buffered: list[AssistantStreamEvent] = []
                async for ev in inner:
                    if not isinstance(ev, (DoneEvent, ErrorEvent)):
                        buffered.append(ev)

                msg = await inner.result()
                last_message = msg

                if msg.stop_reason != "error":
                    for ev in buffered:
                        out_stream.push(ev)
                    out_stream.finish(msg)
                    return

                retryable = is_retryable_message(msg, cfg)
                if retryable and attempt < cfg.max_retries:
                    delay = compute_backoff_delay(attempt, cfg)
                    await sleep_fn(delay)
                    continue
                # Non-retryable error (e.g., 400/401) stops immediately unless fallback is allowed on retryable exhaustion
                if not retryable:
                    out_stream.finish(msg)
                    return
                break  # move to next fallback model if available

        assert last_message is not None
        out_stream.finish(last_message)

    asyncio.get_running_loop().create_task(_run())
    return out_stream
