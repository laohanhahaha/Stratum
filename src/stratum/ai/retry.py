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


@dataclass(frozen=True, slots=True)
class RetryAttemptEvent:
    """Telemetry emitted whenever stream_with_retry retries a transient failure or switches fallback."""

    attempt: int
    model_key: str
    error_message: str
    retryable: bool
    delay_sec: float = 0.0
    switched_fallback: bool = False
    next_model_key: str | None = None


RetryObserver = Callable[[RetryAttemptEvent], None]
FallbackGuard = Callable[[LLMRequest], bool]


def stream_with_retry(
    registry: ProviderRegistry,
    request: LLMRequest,
    *,
    retry_config: RetryConfig | None = None,
    fallback_models: Sequence[ModelSpec] = (),
    fallback_guard: FallbackGuard | None = None,
    api_key: str | None = None,
    cancel_event: asyncio.Event | None = None,
    client: httpx.AsyncClient | None = None,
    sleep_fn: SleepFn = asyncio.sleep,
    on_retry: RetryObserver | None = None,
) -> AssistantEventStream:
    """
    Execute an LLM streaming request with bounded exponential backoff retries and optional
    fallback models. Buffers non-terminal events per attempt only until first failure/success
    boundary so retried failures never pollute caller streams with duplicate deltas.
    A fallback guard may adjust a candidate's output limit or return False to skip it.
    """
    cfg = retry_config or RetryConfig()
    models_to_try = [request.model, *fallback_models]
    out_stream = AssistantEventStream()

    async def _run() -> None:
        last_message: AssistantMessage | None = None
        last_model = request.model

        for model_spec in models_to_try:
            current_req = replace(request, model=model_spec)
            if last_message is not None:
                if fallback_guard is not None and not fallback_guard(current_req):
                    continue
                if on_retry is not None:
                    on_retry(
                        RetryAttemptEvent(
                            attempt=cfg.max_retries + 1,
                            model_key=last_model.key,
                            error_message=last_message.error_message or "",
                            retryable=True,
                            switched_fallback=True,
                            next_model_key=model_spec.key,
                        )
                    )
            last_model = model_spec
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
                try:
                    async for ev in inner:
                        if not isinstance(ev, (DoneEvent, ErrorEvent)):
                            buffered.append(ev)
                except asyncio.CancelledError:
                    await inner.aclose()
                    raise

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
                    if on_retry is not None:
                        on_retry(
                            RetryAttemptEvent(
                                attempt=attempt + 1,
                                model_key=model_spec.key,
                                error_message=msg.error_message or "",
                                retryable=True,
                                delay_sec=delay,
                            )
                        )
                    await sleep_fn(delay)
                    continue
                # Non-retryable error (e.g., 400/401) stops immediately unless fallback is allowed on retryable exhaustion
                if not retryable:
                    out_stream.finish(msg)
                    return
                break  # move to next fallback model if available

        assert last_message is not None
        out_stream.finish(last_message)

    out_stream.start(_run())
    return out_stream
