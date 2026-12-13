"""Measure one live summary per public replay. No recorded command is executed."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from stratum.agent import AgentSession, TraceRecorder
from stratum.ai import (
    DEFAULT_REGISTRY,
    AssistantEventStream,
    AssistantMessage,
    LLMRequest,
    ProviderRegistry,
    TextContent,
    ToolResultMessage,
    UserMessage,
    resolve_model,
)
from stratum.ai.providers.base import FauxProvider, ProviderAdapter
from stratum.context.compaction import SUMMARIZATION_SYSTEM_PROMPT
from stratum.session import MessageEntry, SessionManager

from .configs import ABLATION_CONFIGS
from .long_horizon import CACHE, DATASET, REVISION, RUN, recorded_text
from .replay_long_horizon import END, MAIN, TOOL_MS, ReplayProvider, check_pairs, recorded_prefix

SUMMARY = resolve_model("deepseek/deepseek-flash")
TIMEOUT_SECONDS = 90


@dataclass(frozen=True)
class Sample:
    slug: str
    sha256: str
    turns: int
    paced_from: int
    paced_to: int
    delay_ms: int
    anchors: tuple[str, ...]


SAMPLES = (
    Sample(
        "koota-composite-trait-aspects", "be29ae3176e801b702843ab458276cf60088cc950163fa186f6d19127166078e",
        48, 35, 44, 2_000, ("createAspect", "overlap", "nested", "updateEach", "Added", "Removed"),
    ),
    Sample(
        "koota-pair-relation-tracking", "ed15112d02b5609ab95a0990faa695f70e0d3464008855aba7886a94b8525bd5",
        36, 29, 32, 100, ("RelationPair", "wildcard", "exclusive", "cancel", "entity.changed", "Or"),
    ),
)


def public_rows(sample: Sample, cache: Path = CACHE) -> list[dict[str, Any]]:
    if sample not in SAMPLES:
        raise ValueError("Unsupported recording")
    raw = (cache / "tasks" / f"datacurve__{sample.slug}" / "trajectory.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sample.sha256:
        raise ValueError("Cached recording differs from the pinned public release")
    rows = json.loads(gzip.decompress(raw))["steps"]
    if not all(anchor.lower() in recorded_text(rows[0]).lower() for anchor in sample.anchors):
        raise ValueError("Expected task anchors missing from recording")
    return rows


def anchor_matches(sample: Sample, text: str) -> dict[str, bool]:
    return {
        anchor: bool(re.search(r"\bOr\b", text)) if anchor == "Or" else anchor.casefold() in text.casefold()
        for anchor in sample.anchors
    }


class SummaryOnly:
    def __init__(self, adapter: ProviderAdapter, client: httpx.AsyncClient) -> None:
        self.adapter = adapter
        self.client = client
        self.call: AssistantEventStream | None = None
        self.elapsed_ms: float | None = None
        self.forwarding: asyncio.Task[None] | None = None

    def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
        if self.call is not None:
            raise RuntimeError("One summary request per replay, including retries")
        if (
            request.model != SUMMARY or request.model.base_url != "https://api.deepseek.com/v1"
            or request.tools or len(request.messages) != 1 or not isinstance(request.messages[0], UserMessage)
            or [block.text for block in request.system_blocks] != [SUMMARIZATION_SYSTEM_PROMPT]
            or not request.max_output_tokens or not 0 < request.max_output_tokens <= 768
        ):
            raise ValueError("Only the configured summary request may use the live provider")
        started = time.perf_counter()
        self.call = self.adapter.stream(request, client=self.client, cancel_event=kwargs.get("cancel_event"))
        result = AssistantEventStream()

        async def forward(call: AssistantEventStream) -> None:
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    result.finish(await call.result())
            except Exception as exc:
                result.fail(exc)
            finally:
                self.elapsed_ms = round((time.perf_counter() - started) * 1_000, 2)

        self.forwarding = asyncio.create_task(forward(self.call))
        return result


class PacedReplay(ReplayProvider):
    def __init__(self, sample: Sample, session: SessionManager, replies: list[AssistantMessage]) -> None:
        super().__init__(session, replies)
        self.sample = sample
        self.pending: asyncio.Task[None] | None = None

    def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
        if request.model != MAIN:
            raise ValueError("Only recorded main replies are available")
        source = super().stream(request, **kwargs)
        if not self.sample.paced_from <= len(self.requests) <= self.sample.paced_to:
            return source
        result = AssistantEventStream()

        async def paced() -> None:
            await asyncio.sleep(self.sample.delay_ms / 1_000)
            result.finish(await source.result())

        self.pending = asyncio.create_task(paced())
        return result


async def replay(sample: Sample, name: str, meter: SummaryOnly) -> dict[str, Any]:
    rows = public_rows(sample)
    replies, tools, expected = recorded_prefix(rows, sample.turns)
    session = SessionManager.in_memory()
    registry = ProviderRegistry()
    provider = PacedReplay(sample, session, replies)
    registry.register(MAIN.api, provider)
    registry.register(SUMMARY.api, meter)
    trace = TraceRecorder()
    config = ABLATION_CONFIGS[name]
    agent = AgentSession(
        model=MAIN, summary_model=SUMMARY, session=session, registry=registry, tools=tools, trace=trace,
        context_policy=config.context_policy, compaction_settings=config.compaction_settings,
    )
    started = time.perf_counter()
    try:
        messages = await agent.prompt(recorded_text(rows[0])).result()
    finally:
        await agent.aclose()
    elapsed = (time.perf_counter() - started) * 1_000
    if len(provider.requests) != sample.turns + 1 or messages[-1].text != END or any(tool.results for tool in tools):
        raise ValueError("Incomplete replay")
    if check_pairs(messages, expected) != list(expected):
        raise ValueError("Recorded tool order changed")
    previews = 0
    for entry in session.entries:
        if isinstance(entry, MessageEntry) and entry.tool_preview is not None and isinstance(entry.message, ToolResultMessage):
            key = entry.message.tool_call_id
            expected[key] = replace(expected[key], content=(TextContent(entry.tool_preview),))
            previews += 1
    indices = {span.span_id: span.attributes["turn_index"] + 1 for span in trace.spans if span.kind == "turn"}
    commit, = [span for span in trace.spans if span.kind == "context_compaction"]
    hook, = [span for span in trace.spans if span.kind == "hook_decision" and span.name == "context_governance"]
    starts = [indices[span.parent_span_id] for span in trace.spans if span.kind == "context_prefetch" and span.name == "started" and span.parent_span_id]
    assert commit.parent_span_id is not None
    committed = indices[commit.parent_span_id]
    if len(starts) != int(name == "session_async_128k"):
        raise ValueError("Unexpected number of drafts")
    snapshot = starts[0] if starts else committed
    for index, request in enumerate(provider.requests[committed - 1:], committed):
        retained = check_pairs(request.messages, expected)
        pending = [call.id for reply in replies[snapshot - 1:index - 1] for call in reply.tool_calls]
        if "<compaction_summary>" not in request.messages[0].text or (pending and retained[-len(pending):] != pending):
            raise ValueError("Missing summary or progress after snapshot")
    metrics = commit.attributes
    background = metrics["background_ms"]
    wait = metrics["foreground_wait_ms"]
    return {
        "status": "completed", "prefetch_turn": starts[0] if starts else None, "commit_turn": committed,
        "tokens_before": metrics["tokens_before"], "tokens_after": metrics["tokens_after"],
        "ready_at_commit": metrics["ready_at_commit"], "foreground_hook_ms": round(hook.duration_ms, 2),
        "foreground_wait_ms": round(wait, 2) if wait is not None else None, "previews": previews,
        "overlap_ms": round(max(0, background - wait), 2) if background is not None else 0,
        "replay_ms": round(elapsed, 2), "paired_tools": len(expected), "verified_requests_after_switch": sample.turns + 2 - committed,
    }


async def run_one(sample: Sample, name: str, adapter: ProviderAdapter) -> dict[str, Any]:
    record: dict[str, Any] = {"task": sample.slug, "config": name}
    async with httpx.AsyncClient(timeout=httpx.Timeout(75, connect=10)) as client:
        meter = SummaryOnly(adapter, client)
        try:
            record.update(await replay(sample, name, meter))
        except Exception as exc:
            record.update(status="error", stage_error=type(exc).__name__)
        record.update(summary_calls=int(meter.call is not None), summary_ms=meter.elapsed_ms)
        if meter.call is not None and meter.call.done:
            message = await meter.call.result()
            record.update(
                stop_reason=message.stop_reason, usage=message.usage.to_dict(),
                prompt_tokens=message.usage.prompt_tokens,
                anchors=anchor_matches(sample, message.text), summary_chars=len(message.text),
            )
            if message.stop_reason in ("error", "aborted"):
                record["status"] = "timeout" if "timeout" in (message.error_message or "").lower() else "provider_error"
            elif not message.text.strip():
                record["status"] = "empty_summary"
        elif meter.call is not None:
            record["status"] = "timeout"
    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send at most four paid summary calls to DeepSeek.")
    parser.add_argument("--output", type=Path, default=Path("evals/results/long_horizon/live_summary.json"))
    args = parser.parse_args()
    adapter = DEFAULT_REGISTRY.get(SUMMARY.api)
    if args.live:
        if not os.environ.get("DEEPSEEK_API_KEY") or adapter is None:
            parser.error("DeepSeek adapter and DEEPSEEK_API_KEY required")
    else:
        adapter = FauxProvider(handler=lambda request, index: AssistantMessage(
            (TextContent("offline summary"),), "faux", "mock-summary", "faux",
        ))
    runs = []
    report = {
        "mode": "public_recording_live_summary_only" if args.live else "offline_preflight",
        "model": SUMMARY.key if args.live else "faux", "dataset": DATASET, "revision": REVISION,
        "run": RUN, "tool_ms": TOOL_MS, "timeout_seconds": TIMEOUT_SECONDS, "runs": runs,
        "samples": [asdict(sample) for sample in SAMPLES],
    }
    for sample in SAMPLES:
        for name in ("sync_128k", "session_async_128k"):
            record = await run_one(sample, name, adapter)
            runs.append(record)
            print(json.dumps(record), flush=True)
            if args.live:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if record["status"] != "completed":
                raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
