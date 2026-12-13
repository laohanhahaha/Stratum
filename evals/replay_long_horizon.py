"""Replay recorded observations through AgentSession without running commands or calling a model."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent import AgentSession, AgentToolResult, TraceRecorder
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    ContentBlock,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
)
from stratum.context import estimate_context_tokens
from stratum.session import CompactionEntry, SessionManager

from .configs import ABLATION_CONFIGS
from .long_horizon import (
    CACHE,
    DATASET,
    HARD,
    REVISION,
    RUN,
    SETTINGS,
    SOFT,
    WINDOW,
    audit_trajectory,
    read_data,
    recorded_text,
    reported_usage,
)

TASKS = ("koota-deferred-mutation-buffer", "katex-multicolumn-array-spans", "sqlite-utils-safe-import-checkpoints")
MAIN = ModelSpec("faux", "offline-replay", "faux", context_window=WINDOW)
SUMMARY = replace(MAIN, model_id="offline-summary")
SUMMARY_TEXT = "## Goal\nOffline replay\n## Progress\nRecorded prefix\n## Next Steps\nReplay remaining calls"
END = "End of recorded prefix"
TOOL_MS = 20
SUMMARY_MS = 100
TAIL_TURNS = 16


class RecordedTool:
    description = "Return the next recorded observation"
    parameters: ClassVar[dict[str, Any]] = {"type": "object"}

    def __init__(self, name: str) -> None:
        self.name = name
        self.results: deque[AgentToolResult] = deque()

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        await asyncio.sleep(TOOL_MS / 1000)
        return self.results.popleft()


def recorded_prefix(
    rows: list[dict[str, Any]], end_turn: int,
) -> tuple[list[AssistantMessage], list[RecordedTool], dict[str, AgentToolResult]]:
    if not rows or rows[0]["role"] != "user":
        raise ValueError("A replay must start with a user instruction")
    records = iter(rows[1:])
    replies: list[AssistantMessage] = []
    tools: dict[str, RecordedTool] = {}
    expected: dict[str, AgentToolResult] = {}
    for turn in range(1, end_turn + 1):
        row = next(records, {})
        if row.get("role") != "assistant" or row.get("stop_reason") != "toolUse":
            raise ValueError(f"Missing tool-use turn {turn}")
        blocks: list[ContentBlock] = []
        for index, block in enumerate(row["content"]):
            if block["type"] == "tool_call":
                name = block["name"]
                result = next(records, {})
                if result.get("role") != "tool" or result.get("tool_name") != name:
                    raise ValueError(f"Unpaired call at turn {turn} for {name}")
                call_id = f"{turn}-{index}"
                blocks.append(ToolCallContent(call_id, name, block["arguments"]))
                expected[call_id] = AgentToolResult.text(recorded_text(result), is_error=result["is_error"])
                tools.setdefault(name, RecordedTool(name)).results.append(expected[call_id])
            elif block["type"] == "reasoning":
                blocks.append(ThinkingContent(block["text"]))
            elif block["type"] == "text":
                blocks.append(TextContent(block["text"]))
            else:
                raise ValueError(f"Unsupported block at turn {turn}")
        reply = AssistantMessage(tuple(blocks), "faux", MAIN.model_id, "faux", usage=reported_usage(row), stop_reason="tool_use")
        if not reply.tool_calls:
            raise ValueError(f"Empty tool-use turn {turn}")
        replies.append(reply)
    replies.append(AssistantMessage((TextContent(END),), "faux", MAIN.model_id, "faux"))
    return replies, list(tools.values()), expected


class ReplayProvider:
    def __init__(self, session: SessionManager, replies: list[AssistantMessage]) -> None:
        self.session = session
        self.replies = replies
        self.requests: list[LLMRequest] = []
        self.summary_calls = 0

    def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
        stream = AssistantEventStream()
        if request.model == SUMMARY:
            self.summary_calls += 1
            summary = AssistantMessage((TextContent(SUMMARY_TEXT),), "faux", SUMMARY.model_id, "faux")
            asyncio.get_running_loop().call_later(SUMMARY_MS / 1000, stream.finish, summary)
            return stream
        message = self.replies[len(self.requests)]
        self.requests.append(request)
        if self.session.active_view().compaction is not None:
            tokens = estimate_context_tokens(request.messages, system_blocks=request.system_blocks, tools=request.tools)
            message = replace(message, usage=Usage(input_tokens=tokens, output_tokens=message.usage.output_tokens))
        stream.finish(message)
        return stream


def check_pairs(messages: list[LLMMessage], expected: dict[str, AgentToolResult]) -> list[str]:
    calls = [(call.id, call.name) for message in messages if isinstance(message, AssistantMessage) for call in message.tool_calls]
    results = [message for message in messages if isinstance(message, ToolResultMessage)]
    if [(result.tool_call_id, result.tool_name) for result in results] != calls:
        raise ValueError("Mismatched tool calls and results")
    for result in results:
        original = expected[result.tool_call_id]
        if (result.content, result.is_error) != (original.content, original.is_error):
            raise ValueError(f"Changed observation for {result.tool_call_id}")
    return [result.tool_call_id for result in results]


async def replay(rows: list[dict[str, Any]], config_name: str, *, tail_turns: int = TAIL_TURNS) -> dict[str, Any]:
    audit = audit_trajectory(rows)
    soft, crossing = audit["first_estimated_soft"], audit["first_estimated_crossing"]
    if crossing is None or soft is None or soft >= crossing:
        raise ValueError("Expected separate prefetch and compaction turns")
    end_turn = crossing + tail_turns
    replies, tools, expected = recorded_prefix(rows, end_turn)
    session = SessionManager.in_memory()
    registry = ProviderRegistry()
    provider = ReplayProvider(session, replies)
    registry.register("faux", provider)
    trace = TraceRecorder()
    config = ABLATION_CONFIGS[config_name]
    agent = AgentSession(
        model=MAIN, summary_model=SUMMARY, session=session, registry=registry, tools=tools, trace=trace,
        context_policy=config.context_policy, compaction_settings=SETTINGS,
    )
    messages = await agent.prompt(recorded_text(rows[0])).result()
    if len(provider.requests) != end_turn + 1 or messages[-1].text != END or any(tool.results for tool in tools):
        raise ValueError("Replay stopped before the end of the selected prefix")
    if check_pairs(messages, expected) != list(expected):
        raise ValueError("Recorded tool sequence changed")
    entry, = [item for item in session.entries if isinstance(item, CompactionEntry)]
    turns = {span.span_id: span.attributes["turn_index"] + 1 for span in trace.spans if span.kind == "turn"}
    starts = [
        turns[span.parent_span_id] for span in trace.spans
        if span.kind == "context_prefetch" and span.name == "started" and span.parent_span_id is not None
    ]
    commits = [
        turns[span.parent_span_id] for span in trace.spans
        if span.kind == "context_compaction" and span.parent_span_id is not None
    ]
    if starts != ([soft] if config_name == "async_272k" else []) or commits != [crossing] or entry.tokens_before <= HARD:
        raise ValueError("Unexpected prefetch or compaction boundary")
    if provider.summary_calls != 1 or bool(starts) != ("prefetch_tokens" in entry.details):
        raise ValueError("Expected a single summary with no fallback")
    hook, = [span for span in trace.spans if span.kind == "hook_decision" and span.name == "context_governance"]
    snapshot_turn = starts[0] if starts else crossing
    for turn, request in enumerate(provider.requests[crossing - 1:], crossing):
        if SUMMARY_TEXT not in request.messages[0].text:
            raise ValueError(f"Missing summary at turn {turn}")
        retained = check_pairs(request.messages, expected)
        pending = [call.id for reply in replies[snapshot_turn - 1:turn - 1] for call in reply.tool_calls]
        if pending and retained[-len(pending):] != pending:
            raise ValueError(f"Lost progress at turn {turn}")
    writes = sum(
        call.name in ("edit", "write") and not expected[call.id].is_error
        for reply in replies[crossing - 1:] for call in reply.tool_calls
    )
    return {
        "config": config_name, "recorded_turns": end_turn, "tool_pairs": len(expected),
        "prefetch_turn": starts[0] if starts else None, "commit_turn": crossing,
        "tokens_before": entry.tokens_before, "recorded_writes_from_commit": writes,
        "summary_calls": provider.summary_calls, "commit_hook_ms": round(hook.duration_ms, 3),
        "pairs_and_tail_verified": True,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("evals/results/long_horizon/replay.json"))
    args = parser.parse_args()
    runs = []
    for slug in TASKS:
        data = read_data(args.cache / "tasks" / f"datacurve__{slug}" / "trajectory.json.gz")
        for config in ("summary_272k", "async_272k"):
            result = await replay(data["steps"], config)
            runs.append({"task": data["task_name"], **result})
            print(runs[-1], flush=True)
    report = {
        "dataset": DATASET, "revision": REVISION, "run": RUN, "window": WINDOW,
        "soft_threshold": SOFT, "hard_threshold": HARD, "tail_turns": TAIL_TURNS,
        "mode": "offline_recorded_prefix", "mock_tool_ms": TOOL_MS, "mock_summary_ms": SUMMARY_MS,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
