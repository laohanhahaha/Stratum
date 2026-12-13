"""Simulate repeated compaction over recorded DeepSWE messages without calling tools or models."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from stratum.agent import AgentSession, TraceRecorder
from stratum.ai import (
    AssistantMessage,
    ContentBlock,
    LLMMessage,
    ProviderRegistry,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.context import (
    compute_compaction_threshold,
    estimate_message_tokens,
    estimate_text_tokens,
    serialize_conversation,
)
from stratum.context.compaction import input_safety_limit, prefetch_threshold, recent_budget
from stratum.session import SessionManager

from .configs import ABLATION_CONFIGS, RESIDENT_WINDOWS_K
from .long_horizon import (
    CACHE,
    DATASET,
    REVISION,
    RUN,
    read_data,
    recorded_text,
    reported_usage,
    trajectory_paths,
)
from .replay_long_horizon import (
    END,
    MAIN,
    SUMMARY,
    SUMMARY_MS,
    SUMMARY_TEXT,
    TOOL_MS,
    ReplayProvider,
    check_pairs,
    recorded_prefix,
)

STRATEGIES = ("sync", "async", "session_async")
MAP_TOKENS = 1_200
RUNTIME_PREFIXES = {"koota-composite-trait-aspects": 167, "koota-pair-relation-tracking": 155}


@dataclass(frozen=True)
class Timing:
    turn_ms: int = 2_000
    summary_ms: int = 15_000
    gap_ms: int = 5_000

    def __post_init__(self) -> None:
        if min(self.turn_ms, self.summary_ms, self.gap_ms) < 0:
            raise ValueError("Virtual clock durations must be non-negative")


@dataclass(frozen=True)
class Turn:
    instruction: int
    response: int
    transcript: int
    completed: bool = True
    reported_input: int = 0
    reported_growth: int = 0


@dataclass
class Recording:
    turns: list[Turn] = field(default_factory=list)
    prefix: int = 0
    errors: int = 0
    incomplete: int = 0
    pairs: int = 0
    user_messages: int = 0


def measure(rows: list[dict[str, Any]]) -> Recording:
    """Group a reply and all its results, without inheriting provider-side history resets."""
    recording = Recording()
    instruction = 0
    records = iter(rows)
    for row in records:
        if row["role"] == "user":
            recording.user_messages += 1
            instruction += estimate_message_tokens(UserMessage(content=recorded_text(row)))
            continue
        if row["role"] != "assistant":
            raise ValueError("Unpaired tool result")
        if row.get("stop_reason") in ("error", "aborted"):
            recording.errors += 1
            continue
        blocks: list[ContentBlock] = []
        for block in row.get("content", []):
            if block["type"] == "text":
                blocks.append(TextContent(block["text"]))
            elif block["type"] == "reasoning":
                blocks.append(ThinkingContent(block["text"]))
            elif block["type"] == "tool_call":
                blocks.append(ToolCallContent(str(len(blocks)), block["name"], block["arguments"]))
            else:
                raise ValueError(f"Unsupported block {block['type']}")
        reply = AssistantMessage(tuple(blocks), "faux", RUN, "faux")
        messages: list[LLMMessage] = [reply]
        for call in reply.tool_calls:
            result = next(records, None)
            if result is None:
                recording.incomplete += 1
                return recording
            if result["role"] != "tool" or call.name != result["tool_name"]:
                raise ValueError(f"Unpaired tool call {call.name}")
            messages.append(ToolResultMessage(
                call.id, call.name, (TextContent(recorded_text(result)),), is_error=result["is_error"],
            ))
        usage = reported_usage(row)
        observations = sum(map(estimate_message_tokens, messages[1:]))
        if not recording.turns:
            recording.prefix = max(0, usage.prompt_tokens - instruction)
        recording.pairs += len(reply.tool_calls)
        recording.turns.append(Turn(
            instruction, estimate_message_tokens(reply) + observations,
            estimate_text_tokens(serialize_conversation(messages)), row.get("stop_reason") == "stop" and not reply.tool_calls,
            usage.prompt_tokens, usage.output_tokens + observations if usage.total_tokens else 0,
        ))
        instruction = 0
    return recording


@dataclass(frozen=True)
class Draft:
    cut: int
    ready_ms: int
    input_tokens: int


@dataclass
class Stats:
    requests: int = 0
    followups: int = 0
    completed_followups: int = 0
    blocked_followups: int = 0
    followup_wait_ms: int = 0
    wait_ms: int = 0
    blocked: int = 0
    started: int = 0
    idle_started: int = 0
    crossings_with_draft: int = 0
    ready_at_crossing: int = 0
    deferred: int = 0
    discarded: int = 0
    fallback: int = 0
    summary_input: int = 0
    discarded_input: int = 0
    usage_above_local: int = 0
    no_cut: int = 0
    unsafe_requests: int = 0
    peak_input: int = 0
    commits: list[int] = field(default_factory=list)
    post_tokens: list[int] = field(default_factory=list)


def simulate(recording: Recording, strategy: str, window_k: int, timing: Timing) -> Stats:
    """Run one virtual clock. Only a request boundary can consume a frozen draft."""
    if strategy not in STRATEGIES or window_k not in RESIDENT_WINDOWS_K:
        raise ValueError("Expected a resident compaction strategy and window")
    settings = ABLATION_CONFIGS[f"{strategy}_{window_k}k"].compaction_settings
    window = settings.max_context_tokens
    assert window and settings.target_ratio
    soft = prefetch_threshold(window, settings)
    switch = compute_compaction_threshold(window, settings)
    safe = input_safety_limit(window, settings)
    summary = settings.summary_max_tokens
    recent = recent_budget(window, settings, fixed_tokens=recording.prefix, repo_map_tokens=MAP_TOKENS)
    stats = Stats()
    now = 0
    draft = None
    groups: list[tuple[int, int]] = []
    active = recording.prefix
    measured = 0
    crossed = False

    def snapshot() -> Draft | None:
        retained = 0
        cut = len(groups)
        while cut > 0 and retained < max(1, recent):
            cut -= 1
            retained += groups[cut][0]
        if not cut:
            return None
        cost = sum(tokens for _, tokens in groups[:cut]) + (summary if stats.commits else 0)
        stats.summary_input += cost
        return Draft(cut, now + timing.summary_ms, cost)

    def discard(pending: Draft) -> None:
        stats.discarded += 1
        stats.discarded_input += pending.input_tokens

    for number, turn in enumerate(recording.turns, 1):
        followup = number > 1 and turn.instruction > 0
        if followup:
            stats.followups += 1
            completed = recording.turns[number - 2].completed
            stats.completed_followups += int(completed)
            if draft and (strategy == "async" or not completed):
                discard(draft)
                draft = None
                crossed = False
            now += timing.gap_ms
        active += turn.instruction
        measured += turn.instruction
        stats.usage_above_local += int(measured > active)
        guarded = max(active, measured)
        if turn.instruction:
            groups.append((turn.instruction, turn.instruction))
        if guarded > switch:
            if draft is not None and not crossed:
                stats.crossings_with_draft += 1
                stats.ready_at_crossing += int(now >= draft.ready_ms)
                crossed = True
            blocking = draft is None
            if blocking:
                draft = snapshot()
                stats.fallback += int(strategy != "sync" and draft is not None)
            if draft is None:
                stats.no_cut += 1
            elif not blocking and now < draft.ready_ms and guarded < safe:
                stats.deferred += 1
            else:
                wait = max(0, draft.ready_ms - now)
                stats.wait_ms += wait
                stats.blocked += int(wait > 0)
                stats.blocked_followups += int(followup and wait > 0)
                if followup:
                    stats.followup_wait_ms += wait
                now += wait
                groups = groups[draft.cut:]
                active = recording.prefix + summary + MAP_TOKENS + sum(size for size, _ in groups)
                guarded = active
                stats.commits.append(number)
                stats.post_tokens.append(active)
                draft = None
                crossed = False
        elif strategy != "sync" and guarded >= soft and not draft:
            draft = snapshot()
            stats.started += int(draft is not None)
        stats.requests += 1
        stats.peak_input = max(stats.peak_input, guarded)
        stats.unsafe_requests += int(guarded > safe)
        measured = (active if stats.commits else turn.reported_input) + turn.reported_growth
        active += turn.response
        groups.append((turn.response, turn.transcript))
        now += timing.turn_ms
        boundary = not recording.incomplete if number == len(recording.turns) else recording.turns[number].instruction > 0
        if strategy == "session_async" and boundary and turn.completed and not draft and max(active, measured) >= soft:
            draft = snapshot()
            stats.started += int(draft is not None)
            stats.idle_started += int(draft is not None)
    if draft:
        discard(draft)
    return stats


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 5) if denominator else None


def aggregate(runs: list[Stats], window: int) -> dict[str, Any]:
    """Weight rates by recorded events, never by the mean of per-task rates."""
    totals = {
        metric.name: sum(getattr(run, metric.name) for run in runs)
        for metric in fields(Stats) if metric.name not in ("commits", "post_tokens", "peak_input")
    }
    post = sorted(tokens for run in runs for tokens in run.post_tokens)
    return {
        **totals,
        "tasks": len(runs), "compacted": sum(bool(run.commits) for run in runs),
        "repeated": sum(len(run.commits) > 1 for run in runs), "commits": len(post),
        "consecutive": sum(end == start + 1 for run in runs for start, end in pairwise(run.commits)),
        "peak_input": max((run.peak_input for run in runs), default=0),
        "blocked_rate": ratio(totals["blocked"], totals["requests"]),
        "followup_blocked_rate": ratio(totals["blocked_followups"], totals["followups"]),
        "ready_rate": ratio(totals["ready_at_crossing"], totals["crossings_with_draft"]),
        "discard_rate": ratio(totals["discarded"], totals["started"]),
        "post_fraction": {
            name: ratio(post[math.ceil(len(post) * quantile) - 1], window) if post else None
            for name, quantile in (("p50", 0.50), ("p95", 0.95), ("max", 1.0))
        },
    }


def evaluate(recordings: dict[str, Recording], timing: Timing) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = {}
    details = []
    for window_k in RESIDENT_WINDOWS_K:
        for strategy in STRATEGIES:
            name = f"{strategy}_{window_k}k"
            settings = ABLATION_CONFIGS[name].compaction_settings
            window = settings.max_context_tokens
            assert window
            runs = {task: simulate(recording, strategy, window_k, timing) for task, recording in recordings.items()}
            groups[name] = {
                "window": window, "prefetch": prefetch_threshold(window, settings),
                "threshold": compute_compaction_threshold(window, settings), "safety": input_safety_limit(window, settings),
                "summary_tokens": settings.summary_max_tokens, **aggregate(list(runs.values()), window),
            }
            for task, run in runs.items():
                record = recordings[task]
                details.append({
                    "config": name, "task": task, "prefix": record.prefix, "tool_pairs": record.pairs,
                    "errors": record.errors, "incomplete": record.incomplete, **asdict(run),
                })
            if strategy == "session_async":
                gaps = {}
                for delay in sorted({0, timing.gap_ms, 20_000}):
                    alternative = replace(timing, gap_ms=delay)
                    replay = []
                    for task, run in runs.items():
                        if not run.followups:
                            replay.append(run)
                            continue
                        source = recordings[task]
                        turns = [replace(turn, completed=True) for turn in source.turns]
                        replay.append(simulate(replace(source, turns=turns), strategy, window_k, alternative))
                    gaps[delay] = aggregate(replay, window)
                groups[name]["assume_all_followups_after_success_gap_ms"] = gaps
    report = {
        "mode": "offline_recorded_groups_virtual_clock", "dataset": DATASET, "revision": REVISION, "run": RUN,
        "estimator": "max(local, reported+trailing); rebase reported input after first commit",
        "timing": asdict(timing), "repo_map_tokens": MAP_TOKENS,
        "recordings": len(recordings), "tool_pairs": sum(record.pairs for record in recordings.values()),
        "followup_messages": sum(max(0, record.user_messages - 1) for record in recordings.values()),
        "skipped_errors": sum(record.errors for record in recordings.values()),
        "incomplete_final_calls": sum(record.incomplete for record in recordings.values()), "groups": groups,
    }
    return report, details


async def verify_runtime(rows: list[dict[str, Any]], turns: int, config_name: str) -> dict[str, Any]:
    """Check repeated switches in AgentSession using only recorded tool replies and mock summaries."""
    replies, tools, expected = recorded_prefix(rows, turns)
    config = ABLATION_CONFIGS[config_name]
    session = SessionManager.in_memory()
    provider = ReplayProvider(session, replies)
    registry = ProviderRegistry()
    registry.register("faux", provider)
    trace = TraceRecorder()
    agent = AgentSession(
        model=MAIN, summary_model=SUMMARY, session=session, registry=registry, tools=tools, trace=trace,
        context_policy=config.context_policy, compaction_settings=config.compaction_settings,
    )
    try:
        messages = await agent.prompt(recorded_text(rows[0])).result()
    finally:
        await agent.aclose()
    if len(provider.requests) != turns + 1 or messages[-1].text != END or any(tool.results for tool in tools):
        raise ValueError("Incomplete runtime replay")
    if check_pairs(messages, expected) != list(expected):
        raise ValueError("Recorded tool sequence changed")
    indices = {span.span_id: span.attributes["turn_index"] + 1 for span in trace.spans if span.kind == "turn"}
    commits = {}
    prefetch = None
    for span in trace.spans:
        if span.parent_span_id not in indices:
            continue
        index = indices[span.parent_span_id]
        if span.kind == "context_prefetch" and span.name == "started":
            prefetch = index
        if span.kind == "context_compaction":
            commits[index] = prefetch if span.attributes["prefetch_tokens"] is not None else index
            prefetch = None
    if len(commits) < 2 or None in commits.values():
        raise ValueError("Expected repeated compaction with identifiable snapshots")
    snapshot = 1
    seen = []
    for index, request in enumerate(provider.requests, 1):
        if index in commits:
            snapshot = commits[index]
        retained = check_pairs(request.messages, expected)
        if index >= min(commits) and SUMMARY_TEXT not in request.messages[0].text:
            raise ValueError(f"Missing summary at turn {index}")
        pending = [call.id for reply in replies[snapshot - 1:index - 1] for call in reply.tool_calls]
        if retained != seen[len(seen) - len(retained):] or (pending and retained[-len(pending):] != pending):
            raise ValueError(f"Inconsistent tool history at turn {index}")
        seen.extend(call.id for call in replies[index - 1].tool_calls)
    return {
        "config": config_name, "recorded_turns": turns, "tool_pairs": len(expected),
        "summary_calls": provider.summary_calls, "commit_to_snapshot_turn": commits,
        "verified_requests": len(provider.requests),
    }


async def verify_prefixes(cache: Path) -> dict[str, Any]:
    runs = []
    for slug, turns in RUNTIME_PREFIXES.items():
        data = read_data(cache / "tasks" / f"datacurve__{slug}" / "trajectory.json.gz")
        for name in ("sync_128k", "session_async_128k"):
            result = await verify_runtime(data["steps"], turns, name)
            runs.append({"task": data["task_name"], **result})
    return {"mock_tool_ms": TOOL_MS, "mock_summary_ms": SUMMARY_MS, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("evals/results/long_horizon/sessions.json"))
    parser.add_argument("--turn-ms", type=int, default=Timing.turn_ms)
    parser.add_argument("--summary-ms", type=int, default=Timing.summary_ms)
    parser.add_argument("--gap-ms", type=int, default=Timing.gap_ms)
    parser.add_argument("--verify-runtime", action="store_true", help="Also verify two repeated-switch prefixes in AgentSession.")
    args = parser.parse_args()
    timing = Timing(args.turn_ms, args.summary_ms, args.gap_ms)
    if args.output.suffix != ".json":
        parser.error("--output must end in .json with a companion .csv for per-task results")
    recordings = {}
    for path in trajectory_paths(args.cache, False):
        data = read_data(path)
        name = data["task_name"]
        if name in recordings:
            raise ValueError(f"Duplicate trajectory name {name}")
        recordings[name] = measure(data["steps"])
    if not recordings:
        raise ValueError("No recorded trajectories")
    report, details = evaluate(recordings, timing)
    if args.verify_runtime:
        report["runtime_verification"] = asyncio.run(verify_prefixes(args.cache))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(details[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    for config, group in report["groups"].items():
        print(config, {key: group[key] for key in ("commits", "wait_ms", "discarded", "unsafe_requests")})


if __name__ == "__main__":
    main()
