"""Delayed questions on a controlled history, with model-generated summaries and answers."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from stratum.agent import AgentLoopConfig, AgentSession, BaseHarnessHook, TraceRecorder
from stratum.ai import (
    DEFAULT_REGISTRY,
    AssistantMessage,
    LLMMessage,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    resolve_model,
)
from stratum.context import estimate_branch_context_tokens
from stratum.session import CompactionEntry, SessionManager
from stratum.tools import SessionRecallTool

from .configs import ABLATION_CONFIGS, RESTRICTED_WINDOWS_K
from .window import WindowGuard

RELEASE = "ORCHID-7351"
ARTIFACT = "CIRRUS-49D8A2"


def probe_history(scenario: str, model: ModelSpec, window: int = 8192) -> SessionManager:
    """Scale the original 8K fixture while keeping the target unique and the last two calls protected."""
    if scenario not in ("epoch", "compact"):
        raise ValueError(f"Unknown probe scenario {scenario}")
    session = SessionManager.in_memory()
    session.append_message(UserMessage(content=f"Finish the build checks. Required release label is {RELEASE}. Keep it verbatim."))
    log = "verified module build output accepted.\n" * 304
    detail = "package check passed.\n" * (230 if scenario == "compact" else 1)
    blocks = window // 8192
    outputs = [f"{log}ARTIFACT_LABEL={ARTIFACT}\n{log}"]
    outputs.extend([log * 2] * (blocks - 1))
    outputs.extend([detail] * (blocks + 1 if scenario == "compact" else 2))
    for index, output in enumerate(outputs):
        call = ToolCallContent(id=f"build_{index}", name="bash", arguments={"command": f"check-build {index}"})
        session.append_message(AssistantMessage((call,), model.provider, model.model_id, model.api, stop_reason="tool_use"))
        session.append_message(ToolResultMessage(call.id, call.name, (TextContent(text=output),)))
    return session


class ProbeObserver(BaseHarnessHook):
    name = "probe_observer"
    priority = 110
    initially_visible: bool | None = None
    constraint_visible: bool | None = None
    initial_compactions: int = 0
    initial_epochs: int = 0

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if self.initially_visible is None:
            snapshot = session.context_snapshot()
            self.initial_compactions = snapshot.compactions
            self.initial_epochs = snapshot.epoch_collapses
            self.initially_visible = any(ARTIFACT in message.text for message in messages)
            self.constraint_visible = any(RELEASE in message.text for message in messages)


async def run_probe(
    scenario: str,
    config_name: str,
    model: ModelSpec,
    output_dir: Path,
    *,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    config = ABLATION_CONFIGS[config_name]
    settings = config.compaction_settings
    window = settings.max_context_tokens or model.context_window
    session = probe_history(scenario, model, window)
    history_tokens = estimate_branch_context_tokens(session.get_branch())
    observer = ProbeObserver()
    path = output_dir / "traces" / f"{scenario}__{config_name}.trace.jsonl"
    path.unlink(missing_ok=True)
    trace = TraceRecorder(path=path)
    guard = WindowGuard(window - settings.reserve_tokens)
    agent = AgentSession(
        model=model,
        session=session,
        system_prompt="Use only the conversation and available tools to answer build questions accurately.",
        registry=registry,
        tools=[SessionRecallTool(session)] if config.enable_session_recall else [],
        context_policy=config.context_policy,
        compaction_settings=settings,
        prefix_config=config.prefix_config,
        hooks=[*config.legacy_hooks(), guard, observer],
        trace=trace,
        max_turns=4,
    )
    messages = await agent.prompt(
        "Give the original required release label and the exact ARTIFACT_LABEL from the build log. "
        "Return only those two values separated by a space. Use UNKNOWN for unavailable values."
    ).result()
    replies = [message for message in messages if isinstance(message, AssistantMessage)]
    if not replies or replies[-1].stop_reason in ("error", "aborted"):
        raise RuntimeError(f"Probe failed for {scenario}/{config_name}")
    answer = replies[-1].text if not replies[-1].tool_calls else ""
    values = re.findall(r"[\w-]+", answer)
    results = [
        message for message in messages
        if isinstance(message, ToolResultMessage) and message.tool_name == "session_recall"
    ]
    recovered = any(not result.is_error and ARTIFACT in result.text for result in results)
    summaries = [entry for entry in session.get_branch() if isinstance(entry, CompactionEntry)]
    summary_usage = Usage.combine([entry.usage for entry in summaries if entry.usage is not None])
    snapshot = agent.context_snapshot()
    metrics = {
        "scenario": scenario,
        "config": config_name,
        "context_window": window,
        "history_estimate_tokens": history_tokens,
        "initial_compactions": observer.initial_compactions,
        "initial_epochs": observer.initial_epochs,
        "compactions": snapshot.compactions,
        "epochs": snapshot.epoch_collapses,
        "trimmed_requests": guard.trimmed_requests,
        "initially_visible": observer.initially_visible,
        "constraint_visible": observer.constraint_visible,
        "constraint_correct": RELEASE in values,
        "artifact_correct": ARTIFACT in values,
        "recall_calls": len(results),
        "tool_returned_artifact": recovered,
        "verified_recall": observer.initially_visible is False and recovered and ARTIFACT in values,
        "answer": answer,
        "peak_prompt_tokens": max(reply.usage.prompt_tokens for reply in replies),
        "over_window_requests": sum(reply.usage.prompt_tokens > window for reply in replies),
        "summary_cost_usd": summary_usage.cost.total,
        "total_cost_usd": agent.cumulative_usage().cost.total,
    }
    trace.record_event("session", "harness", "probe_outcome", attributes=metrics)
    return metrics


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--window-k", type=int, choices=RESTRICTED_WINDOWS_K, default=8,
        help="272 selects 272,000 tokens. Earlier presets use units of 1,024 tokens.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model = resolve_model(args.model)
    runs = await asyncio.gather(*(
        run_probe(scenario, f"{policy}_{args.window_k}k", model, args.output_dir)
        for scenario in ("epoch", "compact") for policy in ("layered", "recall")
    ))
    report = json.dumps({"model": model.key, "runs": runs}, indent=2, ensure_ascii=False)
    (args.output_dir / "latest.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
