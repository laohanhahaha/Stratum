"""Markdown, JSON, and SWE-bench predictions report generator for stratum ablation experiments."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

FailureCategory = Literal[
    "none",
    "test_failed",
    "timeout",
    "budget_exceeded",
    "stuck_loop",
    "runtime_error",
]


@dataclass(frozen=True, slots=True)
class TaskRunMetrics:
    task_id: str
    config_name: str
    passed: bool
    turns: int
    tool_calls: int
    peak_prompt_tokens: int
    total_prompt_tokens: int
    cache_read_tokens: int
    cache_hit_rate: float
    missed_tokens: int
    missed_cost_usd: float
    epoch_collapses: int
    compactions: int
    total_cost_usd: float
    duration_sec: float
    error: str | None = None
    failure_category: FailureCategory = "none"
    unexpected_missed_tokens: int = 0
    subagent_runs: int = 0
    subagent_tokens: int = 0
    subagent_cost_usd: float = 0.0
    model_patch: str = ""
    trace_path: str | None = None
    suspected_blame: str | None = None
    main_cost_usd: float = 0.0
    summary_cost_usd: float = 0.0
    summary_calls: int = 0
    summary_prompt_tokens: int = 0
    peak_summary_prompt_tokens: int = 0
    peak_summary_output_tokens: int = 0
    peak_total_tokens: int = 0
    over_window_total: int = 0
    over_window_summary_total: int = 0
    context_window: int = 0
    over_window_requests: int = 0
    over_window_summaries: int = 0
    trimmed_requests: int = 0
    repeated_reads: int = 0
    recall_calls: int = 0
    recall_hits: int = 0


def render_markdown_report(
    results: list[TaskRunMetrics],
    *,
    mode_label: str,
    model_key: str,
) -> str:
    by_config: dict[str, list[TaskRunMetrics]] = defaultdict(list)
    for row in results:
        by_config[row.config_name].append(row)

    has_subagents = any(r.subagent_runs > 0 for r in results)

    lines = [
        "# stratum Ablation Evaluation Report",
        "",
        f"- **Mode**: `{mode_label}`",
        f"- **Model**: `{model_key}`",
        f"- **Total Runs**: {len(results)}",
        "",
        "## Summary by Configuration",
        "",
    ]

    if has_subagents:
        lines.append(
            "| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | "
            "Epochs | Compactions | Subagent $ | Avg Cost ($) | Avg Time (s) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append(
            "| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | "
            "Epochs | Compactions | Avg Cost ($) | Avg Time (s) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for cfg_name, rows in by_config.items():
        n = max(1, len(rows))
        pass_rate = sum(1 for r in rows if r.passed) / n * 100.0
        avg_turns = sum(r.turns for r in rows) / n
        avg_prompt = sum(r.total_prompt_tokens for r in rows) / n
        peak_tok = max((r.peak_prompt_tokens for r in rows), default=0)
        tot_prompt = sum(r.total_prompt_tokens for r in rows)
        tot_cache_read = sum(r.cache_read_tokens for r in rows)
        hit_rate = (tot_cache_read / tot_prompt * 100.0) if tot_prompt > 0 else 0.0
        missed_tok = sum(r.missed_tokens for r in rows)
        epochs = sum(r.epoch_collapses for r in rows)
        compactions = sum(r.compactions for r in rows)
        avg_sub_cost = sum(r.subagent_cost_usd for r in rows) / n
        avg_cost = sum(r.total_cost_usd for r in rows) / n
        avg_time = sum(r.duration_sec for r in rows) / n
        if has_subagents:
            lines.append(
                f"| `{cfg_name}` | {pass_rate:.1f}% | {avg_turns:.1f} | {avg_prompt:,.0f} | "
                f"{peak_tok:,} | {hit_rate:.1f}% | {missed_tok:,} | {epochs} | {compactions} | "
                f"${avg_sub_cost:.5f} | ${avg_cost:.5f} | {avg_time:.1f} |"
            )
        else:
            lines.append(
                f"| `{cfg_name}` | {pass_rate:.1f}% | {avg_turns:.1f} | {avg_prompt:,.0f} | "
                f"{peak_tok:,} | {hit_rate:.1f}% | {missed_tok:,} | {epochs} | {compactions} | "
                f"${avg_cost:.5f} | {avg_time:.1f} |"
            )

    if any(row.context_window for row in results):
        lines.extend([
            "",
            "## Context budget per run",
            "",
            "Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. "
            "Over counts requests above the window by input alone and by input plus output. "
            "Recall hits indicate nonempty results only.",
            "",
            "| Task | Config | Window | Peak in/total | Over in/total | Trimmed | Compactions | Summary calls | "
            "Summary peak in/out | Summary over in/total | Summary USD | Recall hits/calls | Repeat reads |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in results:
            lines.append(
                f"| `{row.task_id}` | `{row.config_name}` | {row.context_window:,} | "
                f"{row.peak_prompt_tokens:,}/{row.peak_total_tokens:,} | {row.over_window_requests}/{row.over_window_total} | "
                f"{row.trimmed_requests} | {row.compactions} | {row.summary_calls} | "
                f"{row.peak_summary_prompt_tokens:,}/{row.peak_summary_output_tokens:,} | "
                f"{row.over_window_summaries}/{row.over_window_summary_total} | {row.summary_cost_usd:.6f} | "
                f"{row.recall_hits}/{row.recall_calls} | {row.repeated_reads} |"
            )

    if len(by_config) >= 2:
        cfg_order = list(by_config.keys())
        ref_name = "baseline" if "baseline" in by_config else cfg_order[0]
        ref_by_task = {r.task_id: r for r in by_config[ref_name]}
        lines.extend(
            [
                "",
                f"## Paired Ablation vs `{ref_name}`",
                "",
                "| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cfg_name in cfg_order:
            if cfg_name == ref_name:
                continue
            cand_by_task = {r.task_id: r for r in by_config[cfg_name]}
            shared_ids = [tid for tid in ref_by_task if tid in cand_by_task]
            if not shared_ids:
                continue
            both_pass = sum(1 for tid in shared_ids if ref_by_task[tid].passed and cand_by_task[tid].passed)
            wins = sum(1 for tid in shared_ids if not ref_by_task[tid].passed and cand_by_task[tid].passed)
            losses = sum(1 for tid in shared_ids if ref_by_task[tid].passed and not cand_by_task[tid].passed)
            n_shared = len(shared_ids)
            ref_pass = sum(1 for tid in shared_ids if ref_by_task[tid].passed) / n_shared * 100.0
            cand_pass = sum(1 for tid in shared_ids if cand_by_task[tid].passed) / n_shared * 100.0
            ref_cost = sum(ref_by_task[tid].total_cost_usd for tid in shared_ids) / n_shared
            cand_cost = sum(cand_by_task[tid].total_cost_usd for tid in shared_ids) / n_shared
            ref_time = sum(ref_by_task[tid].duration_sec for tid in shared_ids) / n_shared
            cand_time = sum(cand_by_task[tid].duration_sec for tid in shared_ids) / n_shared
            cost_delta = ((cand_cost - ref_cost) / ref_cost * 100.0) if ref_cost > 0 else 0.0
            time_delta = ((cand_time - ref_time) / ref_time * 100.0) if ref_time > 0 else 0.0
            lines.append(
                f"| `{cfg_name}` | {n_shared} | {both_pass} | +{wins} | -{losses} | "
                f"{cand_pass - ref_pass:+.1f}pp | {cost_delta:+.1f}% | {time_delta:+.1f}% |"
            )

    failed_runs = [r for r in results if not r.passed]
    if failed_runs:
        lines.extend(
            [
                "",
                "## Failure Attribution",
                "",
                "| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cfg_name, rows in by_config.items():
            fails = [r for r in rows if not r.passed]
            counts: dict[str, int] = defaultdict(int)
            for r in fails:
                counts[r.failure_category] += 1
            lines.append(
                f"| `{cfg_name}` | {len(fails)} | {counts['test_failed']} | {counts['timeout']} | "
                f"{counts['budget_exceeded']} | {counts['stuck_loop']} | {counts['runtime_error']} |"
            )

    lines.extend(
        [
            "",
            "## Per-Task Breakdown",
            "",
            "| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        status = "PASS" if r.passed else f"FAIL ({r.failure_category})"
        lines.append(
            f"| `{r.task_id}` | `{r.config_name}` | {status} | {r.turns} | "
            f"{r.total_prompt_tokens:,} | {r.cache_hit_rate * 100:.1f}% | {r.epoch_collapses} | "
            f"${r.total_cost_usd:.5f} | {r.duration_sec:.2f} |"
        )

    return "\n".join(lines) + "\n"


def save_report(
    results: list[TaskRunMetrics],
    *,
    output_dir: Path,
    mode_label: str,
    model_key: str,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "latest.md"
    json_path = output_dir / "latest.json"

    md_text = render_markdown_report(results, mode_label=mode_label, model_key=model_key)
    md_path.write_text(md_text, encoding="utf-8")

    # Omit bulky model_patch strings from latest.json (write them via save_predictions_jsonl instead)
    serialized_runs = []
    for r in results:
        d = asdict(r)
        d.pop("model_patch", None)
        serialized_runs.append(d)

    payload = {
        "mode": mode_label,
        "model": model_key,
        "runs": serialized_runs,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return md_path, json_path


def save_predictions_jsonl(
    results: list[TaskRunMetrics],
    *,
    output_path: Path,
    model_key: str,
) -> Path:
    """Export SWE-bench compatible predictions.jsonl for external Docker grading."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for r in results:
            entry = {
                "instance_id": r.task_id,
                "model_name_or_path": f"stratum:{r.config_name}:{model_key}",
                "model_patch": r.model_patch,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return output_path
