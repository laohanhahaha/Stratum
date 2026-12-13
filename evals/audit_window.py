"""Reconcile single-agent window experiments with recorded usage without calling a provider."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from stratum.agent import TraceRecorder


def audit_report(path: Path) -> list[dict[str, Any]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    audited = []
    for row in report["runs"]:
        probe = "scenario" in row
        if probe:
            filename = f"{row['scenario']}__{row['config']}.trace.jsonl"
        else:
            filename = Path(row["trace_path"].replace("\\", "/")).name
        spans = TraceRecorder.load_jsonl(path.parent / "traces" / filename)
        main = [span.attributes for span in spans if span.kind == "llm_call"]
        summaries = [span.attributes for span in spans if span.kind == "context_compaction"]
        discarded = [
            span.attributes for span in spans if span.kind == "context_prefetch" and span.name == "discarded"
        ]
        inputs = [message["prompt_tokens"] for message in main]
        totals = [message["prompt_tokens"] + message["output_tokens"] for message in main]
        window = row.get("context_window", 8192) if probe else row["context_window"]
        summary_totals = []
        summary_outputs = []
        for summary in summaries + discarded:
            prompts = summary["summary_prompt_tokens"]
            outputs = summary.get("summary_output_tokens", [summary["usage"]["output_tokens"]])
            if sum(prompts) + sum(outputs) != summary["usage"]["total_tokens"]:
                raise ValueError(f"{filename} has inconsistent summary usage")
            summary_outputs.extend(outputs)
            summary_totals.extend(prompt + output for prompt, output in zip(prompts, outputs, strict=True))
        summary_cost = sum(summary["usage"]["cost"]["total"] for summary in summaries + discarded)
        main_cost = sum(message["cost_usd"] for message in main)
        over_total = sum(tokens > window for tokens in totals)
        over_summary = sum(tokens > window for tokens in summary_totals)
        unknown = inputs.count(0)
        checks = {
            "turns": len(main),
            "compactions": len(summaries),
            "summary_calls": len(summary_totals),
            "peak_summary_output_tokens": max(summary_outputs, default=0),
            "peak_prompt_tokens": max(inputs, default=0),
            "peak_total_tokens": max(totals, default=0),
            "over_window_requests": sum(tokens > window for tokens in inputs),
            "over_window_total": over_total,
            "over_window_summary_total": over_summary,
            "recall_calls": sum(span.kind == "tool_exec" and span.name == "session_recall" for span in spans),
            "summary_cost_usd": summary_cost,
            "total_cost_usd": main_cost + summary_cost,
        }
        for key, value in checks.items():
            tolerance = len(main) * 0.0000005 if key == "total_cost_usd" else 0.0
            if key in row and not math.isclose(value, row[key], abs_tol=tolerance):
                raise ValueError(f"{filename} disagrees with {key}")
        passed = row.get("passed")
        audited.append({
            **checks,
            "batch": path.parent.name,
            "context_window": window,
            "task": row.get("task_id", row.get("scenario")),
            "config": row.get("config_name", row.get("config")),
            "passed": passed,
            "within_window_pass": passed and not (over_total or over_summary or unknown),
            "over_total": over_total + over_summary,
            "unknown_main_usage": unknown,
            "model_errors": sum(span.status == "error" and span.kind == "llm_call" for span in spans),
            "budget_stops": [span.name for span in spans if span.kind == "budget"],
            "total_cost_usd": row["total_cost_usd"],
            "simulated": report.get("mode") == "simulated-prefix-cache",
        })
    return audited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [row for path in sorted(args.root.glob("*/latest.json")) for row in audit_report(path)]
    if not rows:
        parser.error("Expected run reports under <root>/*/latest.json")
    live = [row for row in rows if not row["simulated"]]
    totals = {
        "live_runs": len(live),
        "total_cost_usd": sum(row["total_cost_usd"] for row in live),
        "summary_cost_usd": sum(row["summary_cost_usd"] for row in live),
    }
    output = json.dumps({**totals, "runs": rows}, indent=2, ensure_ascii=False)
    (args.root / "audit.json").write_text(output + "\n", encoding="utf-8")
    print(totals)


if __name__ == "__main__":
    main()
