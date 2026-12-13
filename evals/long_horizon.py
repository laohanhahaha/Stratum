"""Screen public DeepSWE trajectories for long-context work. Never execute recorded tools."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any

import httpx

from stratum.ai import AssistantMessage, TextContent, ToolResultMessage, Usage, UserMessage
from stratum.context import compute_compaction_threshold, estimate_branch_context_tokens
from stratum.context.compaction import prefetch_threshold
from stratum.session import SessionManager

from .configs import ABLATION_CONFIGS

DATASET = "kaitchup/DeepSWE1.1-trajectories-Qwen3.8-27B"
REVISION = "e58b83310346104971fd17c42f9955e7cd5e3b25"
RUN = "qwen3.8-27b-pi-xhigh"
CACHE = Path(".stratum/long-horizon/pi-xhigh")
SETTINGS = ABLATION_CONFIGS["summary_272k"].compaction_settings
WINDOW = SETTINGS.max_context_tokens or 272_000
HARD = compute_compaction_threshold(WINDOW, SETTINGS)
SOFT = prefetch_threshold(WINDOW, SETTINGS)


def read_data(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def trajectory_paths(cache: Path, download: bool) -> list[Path]:
    def fetch(relative: str) -> Path:
        path = cache / relative
        if not path.exists() and download:
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/runs/{RUN}/{relative}"
            response = httpx.get(url, follow_redirects=True, timeout=60)
            response.raise_for_status()
            json.loads(gzip.decompress(response.content) if path.suffix == ".gz" else response.content)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Pass --download to cache the public trajectories.")
        return path

    paths = []
    for item in read_data(fetch("run.json"))["task_index"]:
        directory = item["directory"]
        if not re.fullmatch(r"tasks/[a-zA-Z0-9_-]+", directory):
            raise ValueError(f"Invalid trajectory directory {directory!r}")
        paths.append(fetch(f"{directory}/trajectory.json.gz"))
    return paths


def reported_usage(row: dict[str, Any]) -> Usage:
    raw = row["usage"]
    return Usage(
        input_tokens=raw.get("input", 0), output_tokens=raw.get("output", 0),
        cache_read_tokens=raw.get("cacheRead", 0), cache_write_tokens=raw.get("cacheWrite", 0),
    )


def recorded_text(row: dict[str, Any]) -> str:
    return "\n".join(block["text"] for block in row.get("content", []) if block.get("text"))


def audit_trajectory(rows: list[dict[str, Any]]) -> dict[str, Any]:
    session = SessionManager.in_memory()
    first_input = first_estimate = first_soft = None
    writes_input = writes_estimate = peak_input = turns = 0
    for row in rows:
        role = row["role"]
        if role == "assistant":
            turns += 1
            estimate = estimate_branch_context_tokens(session.get_branch())
            if first_soft is None and estimate >= SOFT:
                first_soft = turns
            if first_estimate is None and estimate > HARD:
                first_estimate = turns
            usage = reported_usage(row)
            peak_input = max(peak_input, usage.prompt_tokens)
            if first_input is None and usage.prompt_tokens > HARD:
                first_input = turns
            failed = row.get("stop_reason") in ("error", "aborted")
            session.append_message(AssistantMessage(
                (), "faux", RUN, "faux", usage=usage, stop_reason="error" if failed else "stop",
            ))
        elif role == "tool":
            session.append_message(ToolResultMessage(str(turns), row["tool_name"], (TextContent(recorded_text(row)),)))
            if row["tool_name"] in ("edit", "write") and row.get("is_error") is False:
                writes_input += int(first_input is not None)
                writes_estimate += int(first_estimate is not None)
        elif role == "user":
            session.append_message(UserMessage(content=recorded_text(row)))
        else:
            raise ValueError(f"Unknown role {role!r}")
    return {
        "turns": turns, "peak_input": peak_input, "first_input_crossing": first_input,
        "first_estimated_soft": first_soft, "first_estimated_crossing": first_estimate,
        "writes_after_input": writes_input, "writes_after_estimate": writes_estimate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--download", action="store_true", help="Fetch missing data from the pinned release.")
    parser.add_argument("--output", type=Path, default=Path("evals/results/long_horizon/screen.json"))
    args = parser.parse_args()
    tasks = []
    for path in trajectory_paths(args.cache, args.download):
        data = read_data(path)
        tasks.append({"task": data["task_name"], **audit_trajectory(data["steps"])})
    observed = [task for task in tasks if task["first_input_crossing"]]
    estimated = [task for task in tasks if task["first_estimated_crossing"]]
    counts = {
        "tasks": len(tasks), "input_over_threshold": len(observed),
        "input_then_write": sum(task["writes_after_input"] > 0 for task in observed),
        "estimated_soft": sum(task["first_estimated_soft"] is not None for task in tasks),
        "estimated_hard": len(estimated),
        "estimated_then_write": sum(task["writes_after_estimate"] > 0 for task in estimated),
        "early_start_possible": sum(task["first_estimated_soft"] < task["first_estimated_crossing"] for task in estimated),
    }
    report = {
        "dataset": DATASET, "revision": REVISION, "run": RUN, "window": WINDOW,
        "soft_threshold": SOFT, "hard_threshold": HARD, "counts": counts, "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
