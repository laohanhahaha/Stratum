# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 1

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `summary_8k` | 100.0% | 14.0 | 69,685 | 6,540 | 83.8% | 0 | 0 | 2 | $0.00692 | 124.6 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts reported input tokens above the window. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak | Over | Trimmed | Compactions | Summary calls | Summary peak | Summary over | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cursor_pagination_off_by_one` | `summary_8k` | 8,192 | 6,540 | 0 | 0 | 2 | 2 | 2,844 | 0 | 0.002129 | 0/0 | 1 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cursor_pagination_off_by_one` | `summary_8k` | PASS | 14 | 69,685 | 83.8% | 0 | $0.00692 | 124.55 |
