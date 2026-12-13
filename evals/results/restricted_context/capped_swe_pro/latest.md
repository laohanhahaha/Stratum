# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 2

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recall_16k` | 0.0% | 45.0 | 466,897 | 14,925 | 47.4% | 0 | 0 | 32 | $0.07204 | 744.9 |
| `recall_32k` | 0.0% | 45.0 | 821,698 | 27,665 | 89.9% | 0 | 0 | 3 | $0.02760 | 583.2 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts requests above the window by input alone and by input plus output. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak in/total | Over in/total | Trimmed | Compactions | Summary calls | Summary peak in/out | Summary over in/total | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_16k` | 16,384 | 14,925/15,197 | 0/0 | 0 | 32 | 32 | 4,313/768 | 0/0 | 0.027139 | 1/1 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_32k` | 32,768 | 27,665/27,793 | 0/0 | 0 | 3 | 3 | 8,842/768 | 0/0 | 0.004761 | 0/0 | 0 |

## Paired Ablation vs `recall_16k`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recall_32k` | 1 | 0 | +0 | -0 | +0.0pp | -61.7% | -21.7% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `recall_16k` | 1 | 0 | 0 | 1 | 0 | 0 |
| `recall_32k` | 1 | 0 | 0 | 1 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_16k` | FAIL (budget_exceeded) | 45 | 466,897 | 47.4% | 0 | $0.07204 | 744.89 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_32k` | FAIL (budget_exceeded) | 45 | 821,698 | 89.9% | 0 | $0.02760 | 583.18 |
