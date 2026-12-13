# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 4

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `truncate_16k` | 0.0% | 45.0 | 596,963 | 16,301 | 60.8% | 206,587 | 0 | 0 | $0.04260 | 921.8 |
| `recall_16k` | 0.0% | 36.0 | 391,421 | 15,427 | 40.4% | 0 | 0 | 25 | $0.12255 | 1215.4 |
| `truncate_32k` | 100.0% | 45.0 | 1,131,829 | 31,105 | 68.2% | 327,116 | 0 | 0 | $0.06925 | 980.1 |
| `recall_32k` | 0.0% | 45.0 | 848,510 | 26,456 | 85.0% | 0 | 0 | 5 | $0.04167 | 958.7 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts reported input tokens above the window. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak | Over | Trimmed | Compactions | Summary calls | Summary peak | Summary over | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_16k` | 16,384 | 16,301 | 0 | 40 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_16k` | 16,384 | 15,427 | 0 | 0 | 25 | 25 | 8,060 | 0 | 0.079672 | 0/0 | 50 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_32k` | 32,768 | 31,105 | 0 | 30 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_32k` | 32,768 | 26,456 | 0 | 0 | 5 | 5 | 8,878 | 0 | 0.013266 | 0/0 | 0 |

## Paired Ablation vs `truncate_16k`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recall_16k` | 1 | 0 | +0 | -0 | +0.0pp | +187.7% | +31.8% |
| `truncate_32k` | 1 | 0 | +1 | -0 | +100.0pp | +62.6% | +6.3% |
| `recall_32k` | 1 | 0 | +0 | -0 | +0.0pp | -2.2% | +4.0% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `truncate_16k` | 1 | 0 | 0 | 1 | 0 | 0 |
| `recall_16k` | 1 | 0 | 1 | 0 | 0 | 0 |
| `truncate_32k` | 0 | 0 | 0 | 0 | 0 | 0 |
| `recall_32k` | 1 | 0 | 0 | 1 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_16k` | FAIL (budget_exceeded) | 45 | 596,963 | 60.8% | 0 | $0.04260 | 921.80 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_16k` | FAIL (timeout) | 36 | 391,421 | 40.4% | 0 | $0.12255 | 1215.38 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_32k` | PASS | 45 | 1,131,829 | 68.2% | 0 | $0.06925 | 980.08 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_32k` | FAIL (budget_exceeded) | 45 | 848,510 | 85.0% | 0 | $0.04167 | 958.69 |
