# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 6

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recall_64k` | 0.0% | 45.0 | 1,452,935 | 50,965 | 97.7% | 0 | 0 | 0 | $0.02062 | 1077.0 |
| `truncate_64k` | 100.0% | 45.0 | 1,554,499 | 58,493 | 90.5% | 108,876 | 0 | 0 | $0.04114 | 1114.4 |
| `recall_96k` | 100.0% | 45.0 | 2,121,049 | 77,201 | 96.0% | 0 | 0 | 1 | $0.03878 | 1128.6 |
| `truncate_96k` | 0.0% | 45.0 | 1,650,452 | 62,414 | 97.4% | 0 | 0 | 0 | $0.02359 | 1070.4 |
| `recall_128k` | 0.0% | 45.0 | 1,944,777 | 71,977 | 97.6% | 0 | 0 | 0 | $0.02766 | 1084.0 |
| `truncate_128k` | 0.0% | 45.0 | 1,766,702 | 65,433 | 97.6% | 0 | 0 | 0 | $0.02672 | 1038.6 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts requests above the window by input alone and by input plus output. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak in/total | Over in/total | Trimmed | Compactions | Summary calls | Summary peak in/out | Summary over in/total | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_64k` | 65,536 | 50,965/51,039 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_64k` | 65,536 | 58,493/59,941 | 0/0 | 4 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_96k` | 98,304 | 77,201/77,279 | 0/0 | 0 | 1 | 1 | 24,898/384 | 0/0 | 0.003909 | 0/0 | 1 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_96k` | 98,304 | 62,414/62,480 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_128k` | 131,072 | 71,977/72,253 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_128k` | 131,072 | 65,433/66,391 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 1 |

## Paired Ablation vs `recall_64k`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `truncate_64k` | 1 | 0 | +1 | -0 | +100.0pp | +99.5% | +3.5% |
| `recall_96k` | 1 | 0 | +1 | -0 | +100.0pp | +88.1% | +4.8% |
| `truncate_96k` | 1 | 0 | +0 | -0 | +0.0pp | +14.4% | -0.6% |
| `recall_128k` | 1 | 0 | +0 | -0 | +0.0pp | +34.1% | +0.7% |
| `truncate_128k` | 1 | 0 | +0 | -0 | +0.0pp | +29.6% | -3.6% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `recall_64k` | 1 | 0 | 0 | 1 | 0 | 0 |
| `truncate_64k` | 0 | 0 | 0 | 0 | 0 | 0 |
| `recall_96k` | 0 | 0 | 0 | 0 | 0 | 0 |
| `truncate_96k` | 1 | 0 | 0 | 1 | 0 | 0 |
| `recall_128k` | 1 | 0 | 0 | 1 | 0 | 0 |
| `truncate_128k` | 1 | 0 | 0 | 1 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_64k` | FAIL (budget_exceeded) | 45 | 1,452,935 | 97.7% | 0 | $0.02062 | 1076.98 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_64k` | PASS | 45 | 1,554,499 | 90.5% | 0 | $0.04114 | 1114.36 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_96k` | PASS | 45 | 2,121,049 | 96.0% | 0 | $0.03878 | 1128.55 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_96k` | FAIL (budget_exceeded) | 45 | 1,650,452 | 97.4% | 0 | $0.02359 | 1070.44 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `recall_128k` | FAIL (budget_exceeded) | 45 | 1,944,777 | 97.6% | 0 | $0.02766 | 1083.99 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `truncate_128k` | FAIL (budget_exceeded) | 45 | 1,766,702 | 97.6% | 0 | $0.02672 | 1038.61 |
