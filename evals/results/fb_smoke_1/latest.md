# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 3

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 100.0% | 29.0 | 511,012 | 31,138 | 95.2% | 0 | 0 | 0 | $0.01072 | 297.9 |
| `naive_per_turn_masking` | 0.0% | 25.0 | 308,785 | 17,470 | 86.7% | 7,637 | 19 | 0 | $0.01214 | 323.5 |
| `cache_aware_full` | 0.0% | 25.0 | 478,453 | 31,987 | 87.9% | 37,135 | 6 | 0 | $0.02130 | 318.6 |

## Paired Ablation vs `baseline`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_per_turn_masking` | 1 | 0 | +0 | -1 | -100.0pp | +13.3% | +8.6% |
| `cache_aware_full` | 1 | 0 | +0 | -1 | -100.0pp | +98.7% | +7.0% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0 | 0 | 0 | 0 | 0 | 0 |
| `naive_per_turn_masking` | 1 | 0 | 1 | 0 | 0 | 0 |
| `cache_aware_full` | 1 | 0 | 1 | 0 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `baseline` | PASS | 29 | 511,012 | 95.2% | 0 | $0.01072 | 297.92 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `naive_per_turn_masking` | FAIL (timeout) | 25 | 308,785 | 86.7% | 19 | $0.01214 | 323.46 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `cache_aware_full` | FAIL (timeout) | 25 | 478,453 | 87.9% | 6 | $0.02130 | 318.64 |
