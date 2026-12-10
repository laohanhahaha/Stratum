# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 1

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cache_aware_full` | 100.0% | 30.0 | 650,286 | 36,078 | 97.6% | 0 | 0 | 0 | $0.01506 | 317.4 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `cache_aware_full` | PASS | 30 | 650,286 | 97.6% | 0 | $0.01506 | 317.41 |
