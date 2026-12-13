# stratum Ablation Evaluation Report

- **Mode**: `simulated-prefix-cache`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 5

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `window_reference` | 100.0% | 5.0 | 8,230 | 2,067 | 74.9% | 0 | 0 | 0 | $0.00051 | 2.2 |
| `truncate_8k` | 100.0% | 5.0 | 8,230 | 2,067 | 74.9% | 0 | 0 | 0 | $0.00051 | 2.3 |
| `summary_8k` | 100.0% | 5.0 | 8,230 | 2,067 | 74.9% | 0 | 0 | 0 | $0.00051 | 2.3 |
| `layered_8k` | 100.0% | 5.0 | 8,230 | 2,067 | 74.9% | 0 | 0 | 0 | $0.00051 | 2.2 |
| `recall_8k` | 100.0% | 5.0 | 9,395 | 2,300 | 75.5% | 0 | 0 | 0 | $0.00055 | 2.0 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts reported input tokens above the window. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak | Over | Trimmed | Compactions | Summary calls | Summary peak | Summary over | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pricing_discount_order` | `window_reference` | 1,000,000 | 2,067 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `pricing_discount_order` | `truncate_8k` | 8,192 | 2,067 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `pricing_discount_order` | `summary_8k` | 8,192 | 2,067 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `pricing_discount_order` | `layered_8k` | 8,192 | 2,067 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `pricing_discount_order` | `recall_8k` | 8,192 | 2,300 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |

## Paired Ablation vs `window_reference`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `truncate_8k` | 1 | 1 | +0 | -0 | +0.0pp | +0.0% | +3.7% |
| `summary_8k` | 1 | 1 | +0 | -0 | +0.0pp | +0.0% | +1.2% |
| `layered_8k` | 1 | 1 | +0 | -0 | +0.0pp | +0.0% | +0.1% |
| `recall_8k` | 1 | 1 | +0 | -0 | +0.0pp | +7.4% | -10.8% |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `pricing_discount_order` | `window_reference` | PASS | 5 | 8,230 | 74.9% | 0 | $0.00051 | 2.25 |
| `pricing_discount_order` | `truncate_8k` | PASS | 5 | 8,230 | 74.9% | 0 | $0.00051 | 2.33 |
| `pricing_discount_order` | `summary_8k` | PASS | 5 | 8,230 | 74.9% | 0 | $0.00051 | 2.27 |
| `pricing_discount_order` | `layered_8k` | PASS | 5 | 8,230 | 74.9% | 0 | $0.00051 | 2.25 |
| `pricing_discount_order` | `recall_8k` | PASS | 5 | 9,395 | 75.5% | 0 | $0.00055 | 2.00 |
