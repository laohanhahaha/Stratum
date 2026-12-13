# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 10

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `window_reference` | 100.0% | 11.5 | 51,143 | 6,914 | 93.0% | 0 | 0 | 0 | $0.00215 | 185.2 |
| `truncate_8k` | 100.0% | 16.5 | 87,449 | 8,348 | 84.1% | 19,115 | 0 | 0 | $0.00437 | 269.6 |
| `summary_8k` | 100.0% | 16.5 | 78,396 | 6,579 | 85.1% | 0 | 0 | 4 | $0.00601 | 253.9 |
| `layered_8k` | 100.0% | 10.0 | 44,463 | 6,186 | 88.8% | 0 | 0 | 1 | $0.00287 | 164.8 |
| `recall_8k` | 100.0% | 11.5 | 55,472 | 6,614 | 84.6% | 0 | 0 | 3 | $0.00441 | 178.7 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts requests above the window by input alone and by input plus output. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak in/total | Over in/total | Trimmed | Compactions | Summary calls | Summary peak in/out | Summary over in/total | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `window_reference` | 1,000,000 | 5,868/6,241 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `window_reference` | 1,000,000 | 6,914/7,444 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 1 |
| `httpx_header_case_folding` | `truncate_8k` | 8,192 | 6,169/6,453 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `truncate_8k` | 8,192 | 8,348/8,456 | 3/5 | 6 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 2 |
| `httpx_header_case_folding` | `summary_8k` | 8,192 | 4,896/5,116 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `summary_8k` | 8,192 | 6,579/7,063 | 0/0 | 0 | 4 | 4 | 3,018/768 | 0/0 | 0.003282 | 0/0 | 3 |
| `httpx_header_case_folding` | `layered_8k` | 8,192 | 5,985/6,383 | 0/0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `layered_8k` | 8,192 | 6,186/6,543 | 0/0 | 0 | 1 | 1 | 2,440/384 | 0/0 | 0.000596 | 0/0 | 0 |
| `httpx_header_case_folding` | `recall_8k` | 8,192 | 6,191/6,348 | 0/0 | 0 | 1 | 1 | 1,962/384 | 0/0 | 0.000525 | 0/0 | 1 |
| `cursor_pagination_off_by_one` | `recall_8k` | 8,192 | 6,614/6,685 | 0/0 | 0 | 2 | 2 | 2,584/768 | 0/0 | 0.001260 | 0/0 | 2 |

## Paired Ablation vs `window_reference`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `truncate_8k` | 2 | 2 | +0 | -0 | +0.0pp | +103.6% | +45.6% |
| `summary_8k` | 2 | 2 | +0 | -0 | +0.0pp | +179.9% | +37.1% |
| `layered_8k` | 2 | 2 | +0 | -0 | +0.0pp | +33.7% | -11.0% |
| `recall_8k` | 2 | 2 | +0 | -0 | +0.0pp | +105.5% | -3.5% |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `window_reference` | PASS | 10 | 40,458 | 90.8% | 0 | $0.00171 | 163.21 |
| `cursor_pagination_off_by_one` | `window_reference` | PASS | 13 | 61,828 | 94.4% | 0 | $0.00258 | 207.19 |
| `httpx_header_case_folding` | `truncate_8k` | PASS | 15 | 67,515 | 93.7% | 0 | $0.00212 | 230.84 |
| `cursor_pagination_off_by_one` | `truncate_8k` | PASS | 18 | 107,383 | 78.1% | 0 | $0.00662 | 308.44 |
| `httpx_header_case_folding` | `summary_8k` | PASS | 8 | 29,802 | 92.8% | 0 | $0.00114 | 131.92 |
| `cursor_pagination_off_by_one` | `summary_8k` | PASS | 25 | 126,989 | 83.4% | 0 | $0.01087 | 375.94 |
| `httpx_header_case_folding` | `layered_8k` | PASS | 10 | 44,374 | 92.0% | 0 | $0.00201 | 151.16 |
| `cursor_pagination_off_by_one` | `layered_8k` | PASS | 10 | 44,552 | 85.6% | 0 | $0.00373 | 178.51 |
| `httpx_header_case_folding` | `recall_8k` | PASS | 10 | 46,068 | 85.0% | 0 | $0.00319 | 174.29 |
| `cursor_pagination_off_by_one` | `recall_8k` | PASS | 13 | 64,875 | 84.2% | 0 | $0.00563 | 183.17 |
