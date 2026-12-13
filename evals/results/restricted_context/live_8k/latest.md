# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 10

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `window_reference` | 100.0% | 15.0 | 92,674 | 13,097 | 93.8% | 0 | 0 | 0 | $0.00385 | 389.3 |
| `truncate_8k` | 100.0% | 10.0 | 46,275 | 7,442 | 91.6% | 0 | 0 | 0 | $0.00254 | 274.1 |
| `summary_8k` | 50.0% | 11.0 | 46,477 | 6,503 | 84.4% | 0 | 0 | 3 | $0.00494 | 332.2 |
| `layered_8k` | 100.0% | 16.0 | 75,632 | 6,979 | 81.1% | 0 | 0 | 5 | $0.00928 | 391.8 |
| `recall_8k` | 100.0% | 15.5 | 77,160 | 6,535 | 81.9% | 0 | 0 | 5 | $0.00884 | 223.7 |

## Context budget per run

Prompt tokens and cache hit rate cover main requests. Total cost includes summaries and subagents. Over counts reported input tokens above the window. Recall hits indicate nonempty results only.

| Task | Config | Window | Peak | Over | Trimmed | Compactions | Summary calls | Summary peak | Summary over | Summary USD | Recall hits/calls | Repeat reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `window_reference` | 1,000,000 | 6,469 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `window_reference` | 1,000,000 | 13,097 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 2 |
| `httpx_header_case_folding` | `truncate_8k` | 8,192 | 6,404 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `truncate_8k` | 8,192 | 7,442 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 1 |
| `httpx_header_case_folding` | `summary_8k` | 8,192 | 6,503 | 0 | 0 | 2 | 2 | 2,723 | 0 | 0.001730 | 0/0 | 1 |
| `cursor_pagination_off_by_one` | `summary_8k` | 8,192 | 5,042 | 0 | 0 | 1 | 1 | 3,250 | 0 | 0.001437 | 0/0 | 0 |
| `httpx_header_case_folding` | `layered_8k` | 8,192 | 6,542 | 0 | 0 | 1 | 1 | 2,490 | 0 | 0.001131 | 0/0 | 0 |
| `cursor_pagination_off_by_one` | `layered_8k` | 8,192 | 6,979 | 0 | 0 | 4 | 4 | 4,508 | 0 | 0.007759 | 0/0 | 3 |
| `httpx_header_case_folding` | `recall_8k` | 8,192 | 6,251 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0/0 | 1 |
| `cursor_pagination_off_by_one` | `recall_8k` | 8,192 | 6,535 | 0 | 0 | 5 | 5 | 4,574 | 0 | 0.008748 | 0/0 | 0 |

## Paired Ablation vs `window_reference`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `truncate_8k` | 2 | 2 | +0 | -0 | +0.0pp | -34.0% | -29.6% |
| `summary_8k` | 2 | 1 | +0 | -1 | -50.0pp | +28.4% | -14.7% |
| `layered_8k` | 2 | 2 | +0 | -0 | +0.0pp | +141.3% | +0.6% |
| `recall_8k` | 2 | 2 | +0 | -0 | +0.0pp | +129.9% | -42.5% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `window_reference` | 0 | 0 | 0 | 0 | 0 | 0 |
| `truncate_8k` | 0 | 0 | 0 | 0 | 0 | 0 |
| `summary_8k` | 1 | 0 | 0 | 0 | 0 | 1 |
| `layered_8k` | 0 | 0 | 0 | 0 | 0 | 0 |
| `recall_8k` | 0 | 0 | 0 | 0 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `window_reference` | PASS | 11 | 51,279 | 92.4% | 0 | $0.00244 | 257.28 |
| `cursor_pagination_off_by_one` | `window_reference` | PASS | 19 | 134,070 | 94.3% | 0 | $0.00525 | 521.36 |
| `httpx_header_case_folding` | `truncate_8k` | PASS | 11 | 49,092 | 91.8% | 0 | $0.00215 | 301.84 |
| `cursor_pagination_off_by_one` | `truncate_8k` | PASS | 9 | 43,458 | 91.3% | 0 | $0.00292 | 246.41 |
| `httpx_header_case_folding` | `summary_8k` | PASS | 13 | 63,163 | 81.3% | 0 | $0.00611 | 389.48 |
| `cursor_pagination_off_by_one` | `summary_8k` | FAIL (runtime_error) | 9 | 29,791 | 91.1% | 0 | $0.00377 | 274.89 |
| `httpx_header_case_folding` | `layered_8k` | PASS | 12 | 55,557 | 85.9% | 0 | $0.00418 | 316.93 |
| `cursor_pagination_off_by_one` | `layered_8k` | PASS | 20 | 95,706 | 78.2% | 0 | $0.01439 | 466.64 |
| `httpx_header_case_folding` | `recall_8k` | PASS | 6 | 24,663 | 85.6% | 0 | $0.00153 | 157.21 |
| `cursor_pagination_off_by_one` | `recall_8k` | PASS | 25 | 129,656 | 81.2% | 0 | $0.01616 | 290.13 |
