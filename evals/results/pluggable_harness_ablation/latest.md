# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 36

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Subagent $ | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 100.0% | 12.5 | 50,734 | 9,414 | 92.1% | 0 | 0 | 0 | $0.00000 | $0.00293 | 319.8 |
| `no_diagnostics` | 100.0% | 10.8 | 56,180 | 9,711 | 93.9% | 0 | 0 | 0 | $0.00000 | $0.00264 | 210.9 |
| `compaction_only` | 100.0% | 12.0 | 62,104 | 10,014 | 93.7% | 0 | 0 | 0 | $0.00000 | $0.00287 | 229.5 |
| `naive_per_turn_masking` | 66.7% | 17.7 | 81,244 | 8,341 | 86.0% | 8,093 | 57 | 0 | $0.00000 | $0.00377 | 348.8 |
| `cache_aware_full` | 100.0% | 12.5 | 67,768 | 11,543 | 93.7% | 0 | 0 | 0 | $0.00000 | $0.00302 | 255.9 |
| `multi_agent_same` | 100.0% | 13.3 | 86,014 | 11,982 | 91.0% | 0 | 0 | 0 | $0.00201 | $0.00544 | 476.1 |

## Paired Ablation vs `baseline`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_diagnostics` | 6 | 6 | +0 | -0 | +0.0pp | -9.9% | -34.1% |
| `compaction_only` | 6 | 6 | +0 | -0 | +0.0pp | -2.2% | -28.3% |
| `naive_per_turn_masking` | 6 | 4 | +0 | -2 | -33.3pp | +28.6% | +9.1% |
| `cache_aware_full` | 6 | 6 | +0 | -0 | +0.0pp | +3.0% | -20.0% |
| `multi_agent_same` | 6 | 6 | +0 | -0 | +0.0pp | +85.6% | +48.8% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0 | 0 | 0 | 0 | 0 | 0 |
| `no_diagnostics` | 0 | 0 | 0 | 0 | 0 | 0 |
| `compaction_only` | 0 | 0 | 0 | 0 | 0 | 0 |
| `naive_per_turn_masking` | 2 | 0 | 0 | 2 | 0 | 0 |
| `cache_aware_full` | 0 | 0 | 0 | 0 | 0 | 0 |
| `multi_agent_same` | 0 | 0 | 0 | 0 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `baseline` | PASS | 13 | 53,620 | 89.5% | 0 | $0.00291 | 338.02 |
| `packaging_pep440_prerelease` | `baseline` | PASS | 9 | 26,543 | 89.2% | 0 | $0.00168 | 233.68 |
| `starlette_route_precedence` | `baseline` | PASS | 11 | 40,458 | 93.0% | 0 | $0.00248 | 250.55 |
| `click_cli_option_parsing` | `baseline` | PASS | 14 | 49,804 | 92.0% | 0 | $0.00209 | 364.10 |
| `pydantic_shared_mutable_default` | `baseline` | PASS | 13 | 64,179 | 93.9% | 0 | $0.00394 | 307.06 |
| `cursor_pagination_off_by_one` | `baseline` | PASS | 15 | 69,800 | 93.0% | 0 | $0.00448 | 425.65 |
| `httpx_header_case_folding` | `no_diagnostics` | PASS | 9 | 41,863 | 93.0% | 0 | $0.00209 | 267.77 |
| `packaging_pep440_prerelease` | `no_diagnostics` | PASS | 12 | 62,133 | 93.7% | 0 | $0.00290 | 220.48 |
| `starlette_route_precedence` | `no_diagnostics` | PASS | 15 | 86,124 | 93.9% | 0 | $0.00306 | 230.95 |
| `click_cli_option_parsing` | `no_diagnostics` | PASS | 7 | 23,460 | 92.2% | 0 | $0.00180 | 156.61 |
| `pydantic_shared_mutable_default` | `no_diagnostics` | PASS | 7 | 25,633 | 88.4% | 0 | $0.00163 | 155.57 |
| `cursor_pagination_off_by_one` | `no_diagnostics` | PASS | 15 | 97,866 | 96.1% | 0 | $0.00437 | 233.95 |
| `httpx_header_case_folding` | `compaction_only` | PASS | 10 | 48,921 | 92.9% | 0 | $0.00209 | 214.52 |
| `packaging_pep440_prerelease` | `compaction_only` | PASS | 9 | 40,080 | 92.0% | 0 | $0.00219 | 214.44 |
| `starlette_route_precedence` | `compaction_only` | PASS | 12 | 71,294 | 93.9% | 0 | $0.00409 | 238.94 |
| `click_cli_option_parsing` | `compaction_only` | PASS | 12 | 48,302 | 92.7% | 0 | $0.00198 | 225.81 |
| `pydantic_shared_mutable_default` | `compaction_only` | PASS | 11 | 48,888 | 92.7% | 0 | $0.00230 | 218.75 |
| `cursor_pagination_off_by_one` | `compaction_only` | PASS | 18 | 115,141 | 95.5% | 0 | $0.00453 | 264.28 |
| `httpx_header_case_folding` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 25 | 108,740 | 84.2% | 19 | $0.00437 | 448.66 |
| `packaging_pep440_prerelease` | `naive_per_turn_masking` | PASS | 15 | 69,811 | 90.8% | 4 | $0.00303 | 384.26 |
| `starlette_route_precedence` | `naive_per_turn_masking` | PASS | 17 | 95,306 | 91.7% | 5 | $0.00417 | 408.67 |
| `click_cli_option_parsing` | `naive_per_turn_masking` | PASS | 12 | 36,285 | 88.5% | 3 | $0.00203 | 307.36 |
| `pydantic_shared_mutable_default` | `naive_per_turn_masking` | PASS | 12 | 46,097 | 86.4% | 4 | $0.00254 | 327.06 |
| `cursor_pagination_off_by_one` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 25 | 131,223 | 80.1% | 22 | $0.00648 | 216.92 |
| `httpx_header_case_folding` | `cache_aware_full` | PASS | 13 | 80,281 | 95.2% | 0 | $0.00358 | 252.74 |
| `packaging_pep440_prerelease` | `cache_aware_full` | PASS | 7 | 31,398 | 89.3% | 0 | $0.00215 | 175.43 |
| `starlette_route_precedence` | `cache_aware_full` | PASS | 11 | 61,401 | 93.2% | 0 | $0.00279 | 227.33 |
| `click_cli_option_parsing` | `cache_aware_full` | PASS | 16 | 73,064 | 93.7% | 0 | $0.00272 | 396.03 |
| `pydantic_shared_mutable_default` | `cache_aware_full` | PASS | 11 | 49,995 | 93.7% | 0 | $0.00256 | 216.97 |
| `cursor_pagination_off_by_one` | `cache_aware_full` | PASS | 17 | 110,472 | 94.3% | 0 | $0.00431 | 266.69 |
| `httpx_header_case_folding` | `multi_agent_same` | PASS | 14 | 75,998 | 92.0% | 0 | $0.00406 | 482.65 |
| `packaging_pep440_prerelease` | `multi_agent_same` | PASS | 11 | 85,545 | 89.9% | 0 | $0.00727 | 463.06 |
| `starlette_route_precedence` | `multi_agent_same` | PASS | 15 | 103,167 | 92.9% | 0 | $0.00515 | 482.64 |
| `click_cli_option_parsing` | `multi_agent_same` | PASS | 13 | 91,275 | 88.6% | 0 | $0.00641 | 472.82 |
| `pydantic_shared_mutable_default` | `multi_agent_same` | PASS | 14 | 78,720 | 90.9% | 0 | $0.00528 | 482.55 |
| `cursor_pagination_off_by_one` | `multi_agent_same` | PASS | 13 | 81,382 | 91.5% | 0 | $0.00448 | 472.78 |
