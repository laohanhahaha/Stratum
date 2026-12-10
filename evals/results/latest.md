# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-chat`
- **Total Runs**: 24

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Avg Cost ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 100.0% | 10.9 | 33,700 | 7,424 | 89.9% | 0 | 0 | $0.00486 |
| `cache_aware_full` | 100.0% | 7.5 | 24,031 | 6,461 | 83.5% | 0 | 0 | $0.00369 |

## Per-Task Breakdown

| Task | Config | Pass | Turns | Prompt Tok | Cache Hit | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `httpx_header_case_folding` | `baseline` | PASS | 8 | 19,536 | 85.2% | $0.00290 | 80.75 |
| `packaging_pep440_prerelease` | `baseline` | PASS | 13 | 50,905 | 91.0% | $0.00718 | 115.98 |
| `starlette_route_precedence` | `baseline` | PASS | 8 | 22,103 | 85.7% | $0.00365 | 68.37 |
| `click_cli_option_parsing` | `baseline` | PASS | 15 | 45,325 | 90.9% | $0.00628 | 114.49 |
| `urllib3_retry_after_and_backoff` | `baseline` | PASS | 7 | 17,111 | 83.0% | $0.00280 | 58.66 |
| `dateutil_month_end_rollover` | `baseline` | PASS | 9 | 16,825 | 86.0% | $0.00253 | 63.23 |
| `jinja2_html_markup_double_escape` | `baseline` | PASS | 9 | 23,338 | 87.2% | $0.00351 | 69.36 |
| `rich_ansi_display_width` | `baseline` | PASS | 8 | 15,162 | 86.1% | $0.00273 | 75.23 |
| `pydantic_shared_mutable_default` | `baseline` | PASS | 14 | 46,652 | 91.6% | $0.00678 | 171.62 |
| `url_join_query_fragment` | `baseline` | PASS | 10 | 26,319 | 88.0% | $0.00437 | 132.84 |
| `ratelimit_token_bucket` | `baseline` | PASS | 9 | 23,249 | 87.0% | $0.00343 | 137.47 |
| `cursor_pagination_off_by_one` | `baseline` | PASS | 21 | 97,881 | 94.2% | $0.01223 | 238.28 |
| `httpx_header_case_folding` | `cache_aware_full` | PASS | 6 | 18,572 | 79.9% | $0.00295 | 64.78 |
| `packaging_pep440_prerelease` | `cache_aware_full` | PASS | 14 | 64,769 | 90.7% | $0.00814 | 129.67 |
| `starlette_route_precedence` | `cache_aware_full` | PASS | 5 | 15,090 | 74.6% | $0.00287 | 61.96 |
| `click_cli_option_parsing` | `cache_aware_full` | PASS | 7 | 20,442 | 80.8% | $0.00310 | 48.02 |
| `urllib3_retry_after_and_backoff` | `cache_aware_full` | PASS | 7 | 19,829 | 81.3% | $0.00323 | 61.37 |
| `dateutil_month_end_rollover` | `cache_aware_full` | PASS | 9 | 30,261 | 85.4% | $0.00453 | 76.01 |
| `jinja2_html_markup_double_escape` | `cache_aware_full` | PASS | 5 | 12,513 | 75.7% | $0.00218 | 46.05 |
| `rich_ansi_display_width` | `cache_aware_full` | PASS | 8 | 19,936 | 82.8% | $0.00310 | 84.43 |
| `pydantic_shared_mutable_default` | `cache_aware_full` | PASS | 5 | 13,854 | 73.0% | $0.00256 | 39.35 |
| `url_join_query_fragment` | `cache_aware_full` | PASS | 9 | 24,223 | 84.5% | $0.00352 | 91.17 |
| `ratelimit_token_bucket` | `cache_aware_full` | PASS | 6 | 16,505 | 76.8% | $0.00257 | 49.72 |
| `cursor_pagination_off_by_one` | `cache_aware_full` | PASS | 9 | 32,380 | 87.4% | $0.00554 | 45.45 |
