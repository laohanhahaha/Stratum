# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 28

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 57.1% | 23.9 | 613,617 | 48,591 | 94.8% | 0 | 0 | 0 | $0.01301 | 409.7 |
| `naive_per_turn_masking` | 14.3% | 29.1 | 345,984 | 23,430 | 84.3% | 138,745 | 156 | 0 | $0.01298 | 410.8 |
| `cache_aware_full` | 28.6% | 24.3 | 728,314 | 77,160 | 95.3% | 36,611 | 4 | 0 | $0.01455 | 402.2 |
| `multi_agent_same` | 57.1% | 23.9 | 730,420 | 73,060 | 95.7% | 0 | 1 | 0 | $0.01547 | 320.3 |

## Paired Ablation vs `baseline`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_per_turn_masking` | 7 | 1 | +0 | -3 | -42.9pp | -0.3% | +0.3% |
| `cache_aware_full` | 7 | 2 | +0 | -2 | -28.6pp | +11.8% | -1.8% |
| `multi_agent_same` | 7 | 3 | +1 | -1 | +0.0pp | +18.9% | -21.8% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 3 | 0 | 3 | 0 | 0 | 0 |
| `naive_per_turn_masking` | 6 | 1 | 3 | 2 | 0 | 0 |
| `cache_aware_full` | 5 | 1 | 4 | 0 | 0 | 0 |
| `multi_agent_same` | 3 | 1 | 2 | 0 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `sympy__sympy.c1097516.test_nullspace.f14fc970.lv1` | `baseline` | FAIL (timeout) | 30 | 833,771 | 95.6% | 0 | $0.01374 | 500.04 |
| `sympy__sympy.c1097516.test_smtlib.69d52b90.lv1` | `baseline` | FAIL (timeout) | 23 | 459,204 | 94.5% | 0 | $0.01145 | 490.41 |
| `mwaskom__seaborn.7001ebe7.test_regression.ce8c62e2.lv1` | `baseline` | PASS | 29 | 797,291 | 95.2% | 0 | $0.01543 | 425.04 |
| `mwaskom__seaborn.7001ebe7.test_bar.123ed709.lv1` | `baseline` | PASS | 22 | 600,068 | 92.9% | 0 | $0.01234 | 327.50 |
| `mwaskom__seaborn.7001ebe7.test_scales.d9dcdef6.lv1` | `baseline` | PASS | 26 | 842,551 | 95.4% | 0 | $0.01305 | 376.70 |
| `mwaskom__seaborn.7001ebe7.test_statistics.0f2ae277.lv1` | `baseline` | PASS | 18 | 413,156 | 93.1% | 0 | $0.00963 | 309.72 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `baseline` | FAIL (timeout) | 19 | 349,276 | 96.2% | 0 | $0.01544 | 438.48 |
| `sympy__sympy.c1097516.test_nullspace.f14fc970.lv1` | `naive_per_turn_masking` | FAIL (timeout) | 35 | 483,236 | 87.0% | 26 | $0.01521 | 510.94 |
| `sympy__sympy.c1097516.test_smtlib.69d52b90.lv1` | `naive_per_turn_masking` | FAIL (timeout) | 31 | 334,567 | 80.1% | 27 | $0.01501 | 502.68 |
| `mwaskom__seaborn.7001ebe7.test_regression.ce8c62e2.lv1` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 35 | 488,338 | 85.9% | 29 | $0.01614 | 398.99 |
| `mwaskom__seaborn.7001ebe7.test_bar.123ed709.lv1` | `naive_per_turn_masking` | FAIL (timeout) | 33 | 368,863 | 81.4% | 24 | $0.01582 | 449.14 |
| `mwaskom__seaborn.7001ebe7.test_scales.d9dcdef6.lv1` | `naive_per_turn_masking` | PASS | 17 | 272,620 | 87.6% | 8 | $0.00946 | 307.11 |
| `mwaskom__seaborn.7001ebe7.test_statistics.0f2ae277.lv1` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 35 | 308,868 | 84.7% | 29 | $0.00985 | 386.40 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `naive_per_turn_masking` | FAIL (test_failed) | 18 | 165,394 | 80.3% | 13 | $0.00935 | 320.01 |
| `sympy__sympy.c1097516.test_nullspace.f14fc970.lv1` | `cache_aware_full` | FAIL (test_failed) | 2 | 7,405 | 96.8% | 0 | $0.00015 | 139.22 |
| `sympy__sympy.c1097516.test_smtlib.69d52b90.lv1` | `cache_aware_full` | FAIL (timeout) | 25 | 481,167 | 96.0% | 0 | $0.00977 | 498.33 |
| `mwaskom__seaborn.7001ebe7.test_regression.ce8c62e2.lv1` | `cache_aware_full` | PASS | 27 | 757,358 | 96.7% | 0 | $0.01413 | 436.08 |
| `mwaskom__seaborn.7001ebe7.test_bar.123ed709.lv1` | `cache_aware_full` | FAIL (timeout) | 24 | 940,245 | 89.1% | 4 | $0.02660 | 442.46 |
| `mwaskom__seaborn.7001ebe7.test_scales.d9dcdef6.lv1` | `cache_aware_full` | FAIL (timeout) | 34 | 1,426,900 | 97.1% | 0 | $0.01874 | 454.09 |
| `mwaskom__seaborn.7001ebe7.test_statistics.0f2ae277.lv1` | `cache_aware_full` | PASS | 32 | 819,159 | 96.1% | 0 | $0.01358 | 405.80 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `cache_aware_full` | FAIL (timeout) | 26 | 665,961 | 96.9% | 0 | $0.01885 | 439.59 |
| `sympy__sympy.c1097516.test_nullspace.f14fc970.lv1` | `multi_agent_same` | FAIL (test_failed) | 4 | 26,934 | 66.5% | 0 | $0.00173 | 154.19 |
| `sympy__sympy.c1097516.test_smtlib.69d52b90.lv1` | `multi_agent_same` | FAIL (timeout) | 30 | 914,548 | 95.8% | 0 | $0.01679 | 499.96 |
| `mwaskom__seaborn.7001ebe7.test_regression.ce8c62e2.lv1` | `multi_agent_same` | PASS | 35 | 1,317,223 | 96.9% | 0 | $0.02536 | 346.01 |
| `mwaskom__seaborn.7001ebe7.test_bar.123ed709.lv1` | `multi_agent_same` | PASS | 18 | 524,532 | 93.0% | 0 | $0.01175 | 198.54 |
| `mwaskom__seaborn.7001ebe7.test_scales.d9dcdef6.lv1` | `multi_agent_same` | PASS | 24 | 681,367 | 95.6% | 0 | $0.01192 | 318.28 |
| `mwaskom__seaborn.7001ebe7.test_statistics.0f2ae277.lv1` | `multi_agent_same` | FAIL (timeout) | 33 | 1,128,780 | 96.4% | 1 | $0.02951 | 444.19 |
| `mwaskom__seaborn.7001ebe7.test_algorithms.1f0181c2.lv1` | `multi_agent_same` | PASS | 23 | 519,553 | 95.2% | 0 | $0.01121 | 281.20 |
