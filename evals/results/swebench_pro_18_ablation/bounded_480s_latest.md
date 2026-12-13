# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 72

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Subagent $ | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 61.1% | 26.7 | 590,116 | 59,398 | 96.0% | 0 | 0 | 0 | $0.00000 | $0.01246 | 454.2 |
| `naive_per_turn_masking` | 16.7% | 20.8 | 186,687 | 28,821 | 76.0% | 367,144 | 307 | 0 | $0.00000 | $0.00938 | 421.8 |
| `cache_aware_full` | 44.4% | 19.4 | 449,776 | 63,228 | 95.1% | 0 | 0 | 0 | $0.00000 | $0.01021 | 469.2 |
| `multi_agent_same` | 27.8% | 13.0 | 197,369 | 41,783 | 92.2% | 0 | 0 | 0 | $0.00253 | $0.00928 | 523.4 |

## Paired Ablation vs `baseline`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_per_turn_masking` | 18 | 3 | +0 | -8 | -44.4pp | -24.7% | -7.1% |
| `cache_aware_full` | 18 | 7 | +1 | -4 | -16.7pp | -18.0% | +3.3% |
| `multi_agent_same` | 18 | 4 | +1 | -7 | -33.3pp | -25.5% | +15.2% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 7 | 1 | 4 | 2 | 0 | 0 |
| `naive_per_turn_masking` | 15 | 7 | 5 | 3 | 0 | 0 |
| `cache_aware_full` | 10 | 3 | 6 | 1 | 0 | 0 |
| `multi_agent_same` | 13 | 0 | 12 | 0 | 0 | 1 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `baseline` | PASS | 19 | 170,478 | 94.2% | 0 | $0.00486 | 301.85 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `baseline` | PASS | 18 | 157,280 | 93.4% | 0 | $0.00644 | 326.25 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `baseline` | FAIL (timeout) | 31 | 515,115 | 94.5% | 0 | $0.01405 | 500.61 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `baseline` | PASS | 35 | 819,441 | 97.1% | 0 | $0.01512 | 546.50 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `baseline` | PASS | 35 | 606,781 | 96.5% | 0 | $0.01180 | 385.14 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `baseline` | PASS | 13 | 94,343 | 90.5% | 0 | $0.00359 | 164.17 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `baseline` | FAIL (timeout) | 21 | 350,780 | 93.5% | 0 | $0.00820 | 515.37 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `baseline` | PASS | 18 | 350,420 | 94.4% | 0 | $0.01382 | 360.59 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `baseline` | PASS | 32 | 814,650 | 97.0% | 0 | $0.02215 | 571.28 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `baseline` | PASS | 35 | 894,313 | 96.7% | 0 | $0.01462 | 493.42 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `baseline` | FAIL (budget_exceeded) | 35 | 1,368,590 | 96.4% | 0 | $0.01938 | 476.98 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `baseline` | FAIL (timeout) | 18 | 296,700 | 94.6% | 0 | $0.01350 | 608.96 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `baseline` | FAIL (budget_exceeded) | 35 | 915,425 | 97.0% | 0 | $0.01507 | 430.64 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `baseline` | FAIL (timeout) | 23 | 507,557 | 93.4% | 0 | $0.01151 | 605.92 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `baseline` | PASS | 35 | 535,696 | 96.4% | 0 | $0.00946 | 570.51 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `baseline` | PASS | 35 | 1,108,033 | 96.9% | 0 | $0.01918 | 506.19 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `baseline` | PASS | 33 | 1,059,080 | 96.4% | 0 | $0.01863 | 578.03 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `baseline` | FAIL (test_failed) | 9 | 57,411 | 80.0% | 0 | $0.00286 | 233.01 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `naive_per_turn_masking` | PASS | 30 | 268,667 | 87.2% | 22 | $0.00997 | 390.85 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `naive_per_turn_masking` | FAIL (test_failed) | 25 | 156,454 | 85.4% | 23 | $0.00492 | 350.35 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 35 | 339,757 | 82.1% | 29 | $0.01393 | 480.59 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 35 | 309,712 | 81.8% | 30 | $0.01264 | 436.14 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `naive_per_turn_masking` | PASS | 34 | 389,659 | 84.5% | 18 | $0.01719 | 506.21 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `naive_per_turn_masking` | PASS | 19 | 111,028 | 75.3% | 16 | $0.00577 | 248.66 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `naive_per_turn_masking` | FAIL (timeout) | 25 | 269,938 | 76.5% | 22 | $0.01360 | 526.51 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `naive_per_turn_masking` | FAIL (test_failed) | 13 | 80,676 | 59.7% | 8 | $0.00561 | 202.41 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 35 | 335,341 | 82.5% | 33 | $0.01157 | 511.26 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `naive_per_turn_masking` | FAIL (timeout) | 26 | 276,337 | 66.6% | 24 | $0.01764 | 510.23 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `naive_per_turn_masking` | FAIL (test_failed) | 15 | 112,737 | 60.7% | 13 | $0.00828 | 420.14 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `naive_per_turn_masking` | FAIL (test_failed) | 5 | 27,383 | 45.3% | 3 | $0.00266 | 208.93 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `naive_per_turn_masking` | FAIL (test_failed) | 4 | 14,497 | 53.0% | 2 | $0.00144 | 379.57 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `naive_per_turn_masking` | FAIL (test_failed) | 2 | 3,710 | 0.0% | 0 | $0.00068 | 336.49 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `naive_per_turn_masking` | FAIL (test_failed) | 2 | 3,824 | 0.0% | 0 | $0.00063 | 305.32 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `naive_per_turn_masking` | FAIL (timeout) | 23 | 200,323 | 66.9% | 21 | $0.01289 | 547.67 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `naive_per_turn_masking` | FAIL (timeout) | 24 | 212,815 | 72.5% | 22 | $0.01177 | 664.88 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `naive_per_turn_masking` | FAIL (timeout) | 23 | 247,501 | 59.9% | 21 | $0.01763 | 566.62 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `cache_aware_full` | PASS | 11 | 113,318 | 92.9% | 0 | $0.00479 | 347.71 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `cache_aware_full` | FAIL (test_failed) | 9 | 66,010 | 92.1% | 0 | $0.00333 | 303.42 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `cache_aware_full` | FAIL (timeout) | 17 | 320,773 | 93.2% | 0 | $0.00733 | 511.56 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `cache_aware_full` | PASS | 21 | 340,599 | 94.9% | 0 | $0.00917 | 566.21 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `cache_aware_full` | PASS | 20 | 393,311 | 94.7% | 0 | $0.01034 | 510.75 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `cache_aware_full` | PASS | 10 | 90,835 | 89.6% | 0 | $0.00304 | 174.29 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `cache_aware_full` | FAIL (timeout) | 26 | 564,235 | 95.1% | 0 | $0.01142 | 529.64 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `cache_aware_full` | PASS | 20 | 470,155 | 95.3% | 0 | $0.01429 | 495.86 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `cache_aware_full` | FAIL (timeout) | 27 | 532,910 | 95.8% | 0 | $0.01420 | 604.73 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `cache_aware_full` | PASS | 25 | 878,789 | 95.3% | 0 | $0.01614 | 505.41 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `cache_aware_full` | FAIL (timeout) | 24 | 789,255 | 94.7% | 0 | $0.01441 | 545.50 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `cache_aware_full` | PASS | 10 | 166,308 | 90.0% | 0 | $0.00814 | 549.08 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `cache_aware_full` | FAIL (test_failed) | 8 | 58,529 | 84.0% | 0 | $0.00216 | 324.38 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `cache_aware_full` | FAIL (test_failed) | 8 | 78,075 | 82.3% | 0 | $0.00291 | 319.54 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `cache_aware_full` | FAIL (timeout) | 28 | 532,955 | 96.0% | 0 | $0.01652 | 609.65 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `cache_aware_full` | PASS | 35 | 1,399,817 | 96.9% | 0 | $0.02214 | 600.53 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `cache_aware_full` | FAIL (budget_exceeded) | 35 | 1,124,050 | 96.8% | 0 | $0.01852 | 403.17 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `cache_aware_full` | FAIL (timeout) | 15 | 176,044 | 91.4% | 0 | $0.00493 | 544.61 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `multi_agent_same` | PASS | 12 | 114,313 | 95.2% | 0 | $0.00921 | 552.84 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `multi_agent_same` | PASS | 17 | 258,405 | 94.9% | 0 | $0.01220 | 589.52 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `multi_agent_same` | FAIL (timeout) | 11 | 141,012 | 87.9% | 0 | $0.00643 | 499.83 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `multi_agent_same` | FAIL (runtime_error) | 0 | 0 | 0.0% | 0 | $0.00000 | 93.78 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `multi_agent_same` | PASS | 17 | 166,663 | 92.4% | 0 | $0.00661 | 525.49 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `multi_agent_same` | PASS | 12 | 97,676 | 90.7% | 0 | $0.00761 | 406.56 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `multi_agent_same` | FAIL (timeout) | 8 | 55,423 | 80.1% | 0 | $0.00371 | 536.18 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `multi_agent_same` | FAIL (timeout) | 9 | 108,349 | 86.9% | 0 | $0.00922 | 499.15 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `multi_agent_same` | FAIL (timeout) | 15 | 302,797 | 92.1% | 0 | $0.01708 | 649.37 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `multi_agent_same` | FAIL (timeout) | 17 | 368,939 | 92.5% | 0 | $0.01478 | 514.70 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `multi_agent_same` | FAIL (timeout) | 21 | 515,681 | 94.6% | 0 | $0.01385 | 592.83 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `multi_agent_same` | FAIL (timeout) | 12 | 160,530 | 88.1% | 0 | $0.01598 | 563.83 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `multi_agent_same` | FAIL (timeout) | 4 | 21,125 | 70.9% | 0 | $0.00198 | 580.18 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `multi_agent_same` | FAIL (timeout) | 4 | 15,198 | 65.7% | 0 | $0.00341 | 598.36 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `multi_agent_same` | FAIL (timeout) | 10 | 87,897 | 84.0% | 0 | $0.00542 | 665.15 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `multi_agent_same` | FAIL (timeout) | 12 | 153,343 | 89.1% | 0 | $0.00988 | 548.68 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `multi_agent_same` | FAIL (timeout) | 18 | 419,409 | 92.1% | 0 | $0.01618 | 553.35 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `multi_agent_same` | PASS | 35 | 565,880 | 96.5% | 0 | $0.01343 | 452.11 |
