# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 72

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Subagent $ | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 83.3% | 34.5 | 920,048 | 72,533 | 97.3% | 0 | 0 | 0 | $0.00000 | $0.01594 | 768.8 |
| `naive_per_turn_masking` | 16.7% | 27.2 | 297,312 | 28,821 | 84.9% | 333,468 | 406 | 0 | $0.00000 | $0.00998 | 462.3 |
| `cache_aware_full` | 83.3% | 29.1 | 1,073,214 | 93,166 | 97.3% | 0 | 0 | 0 | $0.00000 | $0.01665 | 687.2 |
| `multi_agent_same` | 72.2% | 34.7 | 1,206,488 | 86,465 | 98.0% | 0 | 0 | 0 | $0.00429 | $0.02137 | 844.8 |

## Paired Ablation vs `baseline`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_per_turn_masking` | 18 | 3 | +0 | -12 | -66.7pp | -37.4% | -39.9% |
| `cache_aware_full` | 18 | 13 | +2 | -2 | +0.0pp | +4.4% | -10.6% |
| `multi_agent_same` | 18 | 12 | +1 | -3 | -11.1pp | +34.0% | +9.9% |

## Failure Attribution

| Config | Failed | test_failed | timeout | budget_exceeded | stuck_loop | runtime_error |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 3 | 2 | 1 | 0 | 0 | 0 |
| `naive_per_turn_masking` | 15 | 11 | 0 | 3 | 0 | 1 |
| `cache_aware_full` | 3 | 3 | 0 | 0 | 0 | 0 |
| `multi_agent_same` | 5 | 5 | 0 | 0 | 0 | 0 |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `baseline` | PASS | 19 | 170,478 | 94.2% | 0 | $0.00486 | 301.85 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `baseline` | PASS | 18 | 157,280 | 93.4% | 0 | $0.00644 | 326.25 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `baseline` | PASS | 55 | 1,838,069 | 98.0% | 0 | $0.02644 | 1068.19 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `baseline` | PASS | 35 | 819,441 | 97.1% | 0 | $0.01512 | 546.50 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `baseline` | PASS | 35 | 606,781 | 96.5% | 0 | $0.01180 | 385.14 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `baseline` | PASS | 13 | 94,343 | 90.5% | 0 | $0.00359 | 164.17 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `baseline` | PASS | 41 | 1,083,501 | 97.4% | 0 | $0.01772 | 1857.54 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `baseline` | PASS | 18 | 350,420 | 94.4% | 0 | $0.01382 | 360.59 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `baseline` | PASS | 32 | 814,650 | 97.0% | 0 | $0.02215 | 571.28 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `baseline` | PASS | 35 | 894,313 | 96.7% | 0 | $0.01462 | 493.42 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `baseline` | FAIL (timeout) | 57 | 2,485,122 | 98.1% | 0 | $0.03236 | 1916.71 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `baseline` | PASS | 29 | 667,873 | 97.1% | 0 | $0.01547 | 1867.38 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `baseline` | FAIL (test_failed) | 64 | 1,577,493 | 98.2% | 0 | $0.02071 | 805.54 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `baseline` | PASS | 58 | 2,240,889 | 98.1% | 0 | $0.03178 | 1285.81 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `baseline` | PASS | 35 | 535,696 | 96.4% | 0 | $0.00946 | 570.51 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `baseline` | PASS | 35 | 1,108,033 | 96.9% | 0 | $0.01918 | 506.19 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `baseline` | PASS | 33 | 1,059,080 | 96.4% | 0 | $0.01863 | 578.03 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `baseline` | FAIL (test_failed) | 9 | 57,411 | 80.0% | 0 | $0.00286 | 233.01 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `naive_per_turn_masking` | PASS | 30 | 268,667 | 87.2% | 22 | $0.00997 | 390.85 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `naive_per_turn_masking` | FAIL (test_failed) | 25 | 156,454 | 85.4% | 23 | $0.00492 | 350.35 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `naive_per_turn_masking` | FAIL (test_failed) | 26 | 231,429 | 77.3% | 17 | $0.01133 | 356.96 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `naive_per_turn_masking` | FAIL (runtime_error) | 2 | 3,604 | 95.9% | 0 | $0.00011 | 345.90 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `naive_per_turn_masking` | PASS | 34 | 389,659 | 84.5% | 18 | $0.01719 | 506.21 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `naive_per_turn_masking` | PASS | 19 | 111,028 | 75.3% | 16 | $0.00577 | 248.66 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `naive_per_turn_masking` | FAIL (test_failed) | 2 | 4,074 | 94.3% | 0 | $0.00014 | 145.53 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `naive_per_turn_masking` | FAIL (test_failed) | 13 | 80,676 | 59.7% | 8 | $0.00561 | 202.41 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 80 | 1,099,536 | 90.3% | 76 | $0.02547 | 1074.40 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `naive_per_turn_masking` | FAIL (test_failed) | 6 | 44,499 | 46.3% | 4 | $0.00434 | 123.78 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `naive_per_turn_masking` | FAIL (test_failed) | 15 | 112,737 | 60.7% | 13 | $0.00828 | 420.14 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `naive_per_turn_masking` | FAIL (test_failed) | 5 | 27,383 | 45.3% | 3 | $0.00266 | 208.93 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `naive_per_turn_masking` | FAIL (test_failed) | 4 | 14,497 | 53.0% | 2 | $0.00144 | 379.57 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `naive_per_turn_masking` | FAIL (test_failed) | 2 | 3,710 | 0.0% | 0 | $0.00068 | 336.49 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `naive_per_turn_masking` | FAIL (test_failed) | 2 | 3,824 | 0.0% | 0 | $0.00063 | 305.32 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `naive_per_turn_masking` | FAIL (test_failed) | 65 | 768,842 | 88.2% | 55 | $0.02308 | 934.01 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 80 | 1,025,230 | 85.7% | 72 | $0.02983 | 1149.79 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `naive_per_turn_masking` | FAIL (budget_exceeded) | 80 | 1,005,765 | 86.2% | 77 | $0.02826 | 841.65 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `cache_aware_full` | PASS | 11 | 113,318 | 92.9% | 0 | $0.00479 | 347.71 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `cache_aware_full` | FAIL (test_failed) | 9 | 66,010 | 92.1% | 0 | $0.00333 | 303.42 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `cache_aware_full` | PASS | 50 | 2,370,048 | 97.8% | 0 | $0.03060 | 885.69 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `cache_aware_full` | PASS | 21 | 340,599 | 94.9% | 0 | $0.00917 | 566.21 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `cache_aware_full` | PASS | 20 | 393,311 | 94.7% | 0 | $0.01034 | 510.75 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `cache_aware_full` | PASS | 10 | 90,835 | 89.6% | 0 | $0.00304 | 174.29 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `cache_aware_full` | PASS | 40 | 1,310,130 | 97.5% | 0 | $0.01786 | 1839.10 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `cache_aware_full` | PASS | 20 | 470,155 | 95.3% | 0 | $0.01429 | 495.86 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `cache_aware_full` | PASS | 52 | 1,951,649 | 98.4% | 0 | $0.03287 | 829.13 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `cache_aware_full` | PASS | 25 | 878,789 | 95.3% | 0 | $0.01614 | 505.41 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `cache_aware_full` | PASS | 60 | 3,183,920 | 98.3% | 0 | $0.03729 | 1810.46 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `cache_aware_full` | PASS | 10 | 166,308 | 90.0% | 0 | $0.00814 | 549.08 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `cache_aware_full` | FAIL (test_failed) | 8 | 58,529 | 84.0% | 0 | $0.00216 | 324.38 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `cache_aware_full` | FAIL (test_failed) | 8 | 78,075 | 82.3% | 0 | $0.00291 | 319.54 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `cache_aware_full` | PASS | 38 | 1,493,126 | 97.1% | 0 | $0.02317 | 634.11 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `cache_aware_full` | PASS | 35 | 1,399,817 | 96.9% | 0 | $0.02214 | 600.53 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `cache_aware_full` | PASS | 56 | 3,312,356 | 98.2% | 0 | $0.03957 | 948.57 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `cache_aware_full` | PASS | 50 | 1,640,873 | 97.7% | 0 | $0.02197 | 725.56 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `multi_agent_same` | PASS | 12 | 114,313 | 95.2% | 0 | $0.00921 | 552.84 |
| `instance_internetarchive__openlibrary-00bec1e7c8f3272c469a58e1377df03f955ed478-v13642507b4fc1f8d234172bf8129942da2c2ca26` | `multi_agent_same` | PASS | 17 | 258,405 | 94.9% | 0 | $0.01220 | 589.52 |
| `instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171` | `multi_agent_same` | PASS | 51 | 2,233,014 | 97.9% | 0 | $0.03586 | 852.07 |
| `instance_ansible__ansible-0fd88717c953b92ed8a50495d55e630eb5d59166-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5` | `multi_agent_same` | PASS | 26 | 592,770 | 96.5% | 0 | $0.01833 | 485.98 |
| `instance_internetarchive__openlibrary-03095f2680f7516fca35a58e665bf2a41f006273-v8717e18970bcdc4e0d2cea3b1527752b21e74866` | `multi_agent_same` | PASS | 17 | 166,663 | 92.4% | 0 | $0.00661 | 525.49 |
| `instance_qutebrowser__qutebrowser-0833b5f6f140d04200ec91605f88704dd18e2970-v059c6fdc75567943479b23ebca7c07b5e9a7f34c` | `multi_agent_same` | PASS | 12 | 97,676 | 90.7% | 0 | $0.00761 | 406.56 |
| `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | `multi_agent_same` | PASS | 41 | 910,798 | 97.9% | 0 | $0.02235 | 1852.82 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `multi_agent_same` | FAIL (test_failed) | 2 | 4,426 | 95.4% | 0 | $0.00559 | 186.33 |
| `instance_gravitational__teleport-005dcb16bacc6a5d5890c4cd302ccfd4298e275d-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` | `multi_agent_same` | PASS | 66 | 3,183,689 | 99.0% | 0 | $0.05134 | 1173.71 |
| `instance_navidrome__navidrome-0130c6dc13438b48cf0fdfab08a89e357b5517c9` | `multi_agent_same` | PASS | 41 | 1,293,211 | 97.4% | 0 | $0.02153 | 675.11 |
| `instance_flipt-io__flipt-05d7234fa582df632f70a7cd10194d61bd7043b9` | `multi_agent_same` | FAIL (test_failed) | 32 | 1,132,925 | 95.8% | 0 | $0.02195 | 676.05 |
| `instance_future-architect__vuls-030b2e03525d68d74cb749959aac2d7f3fc0effa` | `multi_agent_same` | FAIL (test_failed) | 3 | 9,515 | 95.5% | 0 | $0.00440 | 367.20 |
| `instance_NodeBB__NodeBB-00c70ce7b0541cfc94afe567921d7668cdc8f4ac-vnan` | `multi_agent_same` | FAIL (test_failed) | 73 | 2,512,589 | 98.8% | 0 | $0.03096 | 1861.50 |
| `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | `multi_agent_same` | PASS | 26 | 605,664 | 96.1% | 0 | $0.01444 | 910.80 |
| `instance_protonmail__webclients-01b519cd49e6a24d9a05d2eb97f54e420740072e` | `multi_agent_same` | PASS | 61 | 3,082,147 | 98.5% | 0 | $0.03439 | 1805.60 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `multi_agent_same` | PASS | 42 | 1,296,961 | 97.9% | 0 | $0.02988 | 920.26 |
| `instance_tutao__tutanota-51818218c6ae33de00cbea3a4d30daac8c34142e-vc4e41fd0029957297843cb9dec4a25c7c756f029` | `multi_agent_same` | FAIL (test_failed) | 67 | 3,656,129 | 98.6% | 0 | $0.04456 | 912.52 |
| `instance_tutao__tutanota-de49d486feef842101506adf040a0f00ded59519-v10a26bfb45a064b93f4fc044a0254925037b88f1` | `multi_agent_same` | PASS | 35 | 565,880 | 96.5% | 0 | $0.01343 | 452.11 |
