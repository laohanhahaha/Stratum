# stratum Ablation Evaluation Report

- **Mode**: `live-api`
- **Model**: `deepseek/deepseek-flash`
- **Total Runs**: 6

## Summary by Configuration

| Config | Pass@1 | Avg Turns | Avg Prompt Tok | Peak Tok | Cache Hit | Missed Tok | Epochs | Compactions | Subagent $ | Avg Cost ($) | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cache_aware_full` | 100.0% | 38.3 | 1,272,084 | 62,505 | 97.5% | 0 | 0 | 0 | $0.00000 | $0.02188 | 561.8 |
| `multi_agent_same` | 100.0% | 22.3 | 557,466 | 49,780 | 96.9% | 0 | 0 | 0 | $0.00676 | $0.01910 | 490.1 |

## Paired Ablation vs `cache_aware_full`

| Candidate | Shared | Both PASS | Wins (+Only) | Losses (-Only) | ΔPass@1 | ΔAvg Cost | ΔAvg Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multi_agent_same` | 3 | 3 | +0 | -0 | +0.0pp | -12.7% | -12.8% |

## Per-Task Breakdown

| Task | Config | Status | Turns | Prompt Tok | Cache Hit | Epochs | Cost ($) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `cache_aware_full` | PASS | 34 | 756,732 | 97.3% | 0 | $0.01423 | 510.44 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `cache_aware_full` | PASS | 35 | 1,358,297 | 97.5% | 0 | $0.02567 | 825.37 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `cache_aware_full` | PASS | 46 | 1,701,222 | 97.6% | 0 | $0.02574 | 349.56 |
| `instance_ansible__ansible-0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8-v30a923fb5c164d6cd18280c02422f75e611e8fb2` | `multi_agent_same` | PASS | 16 | 205,251 | 96.2% | 0 | $0.01228 | 394.87 |
| `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | `multi_agent_same` | PASS | 18 | 344,560 | 96.2% | 0 | $0.02001 | 573.23 |
| `instance_NodeBB__NodeBB-04998908ba6721d64eba79ae3b65a351dcfbc5b5-vnan` | `multi_agent_same` | PASS | 33 | 1,122,587 | 97.2% | 0 | $0.02502 | 502.16 |
