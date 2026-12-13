# 受限上下文实验 · 2026-12-12

**小任务能在压缩后继续完成，大仓库任务暴露了频繁压缩的问题。** 8K 实验里启用摘要的三组共 6 次修题都通过了测试，也都守住了预算，其中 4 次实际生成过摘要。在同一道 SWE-bench Pro 题上，16K 分层组 45 轮做了 32 次摘要，32K 分层组做了 3 次，两组都耗尽了轮次。仅凭这批样本，还无法认定摘要能提高长程任务通过率。

所有真实调用使用 `deepseek/deepseek-flash`。首轮发现 DeepSeek 的摘要输出上限没有生效，随后修正请求字段并复跑。下文优先报告修正后的 `capped_*` 批次。原始运行、连接错误和补跑均保留，未按成功与否筛选样本。

## 1. 窗口如何计量

- [五组配置](../../configs.py#L193) 共用单 Agent、语义工具、写后诊断、RepoMap 和缓存布局。原始窗口组关闭治理。其余各组共享相同的 [窗口投影](../../window.py#L14)，在治理之后按估算长度保留初始任务、最近用户消息和能容纳的最近几组工具调用。过大的最新工具结果可替换成存根，调用和结果一起保留或一起移除。原始会话不变。只有 `recall_*` 额外暴露 `session_recall` 及配套提示。
- 8K 取 8,192 个 token，预留 1,024，保留最近 2,048，摘要阈值 6,553。16K、32K 也分别预留窗口的 1/8、保留 1/4，阈值取 80%。历史摘要最多生成 768 个 token，单轮前半段摘要最多 384 个。一次压缩可能发出两次请求。
- 窗口是客户端治理预算，底层模型的物理窗口保持不变。主请求同时记录输入峰值和同一次请求的输入加输出峰值，后者不重复加推理 token。摘要逐请求单独检查。估算误差、不可裁剪的固定提示和实际输出长度都可能导致超限。
- **测试通过**按工作区最终验收命令的结果统计。结束时耗尽轮次，已经写入且通过测试的补丁仍计 PASS。**合规通过**另要求主请求用量可核对，主请求和摘要的输入加输出均不超过各自窗口。请求返回错误且未报告用量的情况单列。

## 2. 8K 五组修题对照

[逐任务报告](capped_8k/latest.md) · [原始指标](capped_8k/latest.json) · [执行轨迹](capped_8k/traces/)

使用 `httpx_header_case_folding` 和 `cursor_pagination_off_by_one`，每组每题一次，最多 25 轮、600 秒。峰值是两题中最高的那一次请求。费用为每题平均美元数。

| 组别 | 测试通过 | 合规通过 | 主请求峰值，输入 / 含输出 | 裁剪请求 | 压缩记录 | 平均费用 | 平均秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始窗口 | 2/2 | 按原窗口 2/2 | 6,914 / 7,444 | 0 | 0 | $0.00215 | 185.2 |
| 简单截断 | 2/2 | 1/2 | 8,348 / 8,456 | 6 | 0 | $0.00437 | 269.6 |
| 结构化摘要 | 2/2 | 2/2 | 6,579 / 7,063 | 0 | 4 | $0.00601 | 253.9 |
| 摘要 + Epoch | 2/2 | 2/2 | 6,186 / 6,543 | 0 | 1 | $0.00287 | 164.8 |
| 摘要 + Epoch + 召回 | 2/2 | 2/2 | 6,614 / 6,685 | 0 | 3 | $0.00441 | 178.7 |

8 次受限运行中 7 次合规通过。[分页截断组](capped_8k/traces/cursor_pagination_off_by_one__truncate_8k.trace.jsonl) 已裁剪 6 次，仍有 3 次仅输入超限，计入输出后共 5 次超限。这两个数字包含重叠请求。[分页纯摘要组](capped_8k/traces/cursor_pagination_off_by_one__summary_8k.trace.jsonl) 触发 `max_turns`，最终补丁通过测试。

这批修题共发生 8 次压缩、0 次 Epoch、0 次召回。原始窗口组这次的峰值也低于 8K。样本不足以分辨 Epoch、缓存成本门控或召回对完成率的独立贡献。相同路径再次调用 `read` 计为重复读取，换行段、修改后复查也可能计入，`bash` 读取不计入。

## 3. 延迟追问是否真正找回了信息

[受控历史构造与判分](../../recall_probe.py#L36) · [原始回答](capped_probe/latest.json) · [执行轨迹](capped_probe/traces/)

给两组提供相同的合成历史，先指定发布标签 `ORCHID-7351`，再把构建产物标签 `CIRRUS-49D8A2` 放在早期长日志中段，最后追问两个值。历史由脚本构造，摘要和回答使用真实模型。追问时唯一可选工具是 `session_recall`。用模型输入中是否可见、工具是否返回目标值、最终文本是否含完整标签三个条件核实召回。按标签内容评分，未强制最终回答恰好只有两个词。

| 首轮隐藏方式 | 召回工具 | 发布标签答对 | 首轮可见产物值 | 召回调用次数 | 工具返回产物值 | 最终答对产物值 |
| --- | --- | --- | --- | ---: | --- | --- |
| Epoch | 关 | 否 | 否 | 0 | 否 | 否 |
| Epoch | 开 | 是 | 否 | 4 | 是 | 是 |
| 摘要 | 关 | 是 | 否 | 0 | 否 | 否 |
| 摘要 | 开 | 是 | 否 | 3 | 是 | 是 |

早期发布标签在首轮 4/4 可见，回答中 3/4 正确。关闭召回的 Epoch 组输出了未执行的工具调用文本。开启召回的 Epoch 组在后续查询中还触发一次压缩，产生两次摘要请求。两条开启召回的轨迹都完成了隐藏值恢复。这个结果仅说明在指定探针中可以恢复原文，不能外推自然修题的收益或一般召回率。

## 4. 16K 与 32K 大仓库压力测试

选用 `swebench_pro_verified_18.jsonl` 中 `qutebrowser-01d1d149` 版本报告与下载通知题。历史 `cache_aware_full` 在这道题达到 77,768 个输入 token，用于选题。当前每组限制 45 轮、1,200 秒，在题目指定的 Docker 环境中验收。只比较截断与完整策略，两个因素同时变化，无法拆出召回的独立作用。

截断组没有摘要请求，沿用 [首轮原始对照](swe_pro/latest.json)。完整策略使用 [修正后重跑](capped_swe_pro/latest.json)。两批的并发数和模型轨迹不同。各组仅跑一道题，未以历史运行作为配对基线。

| 组别 | 最终验收 | 主请求峰值，输入 / 含输出 | 含输出超限 | 裁剪请求 | 摘要次数 | 召回调用 | 摘要费 | 总费用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 截断 16K | 失败 | 16,301 / 16,719 | 2 | 40 | 0 | 0 | $0 | $0.04260 |
| 完整策略 16K | 失败 | 14,925 / 15,197 | 0 | 0 | 32 | 1 | $0.02714 | $0.07204 |
| 截断 32K | 通过 | 31,105 / 32,662 | 0 | 30 | 0 | 0 | $0 | $0.06925 |
| 完整策略 32K | 失败 | 27,665 / 27,793 | 0 | 0 | 3 | 0 | $0.00476 | $0.02760 |

四组都触发了 `max_turns`。只有截断 32K 的[补丁](swe_pro/predictions.jsonl)通过测试。完整策略两组均未产出补丁，16K 有一次非空召回，未核实是否找回解题所需证据。两组 Epoch 都为零。

从 [完整策略轨迹](capped_swe_pro/traces/) 检查 `context_compaction` 与 `context_governance`。16K 在从零计数的第 8 至 14 轮连续压缩，成功改变上下文的治理 Hook 累计约 257.8 秒，包含等待摘要模型的时间。32K 对应约 28.8 秒。两组合计 35 次摘要请求都触及对应输出上限，存在信息截断的可能。当前证据无法将失败归因于某一项策略。下一步可固定一段工具历史，比较每次摘要前后实际释放的 token、下一次压缩间隔和早期约束保留率。

## 5. 首轮记录与费用核对

首轮适配器为 DeepSeek 发送 `max_completion_tokens`，单次摘要输出最高达 7,130 个 token。修正后显式设置 `max_tokens`，对支持推理、指定输出上限且思考等级为 `off` 的 DeepSeek 请求关闭思考。修正后的 47 次摘要请求，单次输出最高 768。不同运行的模型调用和工具路径都会变化，不把费用差异解释成该改动带来的固定降幅。

| 批次 | 运行数 | 已记录费用（美元） | 用途 |
| --- | ---: | ---: | --- |
| [首轮 8K](live_8k/latest.json) | 10 | 0.058903 | 9/10 通过。分页纯摘要组连接失败。原始窗口分页组末轮也出现连接错误，已有补丁通过测试 |
| [8K 连接错误补跑](retry_8k/latest.json) | 1 | 0.006923 | 补跑通过，首轮记录保持不变 |
| [首轮大仓库](swe_pro/latest.md) | 4 | 0.276069 | 完整策略 16K 在第 36 轮后超时，已写入 25 条摘要，摘要费约占本次费用 65% |
| [首轮追问](recall_probe/latest.json) | 4 | 0.002805 | 受控历史，开启召回的两次均找回隐藏值 |
| [修正后 8K](capped_8k/latest.md) | 10 | 0.039600 | 五组全部重跑 |
| [修正后大仓库](capped_swe_pro/latest.md) | 2 | 0.099646 | 重跑两组使用摘要的配置 |
| [修正后追问](capped_probe/latest.json) | 4 | 0.004100 | 四次独立追问 |

[离线核对结果](audit.json) 共 35 次真实运行，93 条压缩记录、94 次已记录摘要请求，估算费用 **$0.488046**，其中摘要 **$0.155565**。另有 [5 次无网络模拟](simulated/latest.md)，不计费用。统计使用仓库的 `ModelCost` 和模型返回的 `Usage`，不代表供应商账单。中断、超时或没有返回用量的请求可能产生额外费用。主请求 trace 的美元数保留六位小数，核对时按每次最多半个末位单位容差累计。

## 6. 复核与复跑

在仓库根目录执行以下命令，仅重算 `audit.json`，不调用模型。脚本读取每个子目录的 `latest.json` 与对应的 JSONL，检查压缩条数、单次用量、峰值、超限、召回次数与费用。旧版单请求摘要的输出从该条记录的 `usage` 恢复。

```powershell
.\.venv\Scripts\python.exe -B -m evals.audit_window evals/results/restricted_context
```

以下命令调用真实模型并产生费用，使用独立的临时输出目录。大仓库命令可复跑全部四组。首轮截断组与修正后完整组在不同批次执行，复跑结果可能不同。

```powershell
$out = Join-Path $env:TEMP ('stratum-window-' + [guid]::NewGuid())
$model = 'deepseek/deepseek-flash'
$task = 'instance_qutebrowser__qutebrowser-01d1d1494411380d97cac14614a829d3a69cecaf-v2ef375ac784985212b1805e1d0431dc8f1b3c171'
.\.venv\Scripts\python.exe -B -m evals.runner --model $model --configs window_reference truncate_8k summary_8k layered_8k recall_8k --tasks-file evals/tasks.json --tasks httpx_header_case_folding cursor_pagination_off_by_one --max-turns 25 --task-timeout 600 --concurrency 4 --output-dir "$out/capped_8k"
.\.venv\Scripts\python.exe -B -m evals.recall_probe --model $model --output-dir "$out/capped_probe"
.\.venv\Scripts\python.exe -B -m evals.runner --model $model --configs truncate_16k recall_16k truncate_32k recall_32k --tasks-file evals/datasets/swebench_pro_verified_18.jsonl --tasks $task --max-turns 45 --task-timeout 1200 --concurrency 2 --output-dir "$out/swe_pro" --predictions-out "$out/swe_pro/predictions.jsonl"
.\.venv\Scripts\python.exe -B -m evals.audit_window $out
```
