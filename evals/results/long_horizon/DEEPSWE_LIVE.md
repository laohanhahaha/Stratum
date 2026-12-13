# DeepSWE 1.1 自主编程实测 · 18 题样本

北京时间 2026-12-13 06:24:40，`deepseek/deepseek-flash`，`session_async_128k`。[逐题数据](deepswe_128k.json)

题库共 113 题，在可运行的 111 题中已判分 **18/111**，其中整题通过 **3/18（16.7%）**。未判分的任务不计入通过率。

当前状态为 `excluded` 2、`graded` 18、`network_interrupted` 1、`paused` 9、`queued` 83。

全部任务累计记录 13,864 次前台模型调用，按项目内单价估算总费用为 $6.8742，含历史中断的 848 次调用和 $0.3930。已判分任务的最终尝试占 $1.5676，暂停任务的最后一次尝试占 $3.4436。调用数按 llm_call 计，包含出错请求，不含后台摘要。费用包括已记录的摘要用量，实际扣费以账单为准。

## 已判分任务的表现

| 每题压缩次数 | 整题通过 / 已判分 | 请求次数中位数 | 压缩总次数 | 空补丁 |
| --- | ---: | ---: | ---: | ---: |
| 0 次 | 2/10（20.0%） | 64 | 0 | 0 |
| 1 次 | 1/2（50.0%） | 168 | 2 | 0 |
| 至少 2 次 | 0/6（0.0%） | 344 | 16 | 1 |

按每题最终判分的那一次运行统计。不同题目的难度和轮数不同，分组差异不能说明压缩对通过率的因果影响。

## 已判分任务的压缩与窗口

- 共提交 18 次压缩，提前就绪 17/18（94.4%），摘要触及输出上限 16/18（88.9%）。
- 有明确等待计时的切换为 18/18 次，其中 1 次需要等待。已计时的前台等待累计 0.343 秒，最长 0.343 秒。
- 有前后两次成功 API 输入记录的切换为 18/18 次。输入中位数从 104,642 变为 44,418 token，同组切换后本地估算中位数为 36,794 token。
- 前台峰值输入为 119,567 token，实报输入加输出超过 131,072 的请求共 0 次。工具输出保护触发 1 次。
- 已提交摘要使用 789,822 输入 token，估算 $0.1248。丢弃草稿 0/18（0.0%），可观测费用 $0.0000。

等待按 `foreground_wait_ms` 统计。未记录计时的同步回退单独留空，前台等待不包括生成主回复、工具执行和网络排队。本次仅运行一种调度策略，无法由此计算相对同步组的端到端提速。

切换后实报输入与估算之差最大的一次出现在 `wazero-multi-module-snapshots`，本地估算 36,049 token，下一次成功请求实报 87,624 token，占窗口的 66.9%。

## 判分明细

未通过的记录中，`tests_incomplete_or_failed` 12 题、`build_failure_in_log` 2 题、`empty_patch` 1 题。
`build_failure_in_log` 仅表示日志含编译失败信息，可能只涉及部分测试。

| 任务 | 得分 | 新增测试 | 回归测试 | 调用 | 压缩 | 峰值输入 | 结束状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `abs-stepped-slices` | 0 | 1/6 | 6/6 | 59 | 0 | 45,191 | tests_incomplete_or_failed |
| `actionlint-action-pinning-lint` | 1 | 55/55 | 145/145 | 83 | 0 | 69,739 | passed |
| `sqlite-utils-safe-import-checkpoints` | 0 | 55/60 | 1038/1038 | 308 | 2 | 104,594 | tests_incomplete_or_failed |
| `superjson-error-stack-serialization` | 0 | 78/80 | 113/116 | 49 | 0 | 38,719 | tests_incomplete_or_failed |
| `task-task-graph-export` | 1 | 20/20 | 17/17 | 88 | 0 | 77,687 | passed |
| `termenv-preserve-ansi-resets` | 0 | 28/35 | 87/87 | 63 | 0 | 40,280 | tests_incomplete_or_failed |
| `testem-bail-on-test-failure` | 0 | 73/90 | 489/489 | 71 | 0 | 82,558 | tests_incomplete_or_failed |
| `testem-per-launcher-reports` | 0 | 49/65 | 469/469 | 66 | 0 | 50,364 | tests_incomplete_or_failed |
| `textual-richlog-follow-state` | 0 | 14/20 | 6/6 | 162 | 1 | 104,159 | tests_incomplete_or_failed |
| `true-myth-iterable-collection-combinators` | 1 | 96/96 | 561/561 | 174 | 1 | 104,807 | passed |
| `ts-pattern-match-each` | 0 | 0/85 | 6/6 | 53 | 0 | 39,173 | tests_incomplete_or_failed |
| `updo-policy-alerting` | 0 | 11/17 | 123/123 | 48 | 0 | 52,448 | build_failure_in_log |
| `vitest-duration-sharding` | 0 | 52/56 | 24/24 | 247 | 2 | 104,713 | tests_incomplete_or_failed |
| `vulture-persistent-analysis-cache` | 0 | 0/24 | 295/295 | 379 | 2 | 104,746 | empty_patch |
| `wasmi-trap-coredumps` | 0 | 3/22 | 58/58 | 629 | 5 | 104,751 | tests_incomplete_or_failed |
| `wazero-multi-module-snapshots` | 0 | 0/78 | 2/2 | 99 | 2 | 119,567 | build_failure_in_log |
| `yaegi-go-embed-directives` | 0 | 36/38 | 58/58 | 424 | 3 | 104,769 | tests_incomplete_or_failed |
| `ytt-jsonpath-query-api` | 0 | 95/103 | 1/1 | 165 | 0 | 79,983 | tests_incomplete_or_failed |

## 评测范围与复核

- 题库版本 `0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea`。按题面从基线提交独立解题，未加载历史轨迹。每题只输入一次用户需求。
- 自建执行器在官方镜像中运行，解题与判分容器分离，均无网络及宿主目录挂载。仅提交从基线到 HEAD 的差异。使用题库自带的判分器，容器内存上限 6 GiB，结果不作为官方排行榜成绩。
- 每题只开放沙箱 Bash 工具，关闭 RepoMap，未配置轮次上限。解题限时 10,800 秒，判分限时 1,800 秒。这组数据覆盖单题内部的多轮工具使用，不能用于评估用户两次输入间的空闲时间。
- 窗口 131,072 token，摘要输出上限 768 token。异步策略约在 75% 启动预取，超过 80% 后按就绪情况和剩余空间提交，目标水位 35%。
- 早期正向进程逐请求创建客户端，后续反向及补跑进程复用连接。两种模式的耗时不宜直接比较。网络中断后重新开题，保留此前费用。已判分的任务不因低分重跑。
- 运行途中缩减了样本规模。样本来自题库首尾两批任务，完成顺序受任务时长影响，不能外推全量成绩。
- `abs-module-cache-flags` 暂停前最新尝试有 257 次调用、1 次压缩，未判分。
- `adaptix-name-mapping-aliases` 暂停前最新尝试有 252 次调用、1 次压缩，未判分。
- `aiomonitor-task-snapshots-diff` 暂停前最新尝试有 185 次调用、0 次压缩，未判分。
- `anko-default-function-arguments` 暂停前最新尝试有 191 次调用、3 次压缩，未判分。
- `tengo-callable-instance-isolation` 暂停前最新尝试有 1,300 次调用、9 次压缩，未判分。
- `tengo-destructuring-bindings` 暂停前最新尝试有 1,555 次调用、11 次压缩，未判分。
- `textual-kitty-key-phases` 暂停前最新尝试有 1,143 次调用、7 次压缩，未判分。
- `tomlkit-toml-table-converters` 暂停前最新尝试有 1,947 次调用、12 次压缩，未判分。
- `valibot-recursive-schema-composition` 暂停前最新尝试有 120 次调用、0 次压缩，未判分。
- 未执行 `bandit-interprocedural-taint-checks`（vulnerability discovery）。
- 未执行 `pwntools-tube-multiplexing`（offensive tooling）。
