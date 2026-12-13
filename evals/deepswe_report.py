"""Render a DeepSWE snapshot without reading task text or invoking the model."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from .configs import ABLATION_CONFIGS


def ratio(count: int, total: int) -> str:
    return f"{count}/{total}（{count / total:.1%}）" if total else "—"


def median_value(values: list[int]) -> str:
    return f"{median(values):,.0f}" if values else "—"


def render(snapshot: dict[str, Any], filename: str) -> str:
    rows = snapshot["tasks"]
    graded = [row for row in rows if row["status"] == "graded"]
    excluded = [row for row in rows if row["status"] == "excluded"]
    paused = [row for row in rows if row["status"] == "paused"]
    total = len(rows) - len(excluded)
    running = any(row["status"] in ("preparing", "solving", "submitted", "grading") for row in rows)
    phase = "阶段快照" if running else f"{len(graded)} 题样本"
    settings = ABLATION_CONFIGS[snapshot["config"]].compaction_settings
    window = settings.max_context_tokens
    assert window is not None
    stamp = datetime.fromisoformat(snapshot["snapshot_utc"]).astimezone(timezone(timedelta(hours=8)))
    switches = [item for row in graded for item in row.get("switches", [])]
    waits = [item["wait_ms"] for item in switches if item["wait_ms"] is not None]
    ready = [item["ready"] for item in switches if item["ready"] is not None]
    truncated = [item["truncated"] for item in switches if item["truncated"] is not None]
    paired = [item for item in switches if item["next_prompt"] and item["previous_prompt"]]
    after = [item["next_prompt"] for item in paired]
    prefetched = sum(row.get("prefetches", 0) for row in graded)
    discarded = sum(row.get("discarded", 0) for row in graded)
    previous_calls = sum(row.get("previous_calls", 0) for row in rows)
    previous_cost = sum(row.get("previous_cost_usd", 0) for row in rows)
    paused_cost = sum(row.get("cost_usd", 0) for row in paused)
    graded_cost = sum(row.get("cost_usd", 0) for row in graded)
    statuses = "、".join(f"`{status}` {count}" for status, count in sorted(snapshot["counts"].items()))
    lines = [
        f"# DeepSWE 1.1 自主编程实测 · {phase}", "",
        f"北京时间 {stamp:%Y-%m-%d %H:%M:%S}，`{snapshot['model']}`，`{snapshot['config']}`。"
        f"[逐题数据]({filename})", "",
        f"题库共 {len(rows)} 题，在可运行的 {total} 题中已判分 **{len(graded)}/{total}**，"
        f"其中整题通过 **{ratio(snapshot['passed'], len(graded))}**。未判分的任务不计入通过率。", "",
        f"当前状态为 {statuses}。", "",
        f"全部任务累计记录 {snapshot['calls']:,} 次前台模型调用，按项目内单价估算总费用为 "
        f"${snapshot['known_cost_usd']:.4f}，含历史中断的 {previous_calls:,} 次调用和 ${previous_cost:.4f}。"
        f"已判分任务的最终尝试占 ${graded_cost:.4f}，暂停任务的最后一次尝试占 ${paused_cost:.4f}。"
        "调用数按 llm_call 计，包含出错请求，不含后台摘要。费用包括已记录的摘要用量，实际扣费以账单为准。", "",
        "## 已判分任务的表现", "",
        "| 每题压缩次数 | 整题通过 / 已判分 | 请求次数中位数 | 压缩总次数 | 空补丁 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bucket, label in enumerate(("0 次", "1 次", "至少 2 次")):
        group = [row for row in graded if min(row["compactions"], 2) == bucket]
        passed = sum(row["reward"]["reward"] for row in group)
        lines.append(
            f"| {label} | {ratio(passed, len(group))} | {median_value([row['calls'] for row in group])} "
            f"| {sum(row['compactions'] for row in group)} | {sum(not row['patch_bytes'] for row in group)} |"
        )
    details = Counter(row["grade_detail"] for row in graded if not row["reward"]["reward"])
    lines.extend([
        "", "按每题最终判分的那一次运行统计。不同题目的难度和轮数不同，分组差异不能说明压缩对通过率的因果影响。",
        "", "## 已判分任务的压缩与窗口", "",
        f"- 共提交 {len(switches)} 次压缩，提前就绪 {ratio(sum(ready), len(ready))}，"
        f"摘要触及输出上限 {ratio(sum(truncated), len(truncated))}。",
        f"- 有明确等待计时的切换为 {len(waits)}/{len(switches)} 次，"
        f"其中 {sum(value > 0 for value in waits)} 次需要等待。"
        + (f"已计时的前台等待累计 {sum(waits) / 1000:.3f} 秒，最长 {max(waits) / 1000:.3f} 秒。" if waits else ""),
        f"- 有前后两次成功 API 输入记录的切换为 {len(paired)}/{len(switches)} 次。"
        f"输入中位数从 {median_value([item['previous_prompt'] for item in paired])} 变为 {median_value(after)} token，"
        f"同组切换后本地估算中位数为 {median_value([item['estimated_after'] for item in paired])} token。",
        f"- 前台峰值输入为 {max((row['peak_prompt'] for row in graded), default=0):,} token，"
        f"实报输入加输出超过 {window:,} 的请求共 {sum(row['overflows'] for row in graded)} 次。"
        f"工具输出保护触发 {sum(row['guarded_results'] for row in graded)} 次。",
        f"- 已提交摘要使用 {sum(item['summary_input'] for item in switches):,} 输入 token，"
        f"估算 ${sum(item['summary_cost_usd'] for item in switches):.4f}。"
        f"丢弃草稿 {ratio(discarded, prefetched)}，可观测费用 ${sum(row['discarded_cost_usd'] for row in graded):.4f}。",
        "", "等待按 `foreground_wait_ms` 统计。未记录计时的同步回退单独留空，前台等待不包括生成主回复、工具执行和网络排队。"
        "本次仅运行一种调度策略，无法由此计算相对同步组的端到端提速。", "",
    ])
    if paired:
        worst = max(paired, key=lambda item: item["next_prompt"] - item["estimated_after"])
        owner = next(row["task_id"] for row in graded if worst in row.get("switches", []))
        lines.extend([
            f"切换后实报输入与估算之差最大的一次出现在 `{owner}`，本地估算 {worst['estimated_after']:,} token，"
            f"下一次成功请求实报 {worst['next_prompt']:,} token，占窗口的 {worst['next_prompt'] / window:.1%}。", "",
        ])
    lines.extend(["## 判分明细", ""])
    if details:
        lines.extend(["未通过的记录中，" + "、".join(f"`{name}` {count} 题" for name, count in details.most_common()) + "。",
                      "`build_failure_in_log` 仅表示日志含编译失败信息，可能只涉及部分测试。", ""])
    lines.extend([
        "| 任务 | 得分 | 新增测试 | 回归测试 | 调用 | 压缩 | 峰值输入 | 结束状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in graded:
        reward = row["reward"]
        tests = [f"{reward[key + '_passed']}/{reward[key + '_total']}" if key + "_total" in reward else "—"
                 for key in ("f2p", "p2p")]
        lines.append(f"| `{row['task_id']}` | {reward['reward']} | {tests[0]} | {tests[1]} | {row['calls']} "
                     f"| {row['compactions']} | {row['peak_prompt']:,} | {row.get('error') or row['grade_detail']} |")
    lines.extend([
        "", "## 评测范围与复核", "",
        f"- 题库版本 `{snapshot['revision']}`。按题面从基线提交独立解题，未加载历史轨迹。每题只输入一次用户需求。",
        "- 自建执行器在官方镜像中运行，解题与判分容器分离，均无网络及宿主目录挂载。仅提交从基线到 HEAD 的差异。"
        "使用题库自带的判分器，容器内存上限 6 GiB，结果不作为官方排行榜成绩。",
        "- 每题只开放沙箱 Bash 工具，关闭 RepoMap，未配置轮次上限。解题限时 10,800 秒，判分限时 1,800 秒。"
        "这组数据覆盖单题内部的多轮工具使用，不能用于评估用户两次输入间的空闲时间。",
        f"- 窗口 {window:,} token，摘要输出上限 {settings.summary_max_tokens} token。"
        "异步策略约在 75% 启动预取，超过 80% 后按就绪情况和剩余空间提交，目标水位 35%。",
        "- 早期正向进程逐请求创建客户端，后续反向及补跑进程复用连接。两种模式的耗时不宜直接比较。"
        "网络中断后重新开题，保留此前费用。已判分的任务不因低分重跑。",
    ])
    if paused:
        lines.append("- 运行途中缩减了样本规模。样本来自题库首尾两批任务，完成顺序受任务时长影响，不能外推全量成绩。")
        for row in paused:
            lines.append(f"- `{row['task_id']}` 暂停前最新尝试有 {row['calls']:,} 次调用、{row['compactions']} 次压缩，未判分。")
    for row in excluded:
        lines.append(f"- 未执行 `{row['task_id']}`（{row['reason']}）。")
    return "\n".join(lines) + "\n"
