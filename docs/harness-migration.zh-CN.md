# Stratum Agent Harness 配置与架构迁移指引

本文档说明如何从既有 `CodingProfile` / 静态 MCP 装配方式平滑演进到按需能力发现、集中式资源管理、显式专家预设（Expert Profile）、持续子智能体及受管进程监督体系。

## 1. 兼容性承诺（无需破坏现有用法）

以下已有入口、配置与历史数据均保持向后兼容，不强制迁移：

- **SDK**：`AgentProfile`、`CodingProfile`、`assemble_agent`、`build_coding_agent`、`AgentFactory.build`、`extra_tools`、`extra_plugins`、`mcp_loading="static"` 与 `mcp_pin` 行为不变。
- **CLI**：直接运行 `stratum --cwd .` 仍启动既有 Coding Agent；新增通用入口通过 `--general` 与可选 `--expert` / `--resource-source` 启用。
- **Web**：`python -m stratum.web --cwd .` 默认保持只读 Plan Mode、本机 loopback 校验、**默认不连接外部 MCP**（仅启用内置只读 RAG，需显式 `--allow-external-mcp` 才会接入外部 MCP）与原会话行为；可通过 `--expert-dir` 与 `--resource-source` 挂载额外专家目录与本地共享资源源。
- **会话与目录**：既有 `.stratum/sessions/*.jsonl`、`.stratum/skills/`、`~/.stratum/skills/`、`.stratum/mcp.json`、`~/.stratum/mcp.json` 均可直接复用，不会自动搬迁或覆盖用户全局配置。

## 2. 启用精简通用 Agent 与按需懒初始化

### 2.1 CLI 与 SDK

> **注意区分两类目录参数**：
> - `--expert-dir` 指定声明式专家预设目录（包含 `<expert-id>/profile.yaml` + `PROFILE.md`，如 `examples/experts`）；也可在干净项目中先执行 `/expert import examples/experts/architect` 导入到 `.stratum/experts/`。
> - `--resource-source` 指定可信本地共享资源源目录（包含 `skills/`、`mcp/`，如 `examples/resource_catalog`），用于按依赖计划补齐共享 Skills 与 MCP 模板。

```sh
# 方式一：通过 --expert-dir 直接挂载示例专家目录，并配合 --resource-source 补齐依赖
stratum --general --cwd . \
  --expert-dir examples/experts \
  --resource-source examples/resource_catalog
# 进入交互后依次执行：/expert list -> /expert install architect -> /expert use architect

# 方式二：在干净项目中先导入单个专家包，再安装依赖并启用
stratum --general --cwd . --resource-source examples/resource_catalog
# 进入交互后依次执行：
#   /expert import examples/experts/architect
#   /expert install architect
#   /expert use architect
```

```python
import asyncio
from pathlib import Path
from stratum.ai import resolve_model
from stratum.application import AgentFactory, WorkspaceResources
from stratum.session import SessionManager


async def run() -> None:
    cwd = Path(".").resolve()
    resources = WorkspaceResources(cwd)
    session = SessionManager.in_memory(cwd=str(cwd))
    built = await AgentFactory.build_general(
        resources=resources,
        model=resolve_model("openai/gpt-4.1"),
        session=session,
        expert_id=None,  # 默认无专家身份，仅显式选择时激活
    )
    try:
        await built.session.prompt("查看 README.md 摘要").result()
    finally:
        await built.session.aclose()
        await resources.aclose()


asyncio.run(run())
```

若需要直接使用底层装配函数（不经 `AgentFactory`），公开导出为 `GeneralAgentConfig` 与 `build_general_agent`（位于 `stratum.profiles`）。

### 2.2 为 `.stratum/mcp.json` 增加懒连接清单（可选）

原有 `.stratum/mcp.json` 无需改动即可按「服务优先」模式延迟连接（搜索命中服务摘要，首次显式连接后再发现并调用工具）。若希望在零进程启动前提下按工具级元数据检索，可补充可选的 `description`、`version`、`auth_env` 与 `tools` 字段：

```json
{
  "mcpServers": {
    "demo": {
      "transport": "stdio",
      "command": "python",
      "args": ["-m", "stratum.mcp.demo_server"],
      "version": "1.0.0",
      "description": "Local demo calculation and workspace stats server",
      "tools": [
        {
          "name": "eval_math",
          "description": "Evaluate basic arithmetic expressions",
          "side_effect": "read_only",
          "inputSchema": {
            "type": "object",
            "properties": { "expression": { "type": "string" } },
            "required": ["expression"]
          }
        }
      ]
    }
  }
}
```

> **注意**：`auth_env` 仅声明环境变量名（如 `["CAD_API_TOKEN"]`），严禁在 `mcp.json`、专家清单或锁文件中写入真实密钥。

## 3. 集中式共享资源管理

Stratum 将 Skills、MCP 与 Plugins 纳入统一的 `ResourceManager`（`stratum.resources`）清单，遵循 `project > user > builtin` 优先级：

- **项目级目录**：`.stratum/skills/`、`.stratum/mcp.json`
- **用户级目录**：`~/.stratum/skills/`、`~/.stratum/mcp.json`
- **锁与引用文件**：`.stratum/resources.lock.json`（仅记录受管安装来源、版本、SHA-256 摘要与消费者引用，不含任何密钥）

常用命令：

```text
/resources list    # 查看全部共享资源、来源作用域、7 态健康度与引用方
/resources prune   # 显式清理引用计数归零的受管资源（绝不删除用户手动安装的资源）
```

升级 Skill 版本时，可在 `SKILL.md` 的 YAML frontmatter 中添加可选 `version: 1.0.0`，以便依赖检查精确执行 SemVer 约束校验（如 `>=1.0.0,<2.0.0`、`^1.0`、`~1.2`）。

## 4. 编写与迁移声明式专家预设（Expert Profile）

专家预设仅声明工作流指导与外部资源依赖，目录放置于 `.stratum/experts/<id>/` 或 `~/.stratum/experts/<id>/`（示例见 `examples/experts/`）：

```yaml
# profile.yaml
schema_version: 1
id: architect
name: 建筑设计师
version: 1.0.0
description: 面向建筑方案推演与空间布局的专家预设
activation: explicit
icon: 🏛️
tags: [architecture, 空间规划]
deliverables:
  - 概念方案与空间分区说明
dependencies:
  - kind: skill
    id: spatial-planning
    version: ">=1.0.0,<2.0.0"
    level: required
  - kind: mcp
    id: cad
    level: optional
    feature: CAD 几何绘制与参数化出图
```

安全与校验约束（由 `validate_expert_directory` 强制执行）：

- `activation` 必须为 `explicit`；普通对话、模型输出、工具输出、引用文本和子智能体消息绝不会自动切换专家。
- 专家目录禁止内嵌 `SKILL.md`、`skills/`、可执行 `*.py`、`mcp.json`、MCP 启动参数（`command`/`args`/`url`）或真实密钥字段。
- 切换与退出命令：
  - CLI：`/expert list`、`/expert show <id>`、`/expert import <dir>`、`/expert check <id>`、`/expert plan <id>`、`/expert install <id>`、`/expert use <id>`、`/expert exit`、`/expert status`，或在用户输入首词使用 `@<id>` / `@<名称>`。
  - Web：点击侧栏「专家广场」浏览、查看依赖与安装计划（可勾选是否包含可选依赖，预览与执行范围完全一致）、在构建模式下确认补齐依赖、召唤/切换/退出，或在聊天输入框行首使用 `@<专家>`。

Web 在确认安装时会校验预览中的专家清单、依赖选项、来源、版本、权限和包内容摘要。任何一项变化都会返回新预览，等待再次确认。使用 WebSocket 的客户端应把 `expert_detail` 返回的 `plan_id` 与相同选项一起传给 `expert_install`。如果响应中 `plan_changed` 为真，请展示新的 `detail` 并等待用户选择。

宿主禁用 `plugin/skills` 时，依赖必需 Skill 的专家无法激活。打开旧会话仍可查看历史，当前身份回到通用助手。允许外部 MCP 的宿主会在安装或清理后刷新当前 Web 会话的工具。默认 Web 不会连接外部 MCP。

## 5. 持续子智能体与监督配置

父级通过 `delegate_task(execution="persistent", ...)` 创建可接续的子智能体。子级只能用 `report_parent` 向所属父级报告 `blocked`、`finding` 或 `result`。子级之间不能发信、广播或嵌套委派。每个子级同一时间只能有一个阻塞问题。父级收到 `waiting_parent` 后可使用 `action="reply"` 答复。问题过期后任务标为 `timed_out`，迟到的回复会被拒绝。已接收的派工和同步返回的结果会自动确认。

所有子任务默认受独立监督。未指定 `task_timeout_sec` 时，编排器沿用 `default_wall_time_sec`，默认 180 秒。宿主可向 `SubagentOrchestrator`、`MultiAgentPlugin` 或 `attach_multi_agent` 传入 `supervision=SupervisionConfig(...)`，分别配置模型请求、工具、任务总时限、无进展时限和取消宽限期。工具主动报告的超时标记为 `timeout_source="tool"`，框架计时器到期时标记为 `"framework"`。

取消会传到实际执行协程。写入已开始且没有收到确定结果，或协程超过宽限期仍未退出时，父级会收到 `unknown`。先检查该任务的全部 `reconciliation_ids`，兼容字段 `reconciliation_id` 保留第一项。文件会话重开后仍能查到最新任务的核对信息。宿主核实所有写入后，调用 `orchestrator.supervisor.reconcile(task_id, succeeded=True, value=verified_result)` 登记成功，或用 `succeeded=False, note=reason` 登记失败。核对不会重新执行工具。内存会话仅在当前进程内保留状态。

对于可能阻塞事件循环或忽略协程取消的任务，使用 `ManagedProcessRunner` 隔离执行。进程内监督无法强制停止任意线程或第三方扩展。
