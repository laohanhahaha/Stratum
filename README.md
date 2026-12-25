# Stratum

Stratum 是一套用于构建智能体的 Python SDK，提供命令行和本地 Web 工作区。它负责调用模型、检查工具权限、管理会话和压缩上下文。任务中断后，你可以先查看进度，再决定从哪里继续。

**通用智能体**默认只带三个工具，模型根据任务自行查找其他能力。需要特定角色时，你可以显式召唤专家。**编程智能体**是命令行和 Web 的默认入口，可以分析仓库、修改代码、运行测试，也可以把子任务交给上下文独立的子智能体。

[快速开始](#快速开始) · [按需加载工具](#按需加载工具) · [专家与共享资源](#专家与共享资源) · [子智能体协作](#子智能体协作) · [本地 Web 工作区](#本地-web-工作区) · [项目记忆](#项目记忆) · [中文迁移指南](docs/harness-migration.zh-CN.md)

## 快速开始

使用 Python 3.12 或更高版本，在仓库根目录安装 Stratum。

```sh
python -m pip install -e .
```

默认模型为 `openai/gpt-4.1`。要向它发送消息，请在启动前设置环境变量 `OPENAI_API_KEY`。如果只想体验[专家依赖检查](#专家与共享资源)或[查看首轮工具](#按需加载工具)，无需模型密钥。

| 想做什么 | 启动命令 |
| --- | --- |
| 让模型根据任务查找工具 | `stratum --general --plan --cwd .` |
| 让编程智能体只读分析当前仓库 | `stratum --plan --cwd .` |
| 重新打开当前项目最近的 CLI 会话 | `stratum --resume --cwd .` |
| 在多个会话之间复用项目记忆 | `stratum --memory --cwd .` |

第一次使用可以试试第二条命令，然后输入下面的问题。

> 从命令行入口开始，追踪 Stratum 是怎样把插件提供的工具交给模型的。列出关键文件和函数，先不要修改代码。

`--plan` 以规划模式启动，禁止智能体写文件和执行 Shell 命令。核对方案后输入 `/build` 允许修改，随时可以用 `/plan` 切回只读模式。

任务运行时按 `Ctrl+C` 可暂停。`--resume` 只重新打开会话，输入 `/resume` 才会继续执行中断的任务。要恢复通用智能体会话，请同时传入 `--general`。会话记录保存在项目的 `.stratum/sessions/` 目录下。

## 按需加载工具

例如，你让通用智能体查找某个函数的所有调用位置。模型可以先搜索代码检索工具，查看参数，再决定调用哪个工具。默认情况下，第一轮请求只包含以下三个工具。

| 工具 | 作用 |
| --- | --- |
| `read` | 读取工作区内允许访问的文件。 |
| `search_capabilities` | 检索当前会话可用的工具、技能（Skill）和 MCP 服务。搜索本身不会启动 MCP 进程。 |
| `invoke_capability` | 按名称和参数调用已发现的能力。运行时在执行前重新检查权限。 |

通用智能体默认按需连接 MCP 服务。宿主可以固定常用工具，也可以选择静态加载。工作区权限、审批和沙箱策略同样适用于按需加载的工具。

下面的 Python 示例在内存中创建会话，打印模型最初能看到的工具，不发起模型请求。

```python
import asyncio
from pathlib import Path

from stratum.ai import resolve_model
from stratum.application import AgentFactory, WorkspaceResources
from stratum.session import SessionManager


async def main():
    cwd = Path.cwd()
    async with WorkspaceResources(cwd) as resources:
        agent = await AgentFactory.build_general(
            resources=resources,
            model=resolve_model("openai/gpt-4.1"),
            session=SessionManager.in_memory(cwd=str(cwd)),
        )
        try:
            print([tool.name for tool in agent.session.tools])
        finally:
            await agent.session.aclose()


asyncio.run(main())
```

## 专家与共享资源

专家是一份可选的角色配置（Profile）。`PROFILE.md` 描述角色和工作方式，`profile.yaml` 声明展示信息和依赖。技能、插件和 MCP 服务由宿主集中管理，专家包只引用它们。普通对话中提到“建筑设计师”不会切换身份。

### 试用建筑设计师

在仓库根目录启动通用智能体，指定[示例专家目录](examples/experts/)和[本地资源目录](examples/resource_catalog/)。这一步只注册目录，尚未启用专家或安装依赖。

```sh
stratum --general --cwd . --expert-dir examples/experts --resource-source examples/resource_catalog
```

在 `stratum>` 提示符下逐行输入，查看专家列表、依赖状态和安装计划。

```text
/expert list
/expert check architect
/expert plan architect
```

[建筑设计师](examples/experts/architect/profile.yaml)的清单展示了三种依赖级别。

| 依赖 | 级别 | 缺失时的影响 |
| --- | --- | --- |
| `spatial-planning` 技能 | 必需 | 无法启用该专家，原有角色保持不变。 |
| `pdf` 技能 | 推荐 | 可以启用专家，缺少 PDF 方案导出指导。 |
| `cad` MCP 服务 | 可选 | 可以继续做空间规划，导出 CAD 图纸前需另行配置服务和凭据。 |

需要补齐依赖时，输入 `/expert install architect`。核对来源、版本和变更后再输入 `y` 确认。默认计划包含必需和推荐项，跳过尚未安装的可选项。若提示缺少配置、需要授权或版本冲突，请按检查结果处理。

安装完成后，依次启用专家、检查当前角色和共享资源，再退出专家。

```text
/expert use architect
/expert status
/resources list
/expert exit
/expert check urban-analyst
```

最后一条命令会显示[城市空间分析顾问](examples/experts/urban-analyst/profile.yaml)也能复用已安装的 `spatial-planning`。你也可以用 `@architect` 开头发送任务，或在启动时加上 `--expert architect`。使用示例目录时请保留 `--expert-dir examples/experts`。

### 资源存放与清理

资源优先级依次为项目、用户、内置。项目级技能放在 `.stratum/skills/`，MCP 配置放在 `.stratum/mcp.json`。用户级资源使用主目录下的同名路径。`.stratum/resources.lock.json` 记录托管资源的版本、来源和引用关系。密钥由宿主提供，请勿写入专家包或锁文件。

卸载专家只解除它对资源的引用。先用 `/resources list` 核对引用，再用 `/resources prune` 删除没有引用的托管资源。手动安装的资源会保留。

## 子智能体协作

在编程智能体中，可以让主智能体并行安排两项工作，例如让一个子智能体追踪调用链，另一个检查相关测试。输入 `/agents` 查看运行记录。每个子智能体都有独立上下文，只能向自己的主智能体报告，不能与其他子智能体互发消息、广播或继续委派。

- **等待与继续工作**　主智能体通过 `delegate_task` 选择 `execution="persistent"`，就能把后续任务交给同一个子智能体。设置 `wait=false` 后可以先做其他工作。选择等待时，任务结束或子智能体提出阻塞问题都会唤醒等待方，无需轮询。
- **答疑与纠偏**　子智能体通过[主子通信通道](src/stratum/agent/child_channel.py)提交结果、报告发现或请求答复。主智能体可以回答问题、追加指令或取消任务。每个子智能体同一时间只能等待一个问题的答复。
- **超时与恢复**　[任务监督器](src/stratum/agent/supervisor.py)独立于模型轮次运行，默认时限为 180 秒。写操作中断且结果无法确认时，任务标记为 `unknown`。使用文件会话时，重启后仍可按核对标识检查实际结果，避免重复执行写操作。

## 本地 Web 工作区

前端使用 React 和 TypeScript。安装 Node.js 22.12 或更高版本后，在仓库根目录构建前端并启动服务。下面的命令同时加载示例专家目录和资源目录。

```sh
python -m pip install -e ".[web]"
npm --prefix web ci
npm --prefix web run build
python -m stratum.web --cwd . --expert-dir examples/experts --resource-source examples/resource_catalog
```

打开[本地工作区](http://127.0.0.1:8765)，在「工作区设置」中选择模型。输入 `@` 可以引用项目文件，按 Enter 发送，按 Shift+Enter 换行。

1. 在「专家广场」选择「建筑设计师」，打开「依赖与详情」。
2. 如果缺少依赖，切换到构建模式，核对「安装与补齐计划预览」，点击「确认并补齐依赖」。如果清单发生变化，界面会要求你重新确认。
3. 点击「召唤此专家」。例如，可以请它为一间 60 平方米的社区阅览室设计功能分区，并说明各区域的面积分配。

新会话和重新打开的会话默认进入规划模式，可以查看资源和切换已就绪的专家。写文件、安装依赖、管理专家和修改记忆需要构建模式。Web 服务仅监听本机地址，没有独立的用户认证，请只打开可信项目。外部 MCP 默认关闭，确有需要时可在启动命令中加入 `--allow-external-mcp`。确认安装后，已获准的 MCP 工具会在当前会话中刷新。

<details>
<summary>模型服务、临时密钥与连接测试</summary>

在「工作区设置」→「模型服务」中选择协议，填写基础地址和模型 ID，设置上下文窗口、最大输出和模型能力。保存服务后，选择模型并保存工作区设置。兼容 OpenAI 的服务可尝试「获取模型列表」。

- Chat Completions、Responses 和 Gemini 的基础地址应包含服务要求的版本前缀。Anthropic 适配器会自动追加 `/v1/messages`。
- 远程地址必须使用 HTTPS。兼容 OpenAI 的本机回环服务可使用 HTTP，也可选择「本机服务无需密钥」。
- 内置服务可以使用服务端环境变量或临时密钥。临时密钥仅用于当前连接，优先于环境变量，断开连接后清除。自定义服务的地址或协议变更后需重新提供密钥。浏览器按项目保存设置，不保存密钥。
- 密钥状态只表明已配置。「测试连接」会发送一条不含项目内容和工具的短消息，可能产生费用。它验证流式响应，无法确认工具兼容性或计费准确性。

</details>

<details>
<summary>切换项目、知识库与运行详情</summary>

点击顶部项目名称可以切换目录。也可以在启动时多次传入 `--workspace PATH`，预先指定其他可信项目。系统文件夹选择器需要桌面环境和 Tk。每个标签页会记住当前项目，服务退出后不再保留已打开的目录列表。

Web 服务同一时间只运行一个任务。请先完成或停止任务再切换项目。切换会建立新连接，丢弃未发送的草稿、待确认建议和临时密钥。已保存的聊天、记忆和索引留在原项目。连接断开时，服务会请求取消当前任务。

在「工作区设置」中可以调整推理强度、上下文上限、压缩策略、任务轮数、工具并发、子智能体、技能、仓库地图和沙箱。设置从下一次请求开始生效。选择禁网 Docker 沙箱时，Docker 不可用会停止执行。

「项目记忆」和「知识库」可分别启用。在构建模式下可以审核记忆建议，或为单个 Markdown、文本、PDF 文件建立索引，单文件上限为 20 MiB。内置 RAG 服务向 Web 智能体提供只读检索工具。

「运行详情」展示任务计划、用量、缓存命中率和跟踪的文件。历史会话只统计当前分支已保存的记录。开发前端时可运行 `npm --prefix web run watch`，重新构建后刷新页面。

</details>

## 项目记忆

在同一项目中每次启动时加上 `--memory`，恢复会话时也要传入这个选项。项目记忆适合保存测试命令和团队约定。需要检索文档时，可以另加 `--rag` 使用独立的文档索引。

在构建模式下，试着发送「请记住 tests = 运行单元测试使用 python -m pytest -q」。任务成功结束后，检查建议，确认内容再保存。

```text
/memory pending
/memory accept tests
/memory show tests
```

也可以用 `/memory reject tests` 拒绝建议，或用 `/memory save tests 运行单元测试使用 python -m pytest -q` 直接保存。退出时未确认的建议会消失。重新启动后，可以问「这个项目怎么运行单元测试？」

每次请求最多新增 3 条匹配记忆，合计预算约 512 个 token。先前引用的记忆在当前分支原位置重放，更新和过期通知优先于新增匹配。智能体也可调用只读工具 `memory_search`。详见[记忆注入与上下文压缩](docs/memory-injection.md)。

<details>
<summary>记忆管理命令与语义提取</summary>

| 命令 | 作用 |
| --- | --- |
| `/memory list` | 列出有效记忆的键名。 |
| `/memory search 测试` | 在本地全文检索键名和内容，支持中文。 |
| `/memory update tests 改用 uv run pytest` | 更新内容并保留到期时间。直接用 `save` 覆盖会重置到期时间。 |
| `/memory expire tests 7` | 设置 7 天后过期。到期前可用 `never` 取消期限。 |
| `/memory prune` | 清理已过期的记忆及索引。 |
| `/memory forget tests` | 删除记忆及同名待确认建议。 |
| `/memory forget-sensitive tests` | 删除记忆，并在启用项目记忆时过滤后续模型请求和摘要中的原文。 |
| `/memory used tests` | 记录当前版本被有效使用，供检索排序参考。 |
| `/memory verify tests` | 记录独立核验并刷新排序使用的时间。 |

`--memory` 在本地按规则提取建议，不为提取额外调用模型。`--memory-semantic` 会启用项目记忆，并将符合条件的构建模式请求和最终答复摘录另行发送给当前模型。默认每 6 轮符合条件的对话或每次提交上下文压缩结果时提取一次，批次最多保留最近 12 组。用 `--memory-batch-size` 调整间隔，仍需手动审核建议。

</details>

**隐私提示**　记忆以明文保存在 `.stratum/memory.sqlite`，命中的内容可能发送给模型，请勿保存密钥。规划模式下只能查看记忆。删除记忆不会删除历史会话或撤回已发送的请求。敏感遗忘保留文本长度和 SHA-256 指纹，只能匹配完整原文，无法覆盖改写和片段。未开启记忆时过滤不生效。

## 开发与验证

在仓库根目录安装开发依赖并检查 Python 代码。Web 构建命令见[本地 Web 工作区](#本地-web-工作区)。

```sh
python -m pip install -e ".[dev,web,codeintel,rag]"
python -m ruff check src tests evals
python -m pyright
python -m pytest -q
```

单独运行 `python -m evals.memory` 可以在临时工作区验证记忆检索和生命周期，无需模型密钥。有关插件装配、会话恢复和权限边界，参阅[架构说明](docs/architecture.md)和[配置与迁移指南](docs/harness-migration.zh-CN.md)。

### 持续集成与交付

[CI/CD 工作流](.github/workflows/ci.yml)在向 `main` 推送代码或提交合并请求时运行，也可以从 [GitHub Actions](https://github.com/laohanhahaha/Stratum/actions/workflows/ci.yml) 手动启动。它会构建并安装 Python 包，检查代码和类型，运行全量测试，构建 Web 工作区，并在源码目录外验证两个启动命令。

`main` 分支通过检查后，可在对应运行记录的 Artifacts 中下载 `stratum-<提交 SHA>`，保留期为 14 天。解压后，`dist/` 包含 Python wheel，`web/dist/` 包含前端文件。安装 wheel 时请同时安装 `web` 可选依赖，再从解压目录运行 `stratum-web --cwd . --dist web/dist`。工作流仅交付构建产物，不会发布到 PyPI 或部署到服务器。
