import { useEffect, useState, type ReactNode } from 'react'
import { Boxes, BrainCircuit, Cpu, Database, Layers3, SlidersHorizontal, X } from 'lucide-react'
import type { Agent, Options, Model, Profile } from './client'

import { ProviderEditor, ProviderPicker, Probe } from './Providers'
const tabs = [
  ['模型服务', Cpu],
  ['上下文', Layers3],
  ['执行策略', SlidersHorizontal],
  ['记忆与检索', BrainCircuit],
  ['工具与技能', Boxes],
] as const
function Row({ name, desc, children }: { name: string; desc?: string; children: ReactNode }) {
  return (
    <label className="setting-row">
      <span>
        {name}
        {desc && <small>{desc}</small>}
      </span>
      {children}
    </label>
  )
}
function Credential({ a, spec }: { a: Agent; spec: Model }) {
  const [value, write] = useState('')
  const [error, fail] = useState('')
  const [saving, change] = useState(false)
  const [revision, refresh] = useState(0)
  const anonymous = a.profiles.find((p) => p.id === spec.profile)?.anonymous
  async function apply(key: string) {
    change(true)
    fail('')
    try {
      await a.credential(spec, key)
      refresh((x) => x + 1)
      write('')
    } catch (e) {
      fail((e as Error).message)
    } finally {
      change(false)
    }
  }
  return (
    <>
      <h4>
        服务凭据 · {spec.label}{' '}
        <small>
          {spec.temporary
            ? '使用临时密钥'
            : spec.configured
              ? '环境变量已配置'
              : anonymous
                ? '本机免密'
                : '未配置'}
        </small>
      </h4>
      {anonymous ? (
        <p>本机免密 · 请求不发送认证头</p>
      ) : (
        <>
          <p>
            {spec.env ? '可设置 ' + spec.env + ' 后重启。' : '只使用此地址专属的密钥。'}
            临时密钥断开后清除。
          </p>
          <form
            className="bar"
            onSubmit={(e) => {
              e.preventDefault()
              if (value.trim()) void apply(value.trim())
            }}
          >
            <input
              type="password"
              aria-label="临时 API Key"
              placeholder={spec.temporary ? '已启用临时密钥' : '临时 API Key'}
              value={value}
              autoComplete="off"
              maxLength={4096}
              onChange={(e) => write(e.target.value)}
            />
            {spec.temporary && !value ? (
              <button type="button" disabled={saving || a.busy} onClick={() => apply('')}>
                清除
              </button>
            ) : (
              <button type="submit" disabled={saving || a.busy || !value.trim()}>
                立即应用
              </button>
            )}
          </form>
          {error && <p role="alert">{error}</p>}
        </>
      )}
      <Probe key={revision} a={a} spec={spec} />
    </>
  )
}
function Skills({ a }: { a: Agent }) {
  const [items, setItems] = useState<{ name: string; description: string; scope: string }[]>()
  const [error, fail] = useState('')
  useEffect(() => {
    a.request<{ skills: typeof items }>('skills')
      .then((x) => setItems(x.skills))
      .catch((e) => fail(e.message))
  }, [])
  return (
    <div className="skills">
      <h4>已发现的技能 {items?.length}</h4>
      {!items?.length && (
        <p>
          {error || (items ? '可在项目或用户目录的 .stratum/skills 下添加 SKILL.md。' : '读取中…')}
        </p>
      )}
      {items?.map((i) => (
        <div className="record" key={i.name}>
          <b>{i.name}</b> · {i.scope}
          <p>{i.description}</p>
        </div>
      ))}
    </div>
  )
}
export function Settings({ a, close }: { a: Agent; close: () => void }) {
  const [tab, select] = useState(0)
  const [model, choose] = useState(a.model)
  const [prefs, set] = useState(a.options!)
  const info = a.info!
  const [editing, edit] = useState<Profile>()
  const pick = (m: Model) => {
    choose(m.key)
    patch({
      thinking: m.reasoning ? prefs.thinking : 'off',
      context: prefs.context ? Math.min(prefs.context, m.window) : null,
    })
  }
  const spec = info.models.find((m) => m.key === model) ?? info.models[0]
  const patch = (o: Partial<Options>) => set({ ...prefs, ...o })
  const toggle = (
    key: 'skills' | 'rag' | 'multi_agent' | 'diagnostics' | 'recall' | 'repo_map',
    name: string,
    desc: string,
  ) => (
    <Row name={name} desc={desc}>
      <input
        aria-label={name}
        type="checkbox"
        role="switch"
        checked={prefs[key]}
        onChange={(e) => patch({ [key]: e.target.checked })}
      />
    </Row>
  )
  const invalid =
    (prefs.context !== null &&
      (!Number.isInteger(prefs.context) || prefs.context < 16384 || prefs.context > spec.window)) ||
    (prefs.turns !== null &&
      (!Number.isInteger(prefs.turns) || prefs.turns < 1 || prefs.turns > 500))
  return (
    <section className="dialog settings" role="dialog" aria-modal="true" aria-label="工作区设置">
      <div className="title">
        工作区设置
        <button className="icon" title="关闭" onClick={close}>
          <X />
        </button>
      </div>
      <div className="settings-body">
        {editing ? (
          <div className="settings-page editor">
            <ProviderEditor a={a} initial={editing} spec={spec} edit={edit} pick={pick} />
          </div>
        ) : (
          <>
            <div className="tabs">
              {tabs.map(([name, Icon], i) => (
                <button key={name} aria-pressed={i === tab} onClick={() => select(i)}>
                  <Icon />
                  {name}
                </button>
              ))}
            </div>
            <div className="settings-page" key={tab}>
              {tab === 0 && (
                <>
                  <ProviderPicker a={a} spec={spec} pick={pick} edit={edit} />
                  <Row
                    name="推理强度"
                    desc={
                      spec.reasoning ? '较高强度可能增加延迟和费用' : '该模型不支持调节推理强度'
                    }
                  >
                    <select
                      aria-label="推理强度"
                      disabled={!spec.reasoning}
                      value={spec.reasoning ? prefs.thinking : 'off'}
                      onChange={(e) => patch({ thinking: e.target.value as Options['thinking'] })}
                    >
                      <option value="off">关闭</option>
                      <option value="low">低</option>
                      <option value="medium">中</option>
                      <option value="high">高</option>
                    </select>
                  </Row>
                  <Credential key={spec.key} a={a} spec={spec} />
                  <div className="provider-status">
                    {info.models
                      .filter((m, i, all) => all.findIndex((x) => x.provider === m.provider) === i)
                      .map((m) => (
                        <button key={m.provider} onClick={() => pick(m)}>
                          <span className={m.ready ? 'success' : ''}>●</span>
                          {m.label}
                        </button>
                      ))}
                  </div>
                </>
              )}
              {tab === 1 && (
                <>
                  <h3>上下文管理</h3>
                  <Row
                    name="压缩策略"
                    desc={
                      prefs.compaction === 'session'
                        ? '在轮次间继续后台摘要'
                        : prefs.compaction === 'request'
                          ? '仅在当前请求中后台摘要'
                          : '达到阈值时等待摘要完成'
                    }
                  >
                    <select
                      aria-label="压缩策略"
                      value={prefs.compaction}
                      onChange={(e) =>
                        patch({ compaction: e.target.value as Options['compaction'] })
                      }
                    >
                      <option value="session">会话级异步</option>
                      <option value="request">请求级异步</option>
                      <option value="sync">同步压缩</option>
                    </select>
                  </Row>
                  <Row
                    name="上下文上限"
                    desc={'16,384 – ' + spec.window.toLocaleString() + ' tokens，留空使用模型窗口'}
                  >
                    <input
                      aria-label="上下文上限"
                      type="number"
                      placeholder="自动"
                      min={16384}
                      max={spec.window}
                      value={prefs.context ?? ''}
                      onChange={(e) =>
                        patch({ context: e.target.value ? Number(e.target.value) : null })
                      }
                    />
                  </Row>
                  {toggle('repo_map', '仓库地图', '将项目结构加入上下文前缀')}
                  {toggle('recall', '会话回查', '允许检索当前会话的早期记录')}
                </>
              )}
              {tab === 2 && (
                <>
                  <h3>执行与安全</h3>
                  <Row
                    name="命令执行环境"
                    desc={
                      prefs.sandbox === 'local'
                        ? '本机进程，过滤敏感环境变量，无容器隔离'
                        : 'python:3.12-slim · 禁网，Docker 不可用时停止'
                    }
                  >
                    <select
                      aria-label="命令执行环境"
                      value={prefs.sandbox}
                      onChange={(e) => patch({ sandbox: e.target.value as Options['sandbox'] })}
                    >
                      <option value="local">本地</option>
                      <option value="docker">Docker</option>
                    </select>
                  </Row>
                  <Row name="单次任务轮数" desc="1 – 500，留空沿用内核默认值">
                    <input
                      type="number"
                      min={1}
                      max={500}
                      placeholder="默认"
                      aria-label="单次任务轮数"
                      value={prefs.turns ?? ''}
                      onChange={(e) =>
                        patch({ turns: e.target.value ? Number(e.target.value) : null })
                      }
                    />
                  </Row>
                  <Row name="工具调用方式">
                    <select
                      value={prefs.execution}
                      onChange={(e) => patch({ execution: e.target.value as Options['execution'] })}
                    >
                      <option value="sequential">串行</option>
                      <option value="parallel">并行</option>
                    </select>
                  </Row>
                  {toggle('multi_agent', '子 Agent', '允许将子任务委派给其他角色')}
                  {toggle('diagnostics', '编辑后诊断', '检查代码改动引入的问题')}
                </>
              )}
              {tab === 3 && (
                <>
                  <h3>项目记忆</h3>
                  <Row name="记忆模式" desc="启用后按相关性召回，构建成功后生成待确认建议">
                    <select
                      value={prefs.memory}
                      aria-label="记忆模式"
                      onChange={(e) => patch({ memory: e.target.value as Options['memory'] })}
                    >
                      <option value="off">关闭</option>
                      <option value="rules">本地规则</option>
                      <option value="semantic">规则 + 语义</option>
                    </select>
                  </Row>
                  {prefs.memory === 'semantic' && (
                    <p className="callout">
                      累计 6
                      次符合条件的对话或发生压缩时，向当前模型发送任务片段提取经验，可能产生额外费用。
                    </p>
                  )}
                  <h4>本地知识库</h4>
                  {toggle(
                    'rag',
                    '允许 Agent 检索文档',
                    '通过内置 RAG MCP 服务提供文档列表、搜索和分块读取工具。',
                  )}
                  <p className="callout">
                    <Database /> 在侧栏管理项目记忆和索引。关闭调用权限会保留本地数据。
                  </p>
                </>
              )}
              {tab === 4 && (
                <>
                  <h3>Skills</h3>
                  {toggle(
                    'skills',
                    '加载本机与项目技能',
                    '仅在信任项目时启用。技能目录进入前缀，指令按需加载。',
                  )}
                  <Skills a={a} />
                  <h4>MCP 工具</h4>
                  <p>
                    内置 RAG · {prefs.rag ? '已启用' : '已关闭'}，可在「记忆与检索」调整。外部 MCP
                    服务仍由 CLI 管理。
                  </p>
                </>
              )}
            </div>
          </>
        )}
      </div>
      {!editing && (
        <div className="settings-foot">
          <button
            onClick={() => {
              set(info.defaults)
              choose(info.models.find((m) => m.ready)?.key ?? info.models[0].key)
            }}
          >
            恢复默认
          </button>
          <small>
            {invalid
              ? '请检查上下文上限或任务轮数'
              : a.busy
                ? '任务结束后可保存'
                : '按项目保存在本机，下次发送时生效'}
          </small>
          <button
            className="primary"
            disabled={invalid || a.busy}
            onClick={() => {
              a.configure(spec.key, prefs)
              close()
            }}
          >
            保存设置
          </button>
        </div>
      )}
    </section>
  )
}
