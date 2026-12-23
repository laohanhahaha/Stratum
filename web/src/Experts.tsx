import { useEffect, useMemo, useState } from 'react'
import {
  Check,
  Download,
  FolderInput,
  Package,
  Plus,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react'
import type { Agent, ExpertSummary } from './client'

type DepCheckItem = {
  spec: {
    kind: 'skill' | 'mcp' | 'plugin'
    id: string
    level: 'required' | 'recommended' | 'optional'
    version?: string
    feature?: string
  }
  status: string
  installed_version: string | null
  matched_source: string | null
  impact: string
  resolution_steps: string[]
  conflict_with: string[]
  detail: string
}

type PlanItem = {
  action: 'reuse' | 'install' | 'update' | 'conflict' | 'manual' | 'blocked'
  kind: 'skill' | 'mcp' | 'plugin'
  id: string
  key: string
  level: 'required' | 'recommended' | 'optional'
  current_version: string | null
  target_version: string | null
  source_id: string | null
  permissions_required: string[]
  manual_steps: string[]
  conflict_detail: string | null
  reason: string
}

type InstallPlan = {
  consumer_id: string
  items: PlanItem[]
  has_conflicts: boolean
  has_missing_sources: boolean
  has_blocked: boolean
  executable: boolean
  summary: string
}

type SkippedOptionalItem = {
  key: string
  kind: 'skill' | 'mcp' | 'plugin'
  id: string
  level: string
  status: string
  feature?: string | null
  impact: string
}

type ExpertDetailPayload = {
  plan_id: string
  expert: ExpertSummary
  instructions: string
  report: {
    can_activate: boolean
    items: DepCheckItem[]
    blocking_issues: DepCheckItem[]
    warnings: DepCheckItem[]
  }
  plan: InstallPlan
  include_recommended?: boolean
  include_optional?: boolean
  skipped_optional?: SkippedOptionalItem[]
}

type ResourceRecord = {
  kind: 'skill' | 'mcp' | 'plugin'
  id: string
  key: string
  version: string | null
  source_scope: string
  path: string | null
  managed: boolean
  status: string
  detail: string
  consumers: string[]
  auth_env: string[]
}

type ResourcesPayload = {
  resources: ResourceRecord[]
  unreferenced_managed: string[]
}

const DEP_BADGE: Record<string, { label: string; cls: string }> = {
  ready: { label: '依赖就绪', cls: 'badge-ok' },
  partial: { label: '部分可用', cls: 'badge-warn' },
  missing: { label: '缺少依赖', cls: 'badge-warn' },
  conflict: { label: '版本冲突', cls: 'badge-err' },
  unconfigured: { label: '待配置/授权', cls: 'badge-warn' },
  blocked: { label: '策略禁用', cls: 'badge-err' },
}

const STATUS_LABEL: Record<string, string> = {
  ready: '就绪',
  not_installed: '未安装',
  version_conflict: '版本冲突',
  unconfigured: '未配置',
  auth_required: '待授权',
  disabled_by_policy: '策略禁用',
  unavailable: '暂不可用',
}

const ACTION_LABEL: Record<string, string> = {
  reuse: '复用已有',
  install: '新增安装',
  update: '升级',
  conflict: '冲突',
  manual: '需手动处理',
  blocked: '策略拦截',
}

const SCOPE_LABEL: Record<string, string> = {
  project: '项目',
  user: '用户',
  builtin: '内置示例',
  project_config: '项目配置',
  user_config: '用户配置',
}

export function ExpertsHub({ a, close }: { a: Agent; close: () => void }) {
  const [tab, setTab] = useState<'square' | 'resources'>('square')
  const [experts, setExperts] = useState<ExpertSummary[]>([])
  const [resources, setResources] = useState<ResourcesPayload>()
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [search, setSearch] = useState('')
  const [tag, setTag] = useState('')
  const [detail, setDetail] = useState<ExpertDetailPayload | null>(null)
  const [includeOptional, setIncludeOptional] = useState(false)
  const [creating, setCreating] = useState(false)
  const [importing, setImporting] = useState(false)
  const [importPath, setImportPath] = useState('')
  const [form, setForm] = useState({
    id: '',
    name: '',
    version: '1.0.0',
    description: '',
    icon: '🧭',
    tags: '',
    instructions: '',
    deps: '',
  })

  const locked = a.plan || a.busy || busy

  async function refreshAll() {
    setLoading(true)
    setError('')
    try {
      const [expRes, resRes] = await Promise.all([
        a.request<{ experts: ExpertSummary[]; active_expert: ExpertSummary | null }>('experts_list'),
        a.request<ResourcesPayload>('resources_list'),
      ])
      setExperts(expRes.experts)
      a.setActiveExpert(expRes.active_expert)
      setResources(resRes)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refreshAll()
  }, [])

  const allTags = useMemo(() => {
    const set = new Set<string>()
    for (const exp of experts) {
      for (const t of exp.tags || []) set.add(t)
    }
    return Array.from(set).sort()
  }, [experts])

  const filteredExperts = useMemo(() => {
    const q = search.trim().toLowerCase()
    return experts.filter((e) => {
      if (tag && !(e.tags || []).includes(tag)) return false
      if (!q) return true
      return (
        e.name.toLowerCase().includes(q) ||
        e.id.toLowerCase().includes(q) ||
        e.description.toLowerCase().includes(q) ||
        (e.tags || []).some((t) => t.toLowerCase().includes(q))
      )
    })
  }, [experts, search, tag])

  async function openDetail(id: string, nextIncludeOptional = includeOptional) {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const payload = await a.request<ExpertDetailPayload>('expert_detail', {
        expert_id: id,
        include_recommended: true,
        include_optional: nextIncludeOptional,
      })
      setIncludeOptional(Boolean(payload.include_optional))
      setDetail(payload)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function summon(id: string) {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{
        ok: boolean
        message: string
        active_expert: ExpertSummary | null
        experts?: ExpertSummary[]
        warnings?: string[]
      }>('expert_activate', { expert_id: id })
      if (res.experts) setExperts(res.experts)
      a.setActiveExpert(res.active_expert)
      if (res.ok) {
        setNotice(res.message + (res.warnings?.length ? ' · ' + res.warnings.join('；') : ''))
        setDetail(null)
        close()
      } else {
        setError(res.message)
        await openDetail(id)
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function exitExpert() {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{
        ok: boolean
        message: string
        experts?: ExpertSummary[]
      }>('expert_exit')
      if (res.experts) setExperts(res.experts)
      a.setActiveExpert(null)
      setNotice(res.message)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function installDeps(id: string) {
    if (!detail || detail.expert.id !== id) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{
        plan_changed: boolean
        result: { applied: boolean; installed: string[]; reused: string[]; error?: string | null; rolled_back: boolean }
        detail: ExpertDetailPayload
        experts: ExpertSummary[]
        resources: ResourcesPayload
      }>('expert_install', {
        expert_id: id,
        confirmed: true,
        plan_id: detail.plan_id,
        include_recommended: detail.include_recommended,
        include_optional: detail.include_optional,
      })
      setDetail(res.detail)
      setExperts(res.experts)
      setResources(res.resources)
      if (res.plan_changed) {
        setError(res.result.error || '安装计划已变化，请核对更新后的清单并重新确认。')
      } else if (res.result.applied) {
        setNotice(
          `已新增 ${res.result.installed.length} 项，复用 ${res.result.reused.length} 项。` +
            (res.detail.report.can_activate ? '现在可以召唤该专家。' : '请查看仍需处理的依赖。'),
        )
      } else {
        setError(
          `安装失败（已回滚：${res.result.rolled_back ? '是' : '否'}）：${res.result.error || '请重试'}`,
        )
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const deps = form.deps
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => {
          const [kindId, level = 'required', version] = line.split(/\s+/)
          const [kind, id] = kindId.split(':')
          return { kind, id, level, version: version || undefined }
        })
      const res = await a.request<{ experts: ExpertSummary[] }>('expert_create', {
        expert_id: form.id.trim(),
        name: form.name.trim(),
        version: form.version.trim() || '1.0.0',
        description: form.description.trim(),
        icon: form.icon.trim() || undefined,
        tags: form.tags
          .split(/[,，]/)
          .map((t) => t.trim())
          .filter(Boolean),
        instructions: form.instructions.trim(),
        dependencies: deps,
      })
      setExperts(res.experts)
      setCreating(false)
      setForm({ id: '', name: '', version: '1.0.0', description: '', icon: '🧭', tags: '', instructions: '', deps: '' })
      setNotice('已创建本地专家预设。')
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleImport(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{ experts: ExpertSummary[] }>('expert_import', {
        path: importPath.trim(),
      })
      setExperts(res.experts)
      setImporting(false)
      setImportPath('')
      setNotice('已验证并导入本地专家包。')
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleExport(id: string) {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{ exported_path: string }>('expert_export', { expert_id: id })
      setNotice(`已导出至项目路径：${res.exported_path}（不含密钥与共享资源副本）`)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleUninstall(exp: ExpertSummary) {
    if (!confirm(`卸载专家「${exp.name}」？仅移除专家包与引用关系，不会删除共享或手动安装的资源。`)) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<{
        experts: ExpertSummary[]
        resources: ResourcesPayload
        unreferenced_managed: string[]
      }>('expert_uninstall', { expert_id: exp.id })
      setExperts(res.experts)
      setResources(res.resources)
      if (a.activeExpert?.id === exp.id) a.setActiveExpert(null)
      setDetail(null)
      setNotice(
        `已卸载「${exp.name}」。` +
          (res.unreferenced_managed.length
            ? `可在「共享资源」中按需清理无引用托管资源：${res.unreferenced_managed.join(', ')}`
            : ''),
      )
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function pruneResources() {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await a.request<ResourcesPayload & { removed: string[] }>('resource_prune')
      setResources({ resources: res.resources, unreferenced_managed: res.unreferenced_managed })
      setNotice(res.removed.length ? `已清理无引用托管资源：${res.removed.join(', ')}` : '没有可清理的无引用托管资源。')
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="resource experts-hub">
      <div className="bar experts-top" role="tablist" aria-label="专家广场与共享资源">
        <div className="hub-tabs">
          <button
            role="tab"
            aria-selected={tab === 'square'}
            className={tab === 'square' ? 'active-tab' : ''}
            onClick={() => {
              setTab('square')
              setDetail(null)
            }}
          >
            <Sparkles size={15} />
            专家广场 ({experts.length})
          </button>
          <button
            role="tab"
            aria-selected={tab === 'resources'}
            className={tab === 'resources' ? 'active-tab' : ''}
            onClick={() => setTab('resources')}
          >
            <Package size={15} />
            共享资源 ({resources?.resources.length ?? 0})
          </button>
        </div>
        <button onClick={() => refreshAll()} disabled={loading || busy} title="刷新">
          <RefreshCw size={15} />
        </button>
      </div>

      <div className="callout bar active-expert-bar">
        {a.activeExpert ? (
          <>
            <span>
              当前专家：<strong>{a.activeExpert.icon ? a.activeExpert.icon + ' ' : ''}{a.activeExpert.name}</strong>
              <small> ({a.activeExpert.id} v{a.activeExpert.version})</small>
            </span>
            <button disabled={a.busy || busy} onClick={exitExpert}>
              退出专家
            </button>
          </>
        ) : (
          <span>当前身份：<strong>通用助手</strong>（普通对话默认不加载任何专家身份）</span>
        )}
      </div>

      {a.plan && (
        <div className="callout bar">
          规划模式下仅支持查看与切换就绪专家；安装依赖、创建/导入/卸载与清理需切换至构建模式。
          <button disabled={a.busy} onClick={() => a.setPlan(false)}>
            切换到构建模式
          </button>
        </div>
      )}

      {error && (
        <p className="failure" role="alert">
          {error}
        </p>
      )}
      {notice && (
        <p className="success-note" role="status">
          {notice}
        </p>
      )}
      {(loading || busy) && <p role="status">正在加载…</p>}

      {tab === 'square' && !detail && (
        <>
          <div className="bar experts-controls">
            <input
              type="search"
              aria-label="搜索专家"
              placeholder="按名称、ID、简介或标签搜索专家…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <button disabled={locked} onClick={() => { setCreating((v) => !v); setImporting(false) }}>
              <Plus size={15} />
              新建
            </button>
            <button disabled={locked} onClick={() => { setImporting((v) => !v); setCreating(false) }}>
              <FolderInput size={15} />
              导入
            </button>
          </div>

          {allTags.length > 0 && (
            <div className="tag-bar" role="group" aria-label="按标签筛选专家">
              <button className={!tag ? 'tag-chip active' : 'tag-chip'} onClick={() => setTag('')}>
                全部
              </button>
              {allTags.map((t) => (
                <button
                  key={t}
                  className={tag === t ? 'tag-chip active' : 'tag-chip'}
                  onClick={() => setTag(tag === t ? '' : t)}
                >
                  {t}
                </button>
              ))}
            </div>
          )}

          {importing && (
            <form className="record" onSubmit={handleImport}>
              <h4>导入本地专家目录（须位于当前工作区内）</h4>
              <div className="bar">
                <input
                  aria-label="专家目录相对路径"
                  placeholder="例如：examples/experts/architect"
                  required
                  value={importPath}
                  onChange={(e) => setImportPath(e.target.value)}
                />
                <button type="button" onClick={() => setImporting(false)}>
                  取消
                </button>
                <button className="primary" disabled={locked}>
                  <Upload size={14} />
                  导入
                </button>
              </div>
            </form>
          )}

          {creating && (
            <form className="record create-expert-form" onSubmit={handleCreate}>
              <h4>新建本地专家预设（仅保存清单与指导，不打包代码或密钥）</h4>
              <div className="form-grid">
                <input
                  aria-label="专家 ID"
                  placeholder="ID（小写字母/数字/连字符，如 doc-editor）"
                  required
                  value={form.id}
                  onChange={(e) => setForm({ ...form, id: e.target.value })}
                />
                <input
                  aria-label="显示名称"
                  placeholder="名称（如 文档架构师）"
                  required
                  value={form.name}
                  onChange={(e) => setForm({ ...form, name: e.target.value })}
                />
                <input
                  aria-label="版本号"
                  placeholder="版本（如 1.0.0）"
                  required
                  value={form.version}
                  onChange={(e) => setForm({ ...form, version: e.target.value })}
                />
                <input
                  aria-label="图标"
                  placeholder="图标（Emoji）"
                  value={form.icon}
                  onChange={(e) => setForm({ ...form, icon: e.target.value })}
                />
              </div>
              <input
                aria-label="简介"
                placeholder="一句话简介"
                required
                value={form.description}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
              />
              <input
                aria-label="标签"
                placeholder="标签（逗号分隔，如 docs, review）"
                value={form.tags}
                onChange={(e) => setForm({ ...form, tags: e.target.value })}
              />
              <textarea
                aria-label="角色指导"
                placeholder="PROFILE.md 角色指导内容"
                rows={4}
                required
                value={form.instructions}
                onChange={(e) => setForm({ ...form, instructions: e.target.value })}
              />
              <textarea
                aria-label="依赖引用（可选）"
                placeholder="可选，每行一条：kind:id level version（如 skill:spatial-planning required >=1,<2）"
                rows={2}
                value={form.deps}
                onChange={(e) => setForm({ ...form, deps: e.target.value })}
              />
              <div className="bar">
                <button type="button" onClick={() => setCreating(false)}>
                  取消
                </button>
                <button className="primary" disabled={locked}>
                  创建专家
                </button>
              </div>
            </form>
          )}

          {!loading && filteredExperts.length === 0 ? (
            <div className="record empty-state">
              <p>当前工作区未发现匹配的专家预设。</p>
              <small>可点击上方「新建」或「导入」，或在 `.stratum/experts/` 中放置合规的 `profile.yaml` + `PROFILE.md`。</small>
            </div>
          ) : (
            <div className="expert-grid">
              {filteredExperts.map((exp) => {
                const badge = DEP_BADGE[exp.dependency_status] ?? DEP_BADGE.missing
                const isActive = a.activeExpert?.id === exp.id
                return (
                  <article className={'expert-card' + (isActive ? ' active-card' : '')} key={exp.id}>
                    <div className="expert-head">
                      <span className="expert-icon" aria-hidden="true">
                        {exp.icon || '✦'}
                      </span>
                      <div className="expert-title">
                        <strong>{exp.name}</strong>
                        <small>
                          {exp.id} · v{exp.version} · {SCOPE_LABEL[exp.source_scope] || exp.source_scope}
                        </small>
                      </div>
                      <span className={'dep-badge ' + badge.cls}>{badge.label}</span>
                    </div>
                    <p className="expert-desc">{exp.description}</p>
                    {exp.tags?.length > 0 && (
                      <div className="spec">
                        {exp.tags.map((t) => (
                          <span key={t}>{t}</span>
                        ))}
                      </div>
                    )}
                    <div className="bar expert-actions">
                      <button onClick={() => openDetail(exp.id)} disabled={busy}>
                        依赖与详情
                      </button>
                      {isActive ? (
                        <button disabled={a.busy || busy} onClick={exitExpert}>
                          <Check size={14} />
                          退出
                        </button>
                      ) : (
                        <button
                          className="primary"
                          disabled={a.busy || busy}
                          onClick={() => summon(exp.id)}
                        >
                          {a.activeExpert ? '切换召唤' : '召唤'}
                        </button>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </>
      )}

      {tab === 'square' && detail && (
        <div className="expert-detail">
          <div className="bar">
            <button onClick={() => setDetail(null)}>返回列表</button>
            <strong>
              {detail.expert.icon ? detail.expert.icon + ' ' : ''}
              {detail.expert.name} ({detail.expert.id} v{detail.expert.version})
            </strong>
            <div className="hub-tabs">
              <button disabled={locked} onClick={() => handleExport(detail.expert.id)} title="导出专家清单">
                <Download size={14} />
                导出
              </button>
              {detail.expert.source_scope !== 'builtin' && (
                <button
                  className="failure"
                  disabled={locked}
                  onClick={() => handleUninstall(detail.expert)}
                  title="卸载专家（保留共享资源）"
                >
                  <Trash2 size={14} />
                  卸载
                </button>
              )}
            </div>
          </div>

          <p>{detail.expert.description}</p>

          <h4>依赖状态检查</h4>
          {detail.report.items.length === 0 ? (
            <p>该专家零外部依赖，可直接召唤。</p>
          ) : (
            detail.report.items.map((item) => (
              <div className="record dep-row" key={item.spec.kind + ':' + item.spec.id}>
                <div className="bar">
                  <strong>
                    {item.spec.kind}:{item.spec.id}
                    {item.spec.version ? ` (${item.spec.version})` : ''}
                  </strong>
                  <span className={'dep-badge ' + (item.status === 'ready' ? 'badge-ok' : item.spec.level === 'required' ? 'badge-err' : 'badge-warn')}>
                    {item.spec.level} · {STATUS_LABEL[item.status] || item.status}
                  </span>
                </div>
                <p>{item.impact}</p>
                {item.matched_source && (
                  <small>命中来源：{SCOPE_LABEL[item.matched_source] || item.matched_source} · 版本：{item.installed_version || '未标明'}</small>
                )}
                {item.resolution_steps.length > 0 && (
                  <ul className="steps-list">
                    {item.resolution_steps.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                )}
              </div>
            ))
          )}

          <h4>安装与补齐计划预览</h4>
          <div className="record">
            <div className="bar">
              <strong>{detail.plan.summary}</strong>
              <label className="opt-toggle">
                <input
                  type="checkbox"
                  checked={includeOptional}
                  disabled={busy}
                  onChange={(e) => void openDetail(detail.expert.id, e.target.checked)}
                />
                同时包含可选依赖
              </label>
            </div>
            {detail.plan.has_conflicts && (
              <p className="failure">
                <ShieldAlert size={14} /> 存在版本冲突，系统不会静默覆盖，请先按提示手动协调版本。
              </p>
            )}
            {detail.plan.items.map((item) => (
              <div className="plan-item" key={item.key}>
                <div className="bar">
                  <span>
                    <code>{item.key}</code> ({item.level})
                  </span>
                  <span className="dep-badge badge-neutral">
                    {ACTION_LABEL[item.action] || item.action}
                    {item.target_version ? ' v' + item.target_version : ''}
                  </span>
                </div>
                <small>{item.reason}</small>
                {item.permissions_required.length > 0 && (
                  <small className="block-note">
                    权限需求：{item.permissions_required.join(', ')}
                  </small>
                )}
                {item.manual_steps.length > 0 && (
                  <ul className="steps-list">
                    {item.manual_steps.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                )}
              </div>
            ))}
            {detail.skipped_optional && detail.skipped_optional.length > 0 && (
              <div className="plan-item">
                <small className="block-note">
                  本次将跳过以下可选依赖（勾选「同时包含可选依赖」可一并处理）：
                  {detail.skipped_optional.map((s) => ` ${s.key} (${STATUS_LABEL[s.status] || s.status})`).join('、')}
                </small>
              </div>
            )}
            <div className="bar">
              {detail.plan.items.some((i) => i.action === 'install' || i.action === 'update') && (
                <button
                  className="primary"
                  disabled={locked || !detail.plan.executable}
                  onClick={() => installDeps(detail.expert.id)}
                >
                  确认并补齐依赖
                </button>
              )}
              <button
                className="primary"
                disabled={a.busy || busy || !detail.report.can_activate}
                onClick={() => summon(detail.expert.id)}
              >
                召唤此专家
              </button>
            </div>
          </div>

          <h4>角色指导预览（PROFILE.md）</h4>
          <pre className="source">{detail.instructions}</pre>
        </div>
      )}

      {tab === 'resources' && (
        <div className="shared-resources">
          <div className="bar">
            <small>所有 Skills、MCP 与插件由宿主集中管理；共享依赖仅安装一次并按引用计数保护。</small>
            <button
              disabled={locked || !resources?.unreferenced_managed.length}
              onClick={pruneResources}
            >
              清理无引用托管资源 ({resources?.unreferenced_managed.length ?? 0})
            </button>
          </div>
          {!resources || resources.resources.length === 0 ? (
            <p>当前未发现共享资源。</p>
          ) : (
            resources.resources.map((rec) => (
              <div className="record" key={rec.key}>
                <div className="bar">
                  <strong>
                    {rec.kind}:{rec.id} {rec.version ? `v${rec.version}` : ''}
                  </strong>
                  <span className={'dep-badge ' + (rec.status === 'ready' ? 'badge-ok' : 'badge-warn')}>
                    {STATUS_LABEL[rec.status] || rec.status}
                  </span>
                </div>
                <small>
                  来源：{SCOPE_LABEL[rec.source_scope] || rec.source_scope} ·{' '}
                  {rec.managed ? '系统托管' : '手动/内置'}
                  {rec.path ? ` · ${rec.path}` : ''}
                </small>
                {rec.detail && <p>{rec.detail}</p>}
                {rec.auth_env.length > 0 && (
                  <small className="block-note">
                    凭据环境变量名（仅走宿主安全渠道）：{rec.auth_env.join(', ')}
                  </small>
                )}
                <div className="spec">
                  {rec.consumers.length > 0 ? (
                    rec.consumers.map((c) => <span key={c}>引用：{c}</span>)
                  ) : (
                    <span>无专家引用</span>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
