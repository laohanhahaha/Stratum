import { useEffect, useState } from 'react'
import { Circle, CircleCheck, CircleDashed, CircleAlert, FileCode2, RefreshCw } from 'lucide-react'
import type { Agent } from './client'

type Props = { a: Agent }
function useResource<T>(a: Agent, op: string, args: object = {}) {
  const [data, update] = useState<T>()
  const [error, fail] = useState('')
  const [busy, setBusy] = useState(false)
  async function run(action = op, params = args) {
    setBusy(true)
    fail('')
    try {
      const value = await a.request<T>(action, params)
      update(value)
      return value
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    void run()
  }, [])
  return {
    data,
    run,
    locked: a.plan || a.busy || busy,
    busy,
    notice: (
      <>
        {error && (
          <p className="failure" role="alert">
            {error}
          </p>
        )}
        {busy && <p role="status">处理中…</p>}
      </>
    ),
  }
}
function Access({ a }: { a: Agent }) {
  return a.plan ? (
    <div className="callout bar">
      规划模式下仅供查看
      <button disabled={a.busy} onClick={() => a.setPlan(false)}>
        切换到构建模式
      </button>
    </div>
  ) : null
}
type Suggestion = { key: string; text: string; source: string }
type Note = Suggestion & { version: number; expires_at: number | null }
type Notes = { notes: Note[]; pending: Suggestion[] }
export function Memories({ a }: Props) {
  const { data, run, notice, locked, busy } = useResource<Notes>(a, 'notes')
  const [draft, edit] = useState<Partial<Note>>()
  const [days, ttl] = useState('')
  const [filter, search] = useState('')
  useEffect(() => {
    if (data) a.setPending(data.pending.length)
  }, [data])
  const start = (n?: Note) => {
    edit(n ?? { key: '', text: '' })
    ttl(n ? 'keep' : '')
  }
  return (
    <div className="resource">
      <div className="bar">
        <small>
          {a.options?.memory === 'off' ? '自动召回已关闭，可在工作区设置中开启' : '已启用项目记忆'}{' '}
          · {data?.notes.length ?? 0} 条
        </small>
        <button onClick={() => run()} disabled={busy} title="刷新">
          <RefreshCw />
        </button>
        <button className="primary" disabled={locked} onClick={() => start()}>
          新增记忆
        </button>
      </div>
      <Access a={a} />
      {notice}
      {draft && (
        <form
          className="record"
          onSubmit={async (e) => {
            e.preventDefault()
            if (
              await run('save', { ...draft, days: days === 'keep' ? days : Number(days) || null })
            )
              edit(undefined)
          }}
        >
          <input
            autoFocus
            aria-label="记忆名称"
            placeholder="名称，如 test-command"
            maxLength={64}
            required
            disabled={!!draft.version}
            value={draft.key}
            onChange={(e) => edit({ ...draft, key: e.target.value })}
          />
          <textarea
            aria-label="记忆内容"
            placeholder="需要跨会话保留的项目约定"
            value={draft.text}
            onChange={(e) => edit({ ...draft, text: e.target.value })}
            maxLength={1000}
            required
          />
          <div className="bar">
            <select aria-label="有效期" value={days} onChange={(e) => ttl(e.target.value)}>
              {draft.version && <option value="keep">保持有效期</option>}
              <option value="">长期有效</option>
              {[1, 7, 30, 90].map((d) => (
                <option key={d} value={d}>
                  {d} 天
                </option>
              ))}
            </select>
            <button type="button" onClick={() => edit(undefined)}>
              取消
            </button>
            <button className="primary" disabled={locked}>
              保存记忆
            </button>
          </div>
        </form>
      )}
      {!!data?.pending.length && (
        <>
          <h4>待确认 · 断开连接后清空</h4>
          {data.pending.map((n) => (
            <div className="record" key={n.key}>
              <b>{n.key}</b>
              <p>{n.text}</p>
              {data.notes.some((x) => x.key === n.key) && <p>接受后将覆盖同名记忆。</p>}
              <div className="bar">
                <button disabled={locked} onClick={() => run('reject', { key: n.key })}>
                  忽略
                </button>
                <button
                  className="primary"
                  disabled={locked}
                  onClick={() => run('accept', { key: n.key })}
                >
                  接受
                </button>
              </div>
            </div>
          ))}
        </>
      )}
      {data && data.notes.length > 0 ? (
        <input
          type="search"
          placeholder="查找记忆"
          value={filter}
          onChange={(e) => search(e.target.value)}
        />
      ) : (
        <p>还没有已保存的项目记忆。</p>
      )}
      {data?.notes
        .filter((n) => (n.key + ' ' + n.text).toLowerCase().includes(filter.toLowerCase()))
        .map((n) => (
          <div className="record" key={n.key}>
            <b>{n.key}</b>
            <p>{n.text}</p>
            <div className="bar">
              <small>
                {n.expires_at
                  ? new Date(n.expires_at * 1000).toLocaleString() + ' 到期'
                  : '长期有效'}
              </small>
              <button disabled={locked} onClick={() => start(n)}>
                编辑
              </button>
              <button
                className="failure"
                disabled={locked}
                onClick={() => {
                  if (confirm('忘记 ' + n.key + '？历史消息仍会保留。'))
                    void run('forget', { key: n.key, version: n.version })
                }}
              >
                忘记
              </button>
            </div>
          </div>
        ))}
    </div>
  )
}
type Collection = {
  documents?: { path: string; chunks: number }[]
  hits?: { doc_path: string; snippet: string; chunk_id: string }[]
  indexed_files?: number
}
export function Library({
  a,
  path,
  browse,
  insert,
}: Props & { path: string; browse: () => void; insert: (text: string) => void }) {
  const { data, run, notice, locked, busy } = useResource<Collection>(a, 'list')
  const [query, set] = useState('')
  return (
    <div className="resource">
      <div className="bar">
        <small>本地 RAG · Agent 检索{a.options?.rag ? '已启用' : '已关闭'}</small>
        <button onClick={browse}>选择文档</button>
      </div>
      <Access a={a} />
      {path ? (
        <div className="bar record">
          <span className="truncate">{path}</span>
          <button className="primary" disabled={locked} onClick={() => run('index', { path })}>
            建立索引
          </button>
        </div>
      ) : (
        <p>选择项目内的 Markdown、TXT 或 PDF 文件，单个文件不超过 20 MB。</p>
      )}
      <form
        className="bar"
        onSubmit={(e) => {
          e.preventDefault()
          void run(query.trim() ? 'search' : 'list', { query: query.trim() })
        }}
      >
        <input
          aria-label="搜索文档"
          placeholder="搜索已索引文档"
          value={query}
          onChange={(e) => set(e.target.value)}
        />
        <button className="primary" disabled={busy}>
          搜索
        </button>
      </form>
      {notice}
      {data?.indexed_files !== undefined && (
        <p>{data.indexed_files ? '已更新索引' : '文件未变化，已跳过'}</p>
      )}
      {data?.hits && (
        <div className="bar">
          {data.hits.length} 条结果
          <button
            onClick={() => {
              set('')
              void run()
            }}
          >
            全部文档
          </button>
        </div>
      )}
      {data?.hits?.map((h) => (
        <div className="record" key={h.chunk_id}>
          <b>{h.doc_path}</b>
          <p>{h.snippet}</p>
          <button
            onClick={() =>
              insert('参考文档 ' + h.doc_path + '（' + h.chunk_id + '）\n' + h.snippet + '\n')
            }
          >
            引用片段
          </button>
        </div>
      ))}
      {data?.documents?.length === 0 && <p>当前知识库还没有文档。</p>}
      {data?.documents?.map((d) => (
        <div className="bar record" key={d.path}>
          <span className="truncate" title={d.path}>
            {d.path}
          </span>
          <small>{d.chunks} 个分块</small>
          <button
            disabled={locked}
            onClick={() => {
              if (confirm('移除 ' + d.path + ' 的索引？源文件将保留。'))
                void run('delete', { path: d.path })
            }}
          >
            移除
          </button>
        </div>
      ))}
    </div>
  )
}
export function Preview({
  a,
  path,
  insert,
  back,
}: Props & { path: string; insert: () => void; back: () => void }) {
  const { data, notice } = useResource<{ text: string; truncated: boolean }>(a, 'preview', { path })
  return (
    <div className="resource">
      <div className="bar">
        <button onClick={back}>返回</button>
        <span className="truncate" title={path}>
          {path}
        </span>
        <button className="primary" onClick={insert}>
          引用路径
        </button>
      </div>
      {notice}
      {data && (
        <>
          <pre className="source">{data.text}</pre>
          {data.truncated && <p>仅显示前 64 KiB</p>}
        </>
      )}
    </div>
  )
}
const states = {
  done: CircleCheck,
  pending: Circle,
  in_progress: CircleDashed,
  blocked: CircleAlert,
}
export function Inspector({ a, preview }: Props & { preview: (path: string) => void }) {
  const ctx = a.stats?.context,
    usage = a.stats?.usage,
    plan = a.progress
  return (
    <div className="resource">
      <div className="bar">
        <b>任务计划</b>
        <small>{a.busy ? '执行中' : a.stats?.status || '未开始'}</small>
      </div>
      {plan?.steps.length ? (
        <>
          <p>
            {plan.goal} · {plan.done_count}/{plan.total_count}
          </p>
          {plan.steps.map((s, i) => {
            const Icon = states[s.status] ?? Circle
            return (
              <div className="step" key={i}>
                <Icon
                  className={
                    s.status === 'done' ? 'success' : s.status === 'blocked' ? 'failure' : 'accent'
                  }
                />
                <div>
                  {s.title}
                  {s.note && <p>{s.note}</p>}
                </div>
              </div>
            )
          })}
        </>
      ) : (
        <p>Agent 调用 update_plan 后，步骤会显示在这里。</p>
      )}
      <h4>上下文</h4>
      {ctx ? (
        <>
          <div className="bar">
            估算用量
            <small>
              {ctx.estimated.toLocaleString()} / {ctx.window.toLocaleString()}
            </small>
          </div>
          <progress max={ctx.window} value={ctx.estimated} />
          <p>
            压缩阈值 {ctx.threshold.toLocaleString()} · 已压缩 {ctx.compactions} 次 · 仓库地图
            {ctx.repo_map ? '已注入' : '未注入'}
          </p>
        </>
      ) : (
        <p>本次连接完成一轮对话后显示。</p>
      )}
      {usage && (
        <>
          <h4>会话用量</h4>
          <div className="metrics">
            {Object.entries({
              '总 Tokens': usage.total_tokens,
              估算费用: '$' + usage.cost.total.toFixed(4),
              '输入（未缓存）': usage.input_tokens,
              输出: usage.output_tokens,
              缓存读取: usage.cache_read_tokens,
              缓存写入: usage.cache_write_tokens,
              推理: usage.reasoning_tokens,
              缓存命中率: ctx?.hit_rate != null ? (100 * ctx.hit_rate).toFixed(1) + '%' : '—',
            }).map(([k, v]) => (
              <div className="metric" key={k}>
                {k}
                <b>{v.toLocaleString()}</b>
              </div>
            ))}
          </div>
          {!ctx && <p>历史用量仅统计当前分支已保存的记录。</p>}
        </>
      )}
      <h4>Agent 文件变更</h4>
      <p>
        {ctx
          ? '已跟踪 ' + ctx.tracked + ' 个文件 · 修改 ' + ctx.modified.length + ' 个'
          : '尚无本轮跟踪信息'}
      </p>
      {ctx?.modified.map((p) => (
        <button key={p} onClick={() => preview(p)}>
          <FileCode2 />
          {p}
        </button>
      ))}
    </div>
  )
}
