import { useEffect, useRef, useState } from 'react'

export type Options = {
  thinking: 'off' | 'low' | 'medium' | 'high'
  compaction: 'session' | 'request' | 'sync'
  context: number | null
  turns: number | null
  execution: 'sequential' | 'parallel'
  sandbox: 'local' | 'docker'
  repo_map: boolean
  diagnostics: boolean
  recall: boolean
  multi_agent: boolean
  skills: boolean
  memory: 'off' | 'rules' | 'semantic'
  rag: boolean
}
type Plan = {
  goal: string
  done_count: number
  total_count: number
  steps: { title: string; note: string; status: 'pending' | 'in_progress' | 'done' | 'blocked' }[]
}
type Stats = {
  status: string | null
  plan: Plan
  usage: {
    total_tokens: number
    input_tokens: number
    output_tokens: number
    cache_read_tokens: number
    cache_write_tokens: number
    reasoning_tokens: number
    cost: { total: number }
  }
  context?: {
    estimated: number
    window: number
    threshold: number
    compactions: number
    tracked: number
    modified: string[]
    repo_map: boolean
    hit_rate: number | null
    turns: number
  }
}
export type Agent = ReturnType<typeof useAgent>
export type ModelConfig = {
  id: string
  window: number
  output: number
  reasoning: boolean
  images: boolean
}
export type Profile = {
  id: string
  name: string
  api: string
  url: string
  anonymous: boolean
  models: ModelConfig[]
}
type Catalog = { profiles: Profile[]; models: Model[] }
export type Model = {
  provider: string
  profile: string | null
  modelId: string
  label: string
  key: string
  temporary?: boolean
  configured?: boolean
  ready: boolean
  env: string
  window: number
  api: string
  reasoning: boolean
  output: number
  images: boolean
}
type Hello = {
  type: 'hello'
  defaults: Options
  scope: string
  models: Model[]
  path: string
  workspace: string
  branch: string
}
type Session = { id: string; title: string }
type Entry = { path: string; folder: boolean; name: string }
type Files = { type: 'files'; folder: string; items: Entry[] }
type Call = { id: string; name: string; args: Record<string, unknown> }
type Approval = Call & { type: 'approval'; reason: string }
export type Message = {
  role: 'assistant' | 'user' | 'tool' | 'error' | 'note'
  text: string
  id?: string
  name?: string
  running?: boolean
  failed?: boolean
  args?: Call['args']
}
export type ExpertSummary = {
  id: string
  name: string
  version: string
  description: string
  icon?: string | null
  tags: string[]
  source_scope: string
  active?: boolean
  dependency_status: string
  can_activate: boolean
  blocking_count: number
  warning_count: number
}
type Packet =
  | { type: 'unavailable'; text: string }
  | Hello
  | Files
  | Approval
  | { type: 'list'; items: Session[] }
  | {
      type: 'history'
      items: Message[]
      id: string
      model?: string
      stats: Stats
      expert?: ExpertSummary | null
    }
  | { type: 'start'; id: string; expert?: ExpertSummary | null }
  | { type: 'delta' | 'error' | 'warning'; text: string }
  | { type: 'done'; stopped: boolean; stats?: Stats; pending?: number }
  | { type: 'response'; id: string; value: unknown; error?: string }
  | ({ type: 'tool' } & Call)
  | { type: 'result'; id: string; text: string; failed: boolean; plan?: Plan }

export function useAgent(project: string) {
  const [unavailable, setUnavailable] = useState('')
  const socket = useRef<WebSocket | null>(null)
  const [profiles, setProfiles] = useState<Profile[]>([])
  const [info, setInfo] = useState<Hello>()
  const [online, setOnline] = useState(false)
  const [sid, setSid] = useState('')
  const [model, setModel] = useState('')
  const [options, setOptions] = useState<Options>()
  const [stats, setStats] = useState<Stats>()
  const [progress, setProgress] = useState<Plan>()
  const [pending, setPending] = useState(0)
  const requests = useRef(new Map<string, (value: unknown, error?: string) => void>())
  const [sessions, setSessions] = useState<Session[]>([])
  const [files, setFiles] = useState<Files>()
  const [messages, setMessages] = useState<Message[]>([])
  const [approvals, setApprovals] = useState<Approval[]>([])
  const [busy, setBusy] = useState(false)
  const [warning, warn] = useState('')
  const [plan, setPlan] = useState(true)
  const [activeExpert, setActiveExpert] = useState<ExpertSummary | null>(null)
  const send = (data: object) => {
    if (socket.current?.readyState !== WebSocket.OPEN) {
      warn('服务已断开，请等待重新连接')
      return false
    }
    socket.current.send(JSON.stringify(data))
    return true
  }
  function request<T>(op: string, args: object = {}): Promise<T> {
    return new Promise((resolve, reject) => {
      const id = crypto.randomUUID()
      if (!send({ type: 'workspace', op, plan, ...args, id }))
        return reject(new Error('服务未连接'))
      requests.current.set(id, (value, error) =>
        error ? reject(new Error(error)) : resolve(value as T),
      )
    })
  }
  async function saveProfiles(profiles: Profile[], keyFor?: string, value?: string) {
    const result = await request<Catalog>('providers', { profiles, keyFor, value })
    localStorage.setItem('stratum.providers.' + info!.scope, JSON.stringify(result.profiles))
    if (!result.models.some((m) => m.key === model)) setModel('')
    setProfiles(result.profiles)
    setInfo((prev) => prev && { ...prev, models: result.models })
    return result.models
  }
  async function credential(spec: Model, value: string) {
    const { temporary } = await request<{ temporary: boolean }>('credential', {
      model: spec.key,
      value,
    })
    setInfo(
      (prev) =>
        prev && {
          ...prev,
          models: prev.models.map((m) => {
            if (m.provider !== spec.provider) return m
            const configured = m.configured ?? m.ready
            return { ...m, configured, temporary, ready: configured || temporary }
          }),
        },
    )
  }
  function configure(key: string, prefs = options) {
    if (!info || !prefs) return
    const spec = info.models.find((m) => m.key === key)
    if (!spec) return
    const next: Options = {
      ...prefs,
      thinking: spec.reasoning ? prefs.thinking : 'off',
      context: prefs.context ? Math.min(prefs.context, spec.window) : null,
    }
    localStorage.setItem(
      'stratum.preferences.' + info.scope,
      JSON.stringify({ key, options: next }),
    )
    setOptions(next)
    setModel(key)
  }
  useEffect(() => {
    let closed = false,
      timer = 0
    let scope = project
    const connect = () => {
      const url = new URL('/ws', location.href)
      url.protocol = 'ws:'
      if (scope) url.searchParams.set('project', scope)
      const ws = new WebSocket(url)
      socket.current = ws
      ws.onclose = () => {
        if (closed) return
        for (const reject of requests.current.values()) reject(null, '连接已断开')
        requests.current.clear()
        setPending(0)
        setOnline(false)
        setBusy(false)
        setApprovals([])
        setPlan(true)
        setMessages((prev) =>
          prev.map((m) => (m.running ? { ...m, running: false, failed: true } : m)),
        )
        warn('服务已断开，重连后请从历史中重新打开会话。')
        timer = window.setTimeout(connect, 2000)
      }
      ws.onmessage = async (event) => {
        if (closed) return
        const data = JSON.parse(event.data) as Packet
        switch (data.type) {
          case 'unavailable':
            closed = true
            setOnline(false)
            setUnavailable(data.text)
            break
          case 'hello': {
            scope = data.scope
            sessionStorage.setItem('stratum.project', scope)
            setActiveExpert(null)
            warn('')
            let restored: Profile[] = []
            try {
              const raw = localStorage.getItem('stratum.providers.' + scope)
              if (raw) {
                const catalog = await request<Catalog>('providers', { profiles: JSON.parse(raw) })
                restored = catalog.profiles
                data.models = catalog.models
              }
            } catch {
              warn('自定义服务配置未能恢复，请在设置中检查。')
            }
            if (closed || ws.readyState !== WebSocket.OPEN) return
            setProfiles(restored)
            setInfo(data)
            setOnline(true)
            let stored: { key?: string; options?: Options } = {}
            try {
              stored =
                JSON.parse(localStorage.getItem('stratum.preferences.' + data.scope) || '{}') || {}
            } catch {
              /* Recover corrupt preferences using server defaults. */
            }
            setOptions({ ...data.defaults, ...stored.options })
            const saved = stored.key ?? localStorage.getItem('stratum.model')
            setModel(
              (
                data.models.find((m) => m.key === saved) ??
                data.models.find((m) => m.ready) ??
                data.models[0]
              ).key,
            )
            send({ type: 'list' })
            break
          }
          case 'response':
            requests.current.get(data.id)?.(data.value, data.error)
            requests.current.delete(data.id)
            break
          case 'warning':
            warn(data.text)
            break
          case 'list':
            setSessions(data.items)
            break
          case 'files':
            setFiles(data)
            break
          case 'history':
            setMessages(data.items)
            setSid(data.id)
            setPlan(true)
            setStats(data.stats)
            setProgress(data.stats.plan)
            setActiveExpert(data.expert ?? null)
            if (data.model) setModel(data.model)
            break
          case 'start':
            setSid(data.id)
            if ('expert' in data) setActiveExpert(data.expert ?? null)
            break
          case 'approval':
            setApprovals((prev) => [...prev, data])
            break
          case 'delta':
            setMessages((prev) => {
              const last = prev.at(-1)
              return last?.role === 'assistant'
                ? [...prev.slice(0, -1), { ...last, text: last.text + data.text }]
                : [...prev, { role: 'assistant', text: data.text }]
            })
            break
          case 'error':
            setMessages((prev) => [...prev, { role: 'error', text: data.text }])
            break
          case 'tool':
            setMessages((prev) => [
              ...prev,
              {
                role: 'tool',
                text: '',
                name: data.name,
                args: data.args,
                id: data.id,
                running: true,
              },
            ])
            break
          case 'result':
            if (data.plan) setProgress(data.plan)
            setMessages((prev) =>
              prev.map((m) =>
                m.id === data.id && m.running
                  ? { ...m, text: data.text, failed: data.failed, running: false }
                  : m,
              ),
            )
            break
          case 'done':
            if (data.stats) {
              setStats(data.stats)
              setProgress(data.stats.plan)
            }
            if (data.pending !== undefined) setPending(data.pending)
            setBusy(false)
            setApprovals([])
            send({ type: 'list' })
            if (data.stopped)
              setMessages((prev) => [
                ...prev,
                { role: 'note', text: '任务已暂停，可继续发送指令。' },
              ])
            break
        }
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(timer)
      socket.current?.close()
    }
  }, [project])
  function submit(text: string) {
    const spec = info?.models.find((m) => m.key === model)
    if (!spec || !options) return false
    const effective = {
      ...options,
      thinking: spec.reasoning ? options.thinking : 'off',
      context: options.context ? Math.min(options.context, spec.window) : null,
    }
    if (
      !text.trim() ||
      busy ||
      !send({ type: 'ask', model, plan, id: sid, text, options: effective })
    )
      return false
    setBusy(true)
    warn('')
    setMessages((prev) => [...prev, { role: 'user', text }])
    return true
  }
  function decide(id: string, allow: boolean) {
    if (send({ type: 'decide', id, allow })) setApprovals((prev) => prev.filter((a) => a.id !== id))
  }
  function open(id: string) {
    if (busy) return
    warn('')
    if (id) send({ type: 'open', id })
    else {
      if (sid || activeExpert) send({ type: 'new' })
      setStats(undefined)
      setProgress(undefined)
      setSid('')
      setPlan(true)
      setMessages([])
      setActiveExpert(null)
    }
  }
  return {
    info,
    unavailable,
    sid,
    model,
    profiles,
    saveProfiles,
    credential,
    configure,
    options,
    stats,
    progress,
    pending,
    setPending,
    request,
    sessions,
    files,
    messages,
    approvals,
    busy,
    warning,
    warn,
    plan,
    setPlan,
    activeExpert,
    setActiveExpert,
    send,
    submit,
    decide,
    open,
    online,
  }
}
