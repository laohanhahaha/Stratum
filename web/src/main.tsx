import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import Markdown from 'react-markdown'
import {
  Activity,
  BrainCircuit,
  Database,
  Eye,
  ArrowUp,
  ArrowUpLeft,
  ArrowUpRight,
  Box,
  BookOpen,
  Bug,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  ClipboardList,
  CodeXml,
  CornerDownLeft,
  Copy,
  FileCode2,
  Folder,
  FolderOpen,
  GitBranch,
  LoaderCircle,
  MessageSquare,
  MessageSquareDashed,
  Moon,
  PanelLeft,
  Plus,
  Search,
  Settings2,
  ShieldCheck,
  Sparkles,
  Square,
  SquarePen,
  Sun,
  Terminal,
  X,
  Zap,
} from 'lucide-react'
import { useAgent, type Message } from './client'
import { ExpertsHub } from './Experts'
import { Projects } from './Projects'
import { Settings } from './Settings'
import { Memories, Library, Inspector, Preview } from './Panels'
import './style.css'
import './panels.css'

const starters = [
  {
    title: '了解项目',
    hint: '梳理项目结构与技术栈',
    Icon: BookOpen,
    text: '请梳理这个项目的目录结构、技术栈和核心执行流程，标注关键入口文件。',
  },
  {
    title: '审查代码',
    hint: '检查最近的代码改动',
    Icon: CodeXml,
    text: '请审查最近的代码改动，按影响程度列出潜在问题，并给出文件位置和修改建议。',
  },
  {
    title: '排查问题',
    hint: '定位错误并寻找修复方案',
    Icon: Bug,
    text: '请帮我定位以下问题，先分析可能的原因，再给出验证步骤：\n',
  },
]
const modelName = (key: string) =>
  key
    .split('/')
    .pop()!
    .replace('deepseek-', 'DeepSeek ')
    .replace('gpt-', 'GPT-')
    .replace('claude-', 'Claude ')
    .replace('gemini-', 'Gemini ')
    .replace('chat', 'Chat')
    .replace('flash', 'Flash')
    .replace('v4-pro', 'V4 Pro')
function CopyButton({ text }: { text: string }) {
  const [status, setStatus] = useState('')
  useEffect(() => {
    if (!status) return
    const timeout = setTimeout(() => setStatus(''), 1800)
    return () => clearTimeout(timeout)
  }, [status])
  return (
    <button
      className="copy"
      title="复制回答"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          setStatus('已复制')
        } catch {
          setStatus('复制失败')
        }
      }}
    >
      {status === '已复制' ? <Check /> : <Copy />}
      <span aria-live="polite">{status}</span>
    </button>
  )
}

function Reply({ message: m }: { message: Message }) {
  if (m.role === 'tool')
    return (
      <details>
        <summary>
          {m.running ? (
            <LoaderCircle className="spin" />
          ) : m.failed ? (
            <CircleAlert className="failure" />
          ) : (
            <Check className="success" />
          )}
          {m.name}
          <span className="truncate">{String(m.args?.path ?? m.args?.command ?? '')}</span>
          <ChevronDown size={14} />
        </summary>
        <pre>
          {m.args && JSON.stringify(m.args, null, 2)}
          {'\n'}
          {m.text}
        </pre>
      </details>
    )
  if (m.role === 'assistant')
    return (
      <article>
        <div className="byline">
          <img src="/mark.svg" width="21" alt="" />
          Stratum <CopyButton text={m.text} />
        </div>
        <div className="markdown">
          <Markdown
            skipHtml
            components={{
              img: () => null,
              a: ({ href, children }) => (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              ),
            }}
          >
            {m.text}
          </Markdown>
        </div>
      </article>
    )
  return <div className={m.role}>{m.text}</div>
}
function ProjectHost() {
  const [project, change] = useState(() => sessionStorage.getItem('stratum.project') ?? '')
  return <App key={project} project={project} change={change} />
}
function App({ project, change }: { project: string; change: (scope: string) => void }) {
  const a = useAgent(project)
  const [dark, setDark] = useState(() => localStorage.getItem('stratum.theme') === 'dark')
  const [draft, write] = useState('')
  const [sidebar, toggle] = useState(innerWidth > 760)
  useEffect(() => {
    const media = matchMedia('(max-width: 760px)')
    const fit = () => toggle(!media.matches)
    media.addEventListener('change', fit)
    return () => media.removeEventListener('change', fit)
  }, [])
  const [panel, setPanel] = useState<
    | ''
    | 'projects'
    | 'files'
    | 'search'
    | 'settings'
    | 'inspector'
    | 'memory'
    | 'library'
    | 'experts'
    | 'preview'
    | 'index'
    | 'model'
    | 'mode'
  >('')
  const [file, pick] = useState('')
  const [origin, source] = useState<'files' | 'inspector'>('files')
  const [query, search] = useState('')
  const input = useRef<HTMLTextAreaElement>(null)
  const thread = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const current = a.info?.models.find((m) => m.key === a.model)
  const active = a.messages.length > 0
  const choose = (key: string) => {
    a.configure(key)
    setPanel('')
  }
  const focus = () => requestAnimationFrame(() => input.current?.focus())
  const open = (id = '') => {
    if (!a.busy) {
      a.open(id)
      write('')
      setPanel('')
      stick.current = true
      if (innerWidth <= 760) toggle(false)
      focus()
    }
  }
  const insert = (text: string) => {
    write(draft.replace(/@$/, '') + text)
    setPanel('')
    if (innerWidth <= 760) toggle(false)
    focus()
  }
  const preview = (path: string, from: 'files' | 'inspector') => {
    pick(path)
    source(from)
    setPanel('preview')
  }
  const browse = (folder = '', index = panel === 'index') => {
    a.send({ type: 'files', folder })
    setPanel(index ? 'index' : 'files')
  }
  function submit() {
    if (!current?.ready) {
      setPanel('settings')
      return
    }
    if (a.submit(draft.trim())) {
      write('')
      stick.current = true
      setPanel('')
    }
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (panel) setPanel('')
        else if (innerWidth <= 760) toggle(false)
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        search('')
        setPanel('search')
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'i') {
        e.preventDefault()
        open()
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })
  useEffect(() => {
    const el = thread.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [a.messages, a.approvals])
  useEffect(() => {
    const el = input.current
    if (el) {
      el.style.height = 'auto'
      el.style.height = el.scrollHeight + 'px'
    }
  }, [draft, active])
  const approval = a.approvals[0]
  useEffect(() => {
    if (approval) {
      setPanel('')
      if (innerWidth <= 760) toggle(false)
    }
  }, [approval])
  const listed = a.sessions.filter((s) => s.title.toLowerCase().includes(query.toLowerCase()))
  const history = (items: typeof listed) =>
    items.map((s) => (
      <button
        key={s.id}
        title={s.title}
        disabled={a.busy}
        className={a.sid === s.id ? 'selected' : ''}
        onClick={() => open(s.id)}
      >
        <MessageSquare />
        <span className="truncate">{s.title}</span>
      </button>
    ))
  const models = a.info?.models.map((m) => (
    <button key={m.key} disabled={a.busy || !m.ready} onClick={() => choose(m.key)}>
      <span className="truncate" title={m.label + ' / ' + m.modelId}>
        {m.profile ? m.label + ' / ' + m.modelId : modelName(m.key)}
      </span>
      {a.model === m.key && <Check size={15} />}
      <small>
        {m.ready ? Math.round(m.window / 1000) + 'K' : panel === 'settings' ? m.env : '未配置'}
      </small>
    </button>
  ))
  if (a.unavailable)
    return (
      <div className="shell" data-theme={dark ? 'dark' : 'light'}>
        <section className="dialog unavailable">
          <h4>项目无法打开</h4>
          <p>{a.unavailable}</p>
          <button
            className="primary"
            onClick={() => {
              sessionStorage.removeItem('stratum.project')
              location.reload()
            }}
          >
            返回启动目录
          </button>
        </section>
      </div>
    )
  return (
    <div className="shell" data-theme={dark ? 'dark' : 'light'}>
      {sidebar && (
        <>
          <div className="shade" onClick={() => toggle(false)} />
          <aside>
            <div className="brand">
              <img src="/mark.svg" width="27" alt="" />
              Stratum
              <button className="icon" title="收起侧栏" onClick={() => toggle(false)}>
                <PanelLeft />
              </button>
            </div>
            <nav>
              <button className="new" disabled={a.busy} onClick={() => open()}>
                <SquarePen />
                新建会话<kbd>Ctrl I</kbd>
              </button>
              <button
                onClick={() => {
                  search('')
                  setPanel('search')
                }}
              >
                <Search />
                搜索会话<kbd>Ctrl K</kbd>
              </button>
              <button onClick={() => browse()}>
                <FolderOpen />
                项目文件
              </button>
              <button onClick={() => setPanel('experts')}>
                <Sparkles />
                专家广场{a.activeExpert && <kbd>{a.activeExpert.name}</kbd>}
              </button>
              <button onClick={() => setPanel('memory')}>
                <BrainCircuit />
                项目记忆{!!a.pending && <kbd>{a.pending} 待确认</kbd>}
              </button>
              <button
                onClick={() => {
                  pick('')
                  setPanel('library')
                }}
              >
                <Database />
                知识库
              </button>
            </nav>
            <section className="recent">
              <h4>最近会话</h4>
              {!a.sid && (
                <div className="selected current">
                  <MessageSquareDashed />
                  新会话
                </div>
              )}
              {history(a.sessions)}
            </section>
            <footer>
              <button disabled={!a.info} onClick={() => setPanel('settings')}>
                <Settings2 />
                工作区设置
              </button>
              <div>
                <span className="device">
                  <Terminal />
                </span>
                <div>
                  本地工作区
                  <span className={a.online ? 'online' : 'offline'}>
                    {a.online ? '已连接' : '连接中'}
                  </span>
                </div>
              </div>
            </footer>
          </aside>
        </>
      )}
      <main className={active ? 'working' : 'welcome'}>
        <header>
          {!sidebar && (
            <button className="icon" title="展开侧栏" onClick={() => toggle(true)}>
              <PanelLeft />
            </button>
          )}
          <button
            className="workspace"
            aria-label={'切换项目 · ' + (a.info?.workspace || '工作区')}
            title={a.busy ? '任务结束后可切换项目' : '切换项目 · ' + (a.info?.path ?? '')}
            disabled={a.busy || !a.online}
            onClick={() => setPanel('projects')}
          >
            <Folder />
            <span className="truncate">{a.info?.workspace || '工作区'}</span>
            <ChevronDown size={14} />
          </button>
          <ChevronRight size={14} />
          <span className="truncate">
            {a.sessions.find((s) => s.id === a.sid)?.title || a.messages[0]?.text || '新会话'}
          </span>
          <div className="actions">
            {a.activeExpert && (
              <span className="expert-pill">
                <button
                  className="expert-pill-btn"
                  title="查看或切换专家"
                  onClick={() => setPanel('experts')}
                >
                  {a.activeExpert.icon ? a.activeExpert.icon + ' ' : ''}
                  <span className="truncate">{a.activeExpert.name}</span>
                </button>
                <button
                  className="expert-pill-exit"
                  title="退出当前专家"
                  aria-label={'退出专家 ' + a.activeExpert.name}
                  disabled={a.busy}
                  onClick={async () => {
                    try {
                      await a.request('expert_exit')
                      a.setActiveExpert(null)
                    } catch (e) {
                      a.warn((e as Error).message)
                    }
                  }}
                >
                  <X size={13} />
                </button>
              </span>
            )}
            {a.info?.branch && (
              <span className="branch">
                <GitBranch size={15} />
                <span className="truncate">{a.info.branch}</span>
              </span>
            )}
            <button className="monitor" title="运行详情" onClick={() => setPanel('inspector')}>
              <Activity />
              <span>
                {a.stats?.context
                  ? Math.round(
                      (a.stats.context.estimated / Math.max(1, a.stats.context.window)) * 100,
                    ) + '% 上下文'
                  : '运行详情'}
              </span>
            </button>
            <button
              className="icon"
              title={dark ? '切换到浅色' : '切换到深色'}
              onClick={() => {
                localStorage.setItem('stratum.theme', dark ? 'light' : 'dark')
                setDark(!dark)
              }}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
          </div>
        </header>
        {a.warning && (
          <button className="warning" onClick={() => a.warn('')}>
            {a.warning}
            <X />
          </button>
        )}
        {active && (
          <div
            className="thread"
            ref={thread}
            onScroll={(e) => {
              const el = e.currentTarget
              stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90
            }}
          >
            <div className="width">
              {a.messages.map((m, i) => (
                <Reply key={i} message={m} />
              ))}
              {a.busy && !approval && (
                <div className="running">
                  <LoaderCircle className="spin" />
                  正在执行
                </div>
              )}
            </div>
          </div>
        )}
        <div className="compose width">
          {!active && (
            <div className="intro">
              <img src="/strata.svg" alt="" width="800" height="220" />
              <h1>今天想构建什么？</h1>
            </div>
          )}
          {approval && (
            <div className="approval">
              <strong>
                <ShieldCheck />
                请求执行 {approval.name}
              </strong>
              <pre>{JSON.stringify(approval.args, null, 2)}</pre>
              {approval.reason}
              <div>
                <button onClick={() => a.decide(approval.id, false)}>拒绝</button>
                <button className="primary" onClick={() => a.decide(approval.id, true)}>
                  允许本次
                </button>
              </div>
            </div>
          )}
          <div className="box">
            <textarea
              rows={1}
              ref={input}
              aria-label="任务描述"
              placeholder={active ? '继续对话…' : '描述你的任务，或输入 @ 引用项目文件…'}
              value={draft}
              maxLength={64000}
              onChange={(e) => {
                const v = e.target.value
                write(v)
                if (v.endsWith('@') && v.length === draft.length + 1) browse()
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault()
                  if (draft.trim() && !a.busy) submit()
                }
              }}
            />
            <div className="controls">
              <button title="引用项目文件" className="icon add" onClick={() => browse()}>
                <Plus size={20} />
              </button>
              <div className="line" />
              <button disabled={a.busy} className="mode" onClick={() => setPanel('mode')}>
                {a.plan ? <ClipboardList /> : <Zap />}
                {a.plan ? '规划' : '构建'}
                <span className="full">模式</span>
                <ChevronDown size={14} />
              </button>
              <button disabled={a.busy} className="model" onClick={() => setPanel('model')}>
                <Box />
                <span className="truncate">
                  {current?.profile
                    ? current.label + ' / ' + current.modelId
                    : current
                      ? modelName(a.model)
                      : '选择模型'}
                </span>
                <ChevronDown size={14} />
              </button>
              {a.busy ? (
                <button
                  className="primary send"
                  title="停止任务"
                  onClick={() => a.send({ type: 'stop' })}
                >
                  <Square size={15} fill="currentColor" />
                </button>
              ) : (
                <button
                  className="primary send"
                  title="发送 (Enter)"
                  disabled={!draft.trim() || !a.online}
                  onClick={submit}
                >
                  <ArrowUp size={22} strokeWidth={2.3} />
                </button>
              )}
            </div>
            {(panel === 'mode' || panel === 'model') && (
              <>
                <div className="dismiss" onClick={() => setPanel('')} />
                <div className={'popover ' + panel}>
                  {panel === 'model' ? (
                    <>
                      {models}
                      <button onClick={() => setPanel('settings')}>
                        <Settings2 />
                        模型设置
                      </button>
                    </>
                  ) : (
                    <>
                      {[true, false].map((p) => (
                        <button
                          key={String(p)}
                          onClick={() => {
                            a.setPlan(p)
                            setPanel('')
                            focus()
                          }}
                        >
                          {p ? <ClipboardList /> : <Zap />}
                          <div>
                            {p ? '规划' : '构建'}
                            <p>{p ? '只读分析，生成实施计划' : '允许编辑文件和运行命令'}</p>
                          </div>
                          {a.plan === p && <Check />}
                        </button>
                      ))}
                    </>
                  )}
                </div>
              </>
            )}
          </div>
          {!active && (
            <div className="starters">
              {starters.map(({ title, Icon, text, hint }) => (
                <button
                  key={title}
                  onClick={() => {
                    write(text)
                    focus()
                  }}
                >
                  <span className="glyph">
                    <Icon />
                  </span>
                  <strong>{title}</strong>
                  <ArrowUpRight className="jump" />
                  <span className="hint">{hint}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        {!active && (
          <div className="shortcuts">
            <span>
              <kbd>
                Enter
                <CornerDownLeft />
              </kbd>
              发送
            </span>
            <span>
              <kbd>Shift</kbd>+<kbd>Enter</kbd>换行
            </span>
            <span>
              <kbd>@</kbd>引用文件
            </span>
          </div>
        )}
      </main>
      {panel && panel !== 'model' && panel !== 'mode' && (
        <div
          className="overlay"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setPanel('')
          }}
        >
          {panel === 'settings' ? (
            a.info && a.options && <Settings a={a} close={() => setPanel('')} />
          ) : (
            <section
              className={
                'dialog ' +
                (panel === 'preview' || panel === 'experts'
                  ? 'preview'
                  : panel === 'search'
                    ? ''
                    : 'tools-dialog')
              }
              role="dialog"
              aria-modal="true"
            >
              <div className="title">
                {
                  {
                    projects: '切换项目',
                    files: '项目文件',
                    index: '选择文档',
                    search: '搜索会话',
                    memory: '项目记忆',
                    experts: '专家广场与共享资源',
                    inspector: '运行详情',
                    library: '知识库',
                    preview: '文件预览',
                  }[panel]
                }
                <button className="icon" title="关闭" onClick={() => setPanel('')}>
                  <X />
                </button>
              </div>
              {panel === 'projects' && a.info && (
                <Projects a={a} change={change} draft={!!draft.trim()} />
              )}
              {panel === 'experts' && <ExpertsHub a={a} close={() => setPanel('')} />}
              {panel === 'memory' && <Memories a={a} />}
              {panel === 'library' && (
                <Library a={a} path={file} browse={() => browse('', true)} insert={insert} />
              )}
              {panel === 'inspector' && (
                <Inspector a={a} preview={(p) => preview(p, 'inspector')} />
              )}
              {panel === 'preview' && (
                <Preview
                  a={a}
                  path={file}
                  back={() => setPanel(origin)}
                  insert={() => insert(' @"' + file + '" ')}
                />
              )}
              {(panel === 'files' || panel === 'index') && (
                <>
                  {panel === 'index' ? (
                    <button onClick={() => setPanel('library')}>返回知识库</button>
                  ) : (
                    <p>点击文件引用路径，点击右侧图标预览内容。</p>
                  )}
                  <div className="folder">
                    {a.files?.folder && (
                      <button
                        onClick={() => browse(a.files!.folder.split('/').slice(0, -1).join('/'))}
                      >
                        <ArrowUpLeft />
                        上一级
                      </button>
                    )}
                    <span className="truncate">
                      {a.info?.workspace}/{a.files?.folder}
                    </span>
                  </div>
                  {a.files?.items.map((item) => (
                    <div className="file-row" key={item.path}>
                      <button
                        disabled={
                          panel === 'index' && !item.folder && !/\.(md|txt|pdf)$/i.test(item.path)
                        }
                        onClick={() => {
                          if (item.folder) return browse(item.path)
                          if (panel === 'index') {
                            pick(item.path)
                            setPanel('library')
                            return
                          }
                          insert(' @"' + item.path + '" ')
                        }}
                      >
                        {item.folder ? <Folder className="accent" /> : <FileCode2 />}
                        <span className="truncate">{item.name}</span>
                        {item.folder && <ChevronRight size={14} />}
                      </button>
                      {!item.folder && panel === 'files' && (
                        <button
                          title={'预览 ' + item.name}
                          onClick={() => preview(item.path, 'files')}
                        >
                          <Eye />
                        </button>
                      )}
                    </div>
                  ))}
                  {a.files?.items.length === 0 && <p>此目录没有可引用的文件</p>}
                </>
              )}
              {panel === 'search' && (
                <>
                  <input
                    autoFocus
                    placeholder="按会话标题搜索"
                    value={query}
                    onChange={(e) => search(e.target.value)}
                  />
                  {listed.length ? history(listed) : <p>未找到会话</p>}
                </>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<ProjectHost />)
