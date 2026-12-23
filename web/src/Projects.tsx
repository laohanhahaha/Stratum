import { useEffect, useRef, useState } from 'react'
import { ArrowUpLeft, Check, ChevronRight, Folder, FolderOpen, LoaderCircle } from 'lucide-react'
import type { Agent } from './client'

type FolderItem = { name: string; path: string }
type Project = FolderItem & { scope: string }

export function Projects({
  a,
  change,
  draft,
}: {
  a: Agent
  change: (scope: string) => void
  draft: boolean
}) {
  const [projects, setProjects] = useState<Project[]>([])
  const [folders, setFolders] = useState<FolderItem[]>([])
  const [folder, setFolder] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, fail] = useState('')
  const [filter, search] = useState('')
  const mounted = useRef(true)
  const info = a.info!
  async function browse(path: string) {
    setLoading(true)
    fail('')
    try {
      const entries = await a.request<FolderItem[]>('directories', { folder: path })
      setFolder(path)
      setFolders(entries)
      search('')
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => {
    mounted.current = true
    a.request<Project[]>('projects')
      .then(setProjects)
      .catch((e) => fail(e.message))
    void browse('')
    return () => {
      mounted.current = false
    }
  }, [])
  const disabled = loading || a.busy || !a.online
  const losses = [
    draft && '未发送的草稿',
    a.pending > 0 && '待确认的记忆',
    info.models.some((m) => m.temporary) && '临时密钥',
  ]
    .filter(Boolean)
    .join('、')
  async function choose(target: { scope: string } | { folder: string } | Record<string, never>) {
    if (disabled) return
    setLoading(true)
    fail('')
    try {
      const { scope } = await a.request<{ scope: string | null }>('project', target)
      if (!mounted.current || !scope) return
      if (scope === info.scope) {
        fail('已在当前项目中。')
        return
      }
      if (losses && !confirm('切换项目会清除' + losses + '。确定切换吗？')) return
      change(scope)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setLoading(false)
    }
  }
  const visible = folders.filter((f) => f.name.toLowerCase().includes(filter.toLowerCase()))
  return (
    <div className="projects">
      <div className="current-project">
        <FolderOpen />
        <div>
          <b>{info.workspace}</b>
          <small>{info.path}</small>
        </div>
        <Check size={15} />
      </div>
      <button className="primary" disabled={disabled} onClick={() => choose({})}>
        {loading ? <LoaderCircle className="spin" /> : <FolderOpen />}打开其他文件夹…
      </button>
      {error && (
        <p className="failure" role="alert">
          {error}
        </p>
      )}
      {projects.length > 1 && (
        <>
          <h4>已打开的项目</h4>
          <div className="project-list">
            {projects
              .filter((p) => p.scope !== info.scope)
              .reverse()
              .map((p) => (
                <button
                  key={p.scope}
                  disabled={disabled}
                  onClick={() => choose({ scope: p.scope })}
                >
                  <Folder />
                  <div>
                    <b>{p.name}</b>
                    <small>{p.path}</small>
                  </div>
                  <ChevronRight size={14} />
                </button>
              ))}
          </div>
        </>
      )}
      <h4>从当前项目选择子目录</h4>
      {folder && (
        <div className="project-parent">
          <button
            title="上一级"
            disabled={disabled}
            onClick={() => browse(folder.split('/').slice(0, -1).join('/'))}
          >
            <ArrowUpLeft />
          </button>
          <span className="truncate" title={folder}>
            {folder}
          </span>
          <button disabled={disabled} onClick={() => choose({ folder })}>
            打开此目录
          </button>
        </div>
      )}
      <input
        type="search"
        aria-label="筛选子目录"
        placeholder="筛选子目录"
        value={filter}
        onChange={(e) => search(e.target.value)}
      />
      <div className="project-list">
        {visible.map((f) => (
          <div key={f.path}>
            <button disabled={disabled} title={'浏览 ' + f.name} onClick={() => browse(f.path)}>
              <Folder />
              <span className="truncate">{f.name}</span>
              <ChevronRight size={14} />
            </button>
            <button
              aria-label={'打开项目 ' + f.name}
              disabled={disabled}
              onClick={() => choose({ folder: f.path })}
            >
              打开
            </button>
          </div>
        ))}
        {!visible.length && !loading && <p>没有匹配的子目录</p>}
      </div>
      <p>请只打开信任的项目。切换后从规划模式开始，已保存的会话留在原项目。</p>
    </div>
  )
}
