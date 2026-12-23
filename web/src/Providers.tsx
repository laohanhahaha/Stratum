import { useState } from 'react'
import { ArrowLeft, Cable, Check, LoaderCircle, Pencil, Plus, Server, Trash2 } from 'lucide-react'
import type { Agent, Model, ModelConfig, Profile } from './client'

const protocols: Record<string, string> = {
  'openai-completions': 'OpenAI · Chat Completions',
  'openai-responses': 'OpenAI · Responses',
  'anthropic-messages': 'Anthropic · Messages',
  'google-genai': 'Google · Gemini',
}
const blank = (id = ''): ModelConfig => ({
  id,
  window: 128000,
  output: 8192,
  reasoning: false,
  images: false,
})
function create(): Profile {
  return {
    id: crypto.randomUUID(),
    name: '',
    url: '',
    api: 'openai-completions',
    anonymous: false,
    models: [blank()],
  }
}

type Props = { a: Agent; spec: Model; pick: (m: Model) => void; edit: (p?: Profile) => void }
export function ProviderPicker({ a, spec, pick, edit }: Props) {
  const models = a.info!.models
  const services = models.filter((m, i) => models.findIndex((x) => x.provider === m.provider) === i)
  const profile = a.profiles.find((p) => p.id === spec.profile)
  return (
    <>
      <div className="provider-title">
        <h3>模型服务</h3>
        <button className="accent" disabled={a.busy} onClick={() => edit(create())}>
          <Plus />
          添加服务
        </button>
      </div>
      <div className="provider-fields">
        <label>
          服务商
          <select
            className="wide"
            aria-label="服务商"
            value={spec.provider}
            onChange={(e) => pick(models.find((m) => m.provider === e.target.value)!)}
          >
            {services.map((m) => (
              <option key={m.provider} value={m.provider}>
                {m.label}
                {m.profile ? ' · 自定义' : ''}
                {m.ready ? '' : ' · 未配置'}
              </option>
            ))}
          </select>
        </label>
        <label>
          默认模型
          <select
            className="wide"
            aria-label="默认模型"
            value={spec.key}
            onChange={(e) => pick(models.find((m) => m.key === e.target.value)!)}
          >
            {models
              .filter((m) => m.provider === spec.provider)
              .map((m) => (
                <option key={m.key} value={m.key}>
                  {m.modelId}
                </option>
              ))}
          </select>
        </label>
      </div>
      {profile && (
        <div className="provider-address">
          <Server />
          <span className="truncate" title={profile.url}>
            {profile.url}
          </span>
          <button disabled={a.busy} onClick={() => edit(profile)}>
            <Pencil />
            编辑服务
          </button>
        </div>
      )}
      <div className="spec">
        <span>{protocols[spec.api]}</span>
        <span>窗口 {spec.window.toLocaleString()}</span>
        <span>输出 {spec.output.toLocaleString()}</span>
        {spec.images && <span>支持图像</span>}
      </div>
    </>
  )
}
export function Probe({ a, spec }: { a: Agent; spec: Model }) {
  const [ms, result] = useState<number>()
  const [error, fail] = useState('')
  const [busy, setBusy] = useState(false)
  async function test() {
    setBusy(true)
    fail('')
    result(undefined)
    try {
      result((await a.request<{ ms: number }>('probe', { model: spec.key })).ms)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="probe">
      <button disabled={a.busy || !spec.ready || busy} onClick={test}>
        {busy ? <LoaderCircle className="spin" /> : <Cable />}
        {busy ? '测试中' : '测试连接'}
      </button>
      <span role="status" className={error ? 'failure' : ms !== undefined ? 'success' : ''}>
        {error ||
          (ms !== undefined ? (
            <>
              <Check />
              收到流式回复 · {ms} ms
            </>
          ) : (
            '发送一条简短测试消息，可能产生费用。'
          ))}
      </span>
    </div>
  )
}
export function ProviderEditor({ a, spec, pick, edit, initial }: Props & { initial: Profile }) {
  const [form, set] = useState(initial)
  const [key, write] = useState('')
  const [busy, loading] = useState(false)
  const [error, fail] = useState('')
  const [available, suggest] = useState<string[]>([])
  const existing = a.profiles.find((p) => p.id === form.id)
  const compat = form.api.startsWith('openai-')
  const local = compat && /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])([:/]|$)/i.test(form.url)
  const changed =
    existing &&
    (existing.url !== form.url ||
      existing.api !== form.api ||
      existing.anonymous !== form.anonymous)
  const patch = (part: Partial<Profile>) => {
    set({ ...form, ...part })
    fail('')
  }
  const update = (i: number, m: Partial<ModelConfig>) =>
    patch({ models: form.models.map((item, index) => (i === index ? { ...item, ...m } : item)) })
  async function discover() {
    loading(true)
    fail('')
    try {
      suggest(
        await a.request<string[]>('discover', {
          profile: { ...form, models: [] },
          value: key.trim(),
        }),
      )
    } catch (e) {
      fail((e as Error).message)
    } finally {
      loading(false)
    }
  }
  async function save(remove = false) {
    if (remove && !confirm('删除服务 “' + initial.name + '” 及其模型配置？已保存的对话会保留。'))
      return
    loading(true)
    fail('')
    const profiles = a.profiles.filter((p) => p.id !== form.id)
    if (!remove) profiles.push(form)
    try {
      const secret = remove || form.anonymous ? '' : key.trim()
      const catalog = await a.saveProfiles(profiles, secret ? form.id : undefined, secret)
      const candidates = catalog.filter((m) => m.profile === form.id)
      pick(
        candidates.find((m) => m.modelId === spec.modelId) ??
          candidates[0] ??
          catalog.find((m) => m.ready) ??
          catalog[0],
      )
      edit()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      loading(false)
    }
  }
  return (
    <form
      className="provider-editor"
      onSubmit={(e) => {
        e.preventDefault()
        void save()
      }}
    >
      <div className="provider-title">
        <h3>
          <button type="button" title="返回模型服务" onClick={() => edit()}>
            <ArrowLeft />
          </button>
          {existing ? '编辑服务' : '添加服务'}
        </h3>
        {existing && (
          <button
            type="button"
            disabled={busy || a.busy}
            className="failure"
            onClick={() => save(true)}
          >
            <Trash2 />
            删除服务
          </button>
        )}
      </div>
      <fieldset disabled={busy || a.busy}>
        <div className="provider-fields">
          <label>
            服务名称
            <input
              aria-label="服务名称"
              required
              autoFocus
              placeholder="例如 本地推理"
              maxLength={64}
              value={form.name}
              onChange={(e) => patch({ name: e.target.value })}
            />
          </label>
          <label>
            接口协议
            <select
              aria-label="接口协议"
              value={form.api}
              onChange={(e) => {
                patch({ api: e.target.value, anonymous: false })
                write('')
                suggest([])
              }}
            >
              {Object.entries(protocols).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
          </label>
        </div>
        <label>
          基础地址 · Base URL
          <input
            aria-label="基础地址"
            type="url"
            required
            value={form.url}
            placeholder={
              compat
                ? 'https://example.com/v1'
                : form.api === 'google-genai'
                  ? 'https://example.com/v1beta'
                  : 'https://example.com'
            }
            onChange={(e) => {
              patch({ url: e.target.value, anonymous: false })
              write('')
              suggest([])
            }}
          />
        </label>
        {local && (
          <label className="inline-option">
            <input
              type="checkbox"
              checked={form.anonymous}
              onChange={(e) => {
                patch({ anonymous: e.target.checked })
                write('')
              }}
            />
            本机服务无需密钥
          </label>
        )}
        {!form.anonymous && (
          <label>
            临时 API Key
            <input
              type="password"
              placeholder={
                existing && !changed && spec.temporary
                  ? '留空沿用当前密钥'
                  : '仅当前连接有效，可稍后设置'
              }
              autoComplete="off"
              maxLength={4096}
              value={key}
              onChange={(e) => write(e.target.value)}
            />
          </label>
        )}
        {changed && <p>更改地址或协议后需要为新服务单独设置密钥。</p>}
        <div className="provider-title">
          <b>模型 · {form.models.length}</b>
          {compat && (
            <button
              type="button"
              className="accent"
              disabled={!form.url || !form.name}
              onClick={discover}
            >
              获取模型列表
            </button>
          )}
        </div>
        {available.length > 0 && (
          <select
            aria-label="选择远程模型"
            value=""
            onChange={(e) => {
              const id = e.target.value
              if (!id) return
              patch({ models: [...form.models.filter((m) => m.id), blank(id)] })
            }}
          >
            <option value="">选择要添加的模型（{available.length}）</option>
            {available.map((id) => (
              <option key={id} disabled={form.models.some((m) => m.id === id)} value={id}>
                {id}
              </option>
            ))}
          </select>
        )}
        {form.models.map((m, i) => (
          <div key={i} className="model-config">
            <div className="model-fields">
              <label>
                模型 ID
                <input
                  aria-label={'模型 ID ' + (i + 1)}
                  required
                  placeholder="模型标识"
                  value={m.id}
                  onChange={(e) => update(i, { id: e.target.value })}
                />
              </label>
              <label>
                上下文窗口
                <input
                  type="number"
                  min={16384}
                  max={1048576}
                  required
                  value={m.window || ''}
                  onChange={(e) => update(i, { window: Number(e.target.value) })}
                />
              </label>
              <label>
                最大输出
                <input
                  type="number"
                  min={1}
                  max={m.window - 1}
                  required
                  value={m.output || ''}
                  onChange={(e) => update(i, { output: Number(e.target.value) })}
                />
              </label>
            </div>
            <div className="model-flags">
              <label className="inline-option">
                <input
                  type="checkbox"
                  checked={m.reasoning}
                  onChange={(e) => update(i, { reasoning: e.target.checked })}
                />
                支持推理
              </label>
              <label className="inline-option">
                <input
                  type="checkbox"
                  checked={m.images}
                  onChange={(e) => update(i, { images: e.target.checked })}
                />
                支持图像
              </label>
              <button
                type="button"
                title="移除模型"
                disabled={form.models.length === 1}
                onClick={() => patch({ models: form.models.filter((_, idx) => idx !== i) })}
              >
                <Trash2 />
              </button>
            </div>
          </div>
        ))}
        <button
          type="button"
          className="accent"
          onClick={() => patch({ models: [...form.models, blank()] })}
        >
          <Plus />
          添加模型
        </button>
      </fieldset>
      {error && (
        <p role="alert" className="failure">
          {error}
        </p>
      )}
      <div className="editor-actions">
        <small>服务配置保存在此浏览器的当前项目下，仅连接你信任的地址。</small>
        <button type="submit" className="primary" disabled={busy || a.busy}>
          {busy ? '处理中…' : '保存服务'}
        </button>
      </div>
    </form>
  )
}
