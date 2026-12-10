import { useEffect, useState } from "react";
import { BarChart3, BookOpen, FolderSearch, Network, Plug, RefreshCw, Search, Sparkles } from "lucide-react";
import { api } from "../api/client";
import type {
  DocChunkDTO,
  DocEntryDTO,
  DocSearchHitDTO,
  EvalReportDTO,
  EvalRunDTO,
  MCPServerDTO,
  RepoMapResponse,
  SessionStateDTO,
  SkillDetailDTO,
  SkillSummaryDTO,
  SubagentRoleSpecDTO,
} from "../types/api";

export function RepoMapPanel() {
  const [maxTokens, setMaxTokens] = useState(1500);
  const [data, setData] = useState<RepoMapResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async (budget: number) => {
    setLoading(true);
    try {
      setData(await api.getRepoMap(budget));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load(maxTokens);
  }, []);

  const topScore = data?.ranked_files[0]?.score ?? 1;

  return (
    <div className="panel-scroll">
      <div className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>Tree-sitter Personalized PageRank RepoMap</div>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <label className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              max_tokens: {maxTokens}
            </label>
            <input
              type="range"
              min={300}
              max={4000}
              step={100}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              style={{ flex: 1, maxWidth: 260 }}
            />
          </div>
        </div>
        <button className="btn btn-primary" disabled={loading} onClick={() => void load(maxTokens)}>
          <RefreshCw size={13} /> Rebuild
        </button>
      </div>

      {data && (
        <>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <span className="pill pill-cyan">indexed: {data.files_indexed} files</span>
            <span className="pill pill-emerald">included: {data.files_included} files</span>
            <span className="pill">estimated: ~{data.estimated_tokens} tokens</span>
          </div>

          <div className="card">
            <div className="section-label">Top Ranked Modules (Cross-File Reference PageRank)</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {data.ranked_files.slice(0, 12).map((item) => (
                <div key={item.path} style={{ display: "grid", gridTemplateColumns: "260px 1fr 90px", alignItems: "center", gap: 10 }}>
                  <span className="mono" style={{ fontSize: 12, overflow: "hidden", textOverflow: "ellipsis" }}>
                    {item.path}
                  </span>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.max(4, (item.score / Math.max(0.0001, topScore)) * 100)}%`,
                        background: "var(--accent-cyan)",
                      }}
                    />
                  </div>
                  <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)", textAlign: "right" }}>
                    {item.score.toFixed(4)} ({item.symbols})
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="section-label">Frozen Zone B Payload Preview</div>
            <pre className="pre-code" style={{ maxHeight: 420 }}>
              {data.text}
            </pre>
          </div>
        </>
      )}
    </div>
  );
}

export function DocsRagPanel() {
  const [docs, setDocs] = useState<DocEntryDTO[]>([]);
  const [indexPath, setIndexPath] = useState("docs");
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<DocSearchHitDTO[]>([]);
  const [expandedChunks, setExpandedChunks] = useState<DocChunkDTO[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refreshDocs = async () => {
    const res = await api.listDocs();
    setDocs(res.documents);
  };

  useEffect(() => {
    void refreshDocs();
  }, []);

  const handleIndex = async () => {
    setBusy(true);
    setStatusMsg(null);
    try {
      const res = await api.indexDocs(indexPath.trim() || ".");
      setDocs(res.documents);
      setStatusMsg(
        `Indexed ${res.indexed_files} file(s), skipped ${res.skipped_unchanged} unchanged (${res.total_chunks} chunks).`,
      );
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSearch = async () => {
    if (!query.trim()) return;
    setBusy(true);
    setExpandedChunks([]);
    try {
      const res = await api.searchDocs(query.trim());
      setHits(res.hits);
    } finally {
      setBusy(false);
    }
  };

  const openChunk = async (chunkId: string) => {
    const res = await api.readDocChunk(chunkId, 1);
    setExpandedChunks(res.chunks);
  };

  return (
    <div className="panel-scroll">
      <div className="card">
        <div style={{ fontWeight: 600, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
          <BookOpen size={15} color="var(--accent-cyan)" /> Technical-Manual Hybrid RAG (SQLite FTS5 BM25 + RRF)
        </div>
        <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
          <input
            className="input"
            value={indexPath}
            onChange={(e) => setIndexPath(e.target.value)}
            placeholder="Relative path to index (e.g. docs or manuals)"
            style={{ maxWidth: 280 }}
          />
          <button className="btn" disabled={busy} onClick={() => void handleIndex()}>
            <FolderSearch size={13} /> Index Path
          </button>
        </div>
        {statusMsg && <div style={{ fontSize: 12, color: "var(--accent-emerald)" }}>{statusMsg}</div>}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
          {docs.length === 0 ? (
            <span style={{ color: "var(--text-muted)", fontSize: 12 }}>
              No documents indexed yet. Click "Index Path" on <code>docs</code> to index project docs.
            </span>
          ) : (
            docs.map((d) => (
              <span key={d.path} className="pill">
                {d.path} ({d.chunks})
              </span>
            ))
          )}
        </div>
      </div>

      <div className="card">
        <div style={{ display: "flex", gap: 8 }}>
          <input
            className="input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && void handleSearch()}
            placeholder="Search register identifiers (TIM2_CR1), CJK queries (低功耗唤醒), or docs concepts (Prompt Cache)..."
          />
          <button className="btn btn-primary" disabled={busy || !query.trim()} onClick={() => void handleSearch()}>
            <Search size={13} /> Search
          </button>
        </div>
      </div>

      {hits.map((h) => (
        <div key={h.chunk_id} className="card" style={{ cursor: "pointer" }} onClick={() => void openChunk(h.chunk_id)}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 5 }}>
            <strong style={{ color: "var(--accent-cyan)", fontSize: 12.5 }}>{h.heading_path}</strong>
            <div style={{ display: "flex", gap: 6 }}>
              {h.bm25_rank !== null && <span className="pill pill-emerald">bm25 #{h.bm25_rank}</span>}
              {h.vector_rank !== null && <span className="pill pill-cyan">vec #{h.vector_rank}</span>}
              <span className="pill">rrf {h.score.toFixed(4)}</span>
            </div>
          </div>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{h.snippet}</div>
        </div>
      ))}

      {expandedChunks.length > 0 && (
        <div className="card" style={{ borderColor: "var(--accent-cyan)" }}>
          <div className="section-label">Expanded Context Window (chunk + neighbors)</div>
          {expandedChunks.map((c) => (
            <div key={c.chunk_id} style={{ marginBottom: 10 }}>
              <div className="mono" style={{ fontSize: 11.5, color: "var(--accent-cyan)" }}>
                [{c.chunk_id}] {c.heading_path} (~{c.token_estimate} tok)
              </div>
              <pre className="pre-code">{c.content}</pre>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function SkillsPanel() {
  const [skills, setSkills] = useState<SkillSummaryDTO[]>([]);
  const [catalog, setCatalog] = useState("");
  const [selected, setSelected] = useState<SkillDetailDTO | null>(null);
  const [resourceView, setResourceView] = useState<{ path: string; content: string } | null>(null);

  useEffect(() => {
    void api.listSkills().then((res) => {
      setSkills(res.skills);
      setCatalog(res.catalog_preview);
    });
  }, []);

  const loadL2 = async (name: string) => {
    setResourceView(null);
    setSelected(await api.getSkill(name));
  };

  const loadL3 = async (name: string, relPath: string) => {
    const res = await api.getSkillResource(name, relPath);
    setResourceView({ path: res.path, content: res.content });
  };

  return (
    <div className="panel-scroll">
      <div className="card">
        <div style={{ fontWeight: 600, marginBottom: 4, display: "flex", alignItems: "center", gap: 6 }}>
          <Sparkles size={15} color="var(--accent-amber)" /> Three-Level Progressive Skill Loader
        </div>
        <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
          Discovering <code>.stratum/skills/*/SKILL.md</code> (project overrides user). Level 1 metadata is frozen in
          Zone B; Level 2 instructions and Level 3 resources load lazily into Zone C.
        </div>
      </div>

      {skills.length === 0 ? (
        <div className="card" style={{ color: "var(--text-muted)" }}>
          No skills discovered yet. Create <code>.stratum/skills/&lt;name&gt;/SKILL.md</code> with YAML frontmatter (
          <code>name</code> &amp; <code>description</code>) to enable progressive loading.
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1.4fr", gap: 12 }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="section-label">Level 1 Catalog ({skills.length})</div>
            {skills.map((s) => (
              <div
                key={s.name}
                className="card"
                style={{
                  cursor: "pointer",
                  borderColor: selected?.name === s.name ? "var(--accent-cyan)" : undefined,
                }}
                onClick={() => void loadL2(s.name)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                  <strong className="mono">{s.name}</strong>
                  <span className="pill pill-cyan">{s.scope}</span>
                </div>
                <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>{s.description}</div>
              </div>
            ))}
          </div>

          <div className="card">
            <div className="section-label">Level 2 Instructions &amp; Level 3 Resources</div>
            {!selected ? (
              <div style={{ color: "var(--text-muted)" }}>Click a skill on the left to load Level 2 body.</div>
            ) : (
              <>
                <pre className="pre-code" style={{ maxHeight: 280 }}>
                  {selected.instructions}
                </pre>
                {selected.resources.length > 0 && (
                  <div style={{ marginTop: 10 }}>
                    <div className="section-label">Bundled L3 Resources</div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {selected.resources.map((r) => (
                        <button key={r} className="btn btn-xs" onClick={() => void loadL3(selected.name, r)}>
                          {r}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {resourceView && (
                  <div style={{ marginTop: 10 }}>
                    <div className="mono" style={{ fontSize: 11.5, color: "var(--accent-amber)" }}>
                      {resourceView.path}
                    </div>
                    <pre className="pre-code">{resourceView.content}</pre>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}

      {catalog && (
        <div className="card">
          <div className="section-label">Frozen Zone B Catalog Preview</div>
          <pre className="pre-code">{catalog}</pre>
        </div>
      )}
    </div>
  );
}

export function EvalsPanel() {
  const [report, setReport] = useState<EvalReportDTO | null>(null);

  useEffect(() => {
    void api.getLatestEvals().then(setReport);
  }, []);

  if (!report) {
    return <div className="panel-scroll">Loading ablation report...</div>;
  }

  if (!report.available || report.runs.length === 0) {
    return (
      <div className="panel-scroll">
        <div className="card">
          No ablation report found at <code>evals/results/latest.json</code>. Run{" "}
          <code>python -m evals.runner --simulate</code> to generate one.
        </div>
      </div>
    );
  }

  const grouped = new Map<string, EvalRunDTO[]>();
  for (const run of report.runs) {
    const arr = grouped.get(run.config_name) ?? [];
    arr.push(run);
    grouped.set(run.config_name, arr);
  }

  const summaries = Array.from(grouped.entries()).map(([cfg, rows]) => {
    const n = rows.length;
    const passRate = (rows.filter((r) => r.passed).length / n) * 100;
    const avgTurns = rows.reduce((s, r) => s + r.turns, 0) / n;
    const avgPrompt = rows.reduce((s, r) => s + r.total_prompt_tokens, 0) / n;
    const avgCost = rows.reduce((s, r) => s + r.total_cost_usd, 0) / n;
    const avgTime = rows.reduce((s, r) => s + r.duration_sec, 0) / n;
    const missed = rows.reduce((s, r) => s + r.missed_tokens, 0);
    return { cfg, n, passRate, avgTurns, avgPrompt, avgCost, avgTime, missed };
  });

  return (
    <div className="panel-scroll">
      <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
            <BarChart3 size={15} color="var(--accent-emerald)" /> Ablation Evaluation Benchmark
          </div>
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            Mode: <span className="mono">{report.mode}</span> · Model: <span className="mono">{report.model}</span> ·
            Runs: {report.runs.length}
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12 }}>
        {summaries.map((s) => (
          <div key={s.cfg} className="card">
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <strong className="mono" style={{ color: "var(--accent-cyan)" }}>
                {s.cfg}
              </strong>
              <span className="pill pill-emerald">{s.passRate.toFixed(0)}% Pass</span>
            </div>
            <div className="metric-grid">
              <div className="metric-box">
                <div className="metric-val">{s.avgTurns.toFixed(1)}</div>
                <div className="metric-lbl">Avg Turns</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">{Math.round(s.avgPrompt).toLocaleString()}</div>
                <div className="metric-lbl">Avg Prompt Tok</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">${s.avgCost.toFixed(5)}</div>
                <div className="metric-lbl">Avg Cost</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">{s.avgTime.toFixed(1)}s</div>
                <div className="metric-lbl">Avg Latency</div>
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <div className="section-label">Per-Task Runs</div>
        <table className="data-table">
          <thead>
            <tr>
              <th>Task</th>
              <th>Config</th>
              <th>Status</th>
              <th>Turns</th>
              <th>Prompt Tok</th>
              <th>Cache Hit</th>
              <th>Cost</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            {report.runs.map((r, i) => (
              <tr key={`${r.task_id}-${r.config_name}-${i}`}>
                <td className="mono">{r.task_id}</td>
                <td className="mono">{r.config_name}</td>
                <td>
                  <span className={`pill ${r.passed ? "pill-emerald" : "pill-rose"}`}>
                    {r.passed ? "PASS" : "FAIL"}
                  </span>
                </td>
                <td className="mono">{r.turns}</td>
                <td className="mono">{r.total_prompt_tokens.toLocaleString()}</td>
                <td className="mono">{(r.cache_hit_rate * 100).toFixed(1)}%</td>
                <td className="mono">${r.total_cost_usd.toFixed(5)}</td>
                <td className="mono">{r.duration_sec.toFixed(1)}s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ==================== MULTI-AGENT ORCHESTRATOR PANEL ==================== */
export function MultiAgentPanel({ session }: { session: SessionStateDTO | null }) {
  const [roles, setRoles] = useState<SubagentRoleSpecDTO[]>([]);

  useEffect(() => {
    void api.getMultiAgentRoles().then((r) => setRoles(r.roles));
  }, []);

  const runs = session?.subagents ?? [];
  const totals = session?.subagent_totals ?? { runs: 0, total_tokens: 0, total_cost_usd: 0, total_tool_calls: 0 };

  return (
    <div className="panel-scroll">
      <div className="card">
        <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
          <Network size={15} color="var(--accent-cyan)" /> Multi-Agent Orchestrator (Context-Isolated Subagents)
        </div>
        <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 10 }}>
          Subagents run in ephemeral sessions so exploratory tool noise never invalidates the Coordinator&apos;s Zone A/B
          Prompt Cache. Read-only roles fan out concurrently; mutating <span className="mono">coder</span> runs serialize
          writes and anchor checkpoints to the parent session leaf for atomic rollback.
        </div>
        <div className="metric-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}>
          <div className="metric-box">
            <div className="metric-val">{totals.runs}</div>
            <div className="metric-lbl">Subagent Runs</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{totals.total_tool_calls}</div>
            <div className="metric-lbl">Isolated Tool Calls</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{totals.total_tokens.toLocaleString()}</div>
            <div className="metric-lbl">Subagent Tokens</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">${totals.total_cost_usd.toFixed(5)}</div>
            <div className="metric-lbl">Subagent Cost</div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="section-label">Least-Privilege Role Contracts</div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 10 }}>
          {roles.map((r) => (
            <div key={r.role} className="metric-box" style={{ textAlign: "left" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                <strong className="mono" style={{ color: "var(--accent-cyan)" }}>
                  {r.role}
                </strong>
                <span className={`pill ${r.can_mutate_workspace ? "pill-amber" : "pill-emerald"}`}>
                  {r.can_mutate_workspace ? "write-locked" : "read-only"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 8 }}>{r.description}</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {r.allowed_tools.map((t) => (
                  <span key={t} className="pill">
                    {t}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="section-label">Session Subagent Run History ({runs.length})</div>
        {runs.length === 0 ? (
          <div style={{ color: "var(--text-muted)", fontSize: 12.5 }}>
            No subagents executed in this session yet. Try clicking <strong>Run Parallel Multi-Agent Audit</strong> in
            Agent Chat, or prompt the Coordinator to delegate a task.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {runs.map((run) => (
              <div key={run.run_id} className="metric-box" style={{ textAlign: "left" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span className="pill pill-cyan">{run.role}</span>
                    <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      {run.run_id}
                    </span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                      {run.turns}t · {run.tool_calls} tools · {run.total_tokens.toLocaleString()} tok · {run.duration_ms}ms
                    </span>
                    <span className={`pill ${run.status === "completed" ? "pill-emerald" : "pill-rose"}`}>
                      {run.status}
                    </span>
                  </div>
                </div>
                <div style={{ fontSize: 12.5, fontWeight: 500, marginBottom: 6 }}>{run.task}</div>
                <pre className="pre-code" style={{ maxHeight: 200 }}>
                  {run.summary}
                </pre>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/* ==================== MCP SERVERS PANEL ==================== */
export function MCPPanel() {
  const [servers, setServers] = useState<MCPServerDTO[]>([]);
  const [name, setName] = useState("custom");
  const [transport, setTransport] = useState<"stdio" | "http">("stdio");
  const [command, setCommand] = useState("python");
  const [argsText, setArgsText] = useState("-m stratum.mcp.demo_server");
  const [url, setUrl] = useState("http://127.0.0.1:8081/mcp");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [testArgs, setTestArgs] = useState('{"expression": "(12 + 8) * 3"}');
  const [testResult, setTestResult] = useState<string | null>(null);

  const load = async () => {
    const res = await api.listMCPServers();
    setServers(res.servers);
  };

  useEffect(() => {
    void load();
  }, []);

  const connectDemo = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.connectMCPServer({ name: "demo", use_demo: true });
      setServers(res.servers);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const connectCustom = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.connectMCPServer({
        name: name.trim() || "custom",
        transport,
        command: transport === "stdio" ? command.trim() : undefined,
        args: transport === "stdio" ? argsText.trim().split(/\s+/).filter(Boolean) : [],
        url: transport === "http" ? url.trim() : undefined,
      });
      setServers(res.servers);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const invokeTool = async (serverName: string, toolName: string) => {
    setErr(null);
    try {
      const parsed = JSON.parse(testArgs || "{}") as Record<string, unknown>;
      const res = await api.callMCPTool(serverName, toolName, parsed);
      setTestResult(`${serverName}/${toolName} [${res.is_error ? "ERR" : "OK"}]:\n${res.text}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="panel-scroll">
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
          <div>
            <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
              <Plug size={15} color="var(--accent-cyan)" /> Model Context Protocol (MCP) Servers
            </div>
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              JSON-RPC 2.0 over <span className="mono">stdio</span> and Streamable <span className="mono">HTTP</span>.
              Discovered tools are namespaced as <span className="mono">mcp__&lt;server&gt;__&lt;tool&gt;</span> and
              auto-synced into active Agent sessions.
            </div>
          </div>
          <button className="btn btn-primary btn-xs" disabled={busy} onClick={() => void connectDemo()}>
            Connect Built-in Demo MCP (stdio)
          </button>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <input className="input mono" style={{ width: 110 }} value={name} onChange={(e) => setName(e.target.value)} placeholder="name" />
          <select
            className="select mono"
            style={{ width: 100 }}
            value={transport}
            onChange={(e) => setTransport(e.target.value as "stdio" | "http")}
          >
            <option value="stdio">stdio</option>
            <option value="http">http</option>
          </select>
          {transport === "stdio" ? (
            <>
              <input className="input mono" style={{ width: 130 }} value={command} onChange={(e) => setCommand(e.target.value)} placeholder="command" />
              <input className="input mono" style={{ flex: 1, minWidth: 180 }} value={argsText} onChange={(e) => setArgsText(e.target.value)} placeholder="args" />
            </>
          ) : (
            <input className="input mono" style={{ flex: 1, minWidth: 240 }} value={url} onChange={(e) => setUrl(e.target.value)} placeholder="http://127.0.0.1:8081/mcp" />
          )}
          <button className="btn btn-xs" disabled={busy} onClick={() => void connectCustom()}>
            Connect
          </button>
        </div>
        {err && <div style={{ color: "var(--accent-rose)", fontSize: 12, marginTop: 8 }}>{err}</div>}
      </div>

      <div className="card">
        <div className="section-label">Connected MCP Servers ({servers.length})</div>
        {servers.length === 0 ? (
          <div style={{ color: "var(--text-muted)", fontSize: 12.5 }}>
            No MCP servers connected. Click <strong>Connect Built-in Demo MCP (stdio)</strong> to spawn a live JSON-RPC
            2.0 stdio server, or configure <span className="mono">.stratum/mcp.json</span>.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {servers.map((srv) => (
              <div key={srv.name} className="metric-box" style={{ textAlign: "left" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <strong className="mono" style={{ color: "var(--accent-cyan)" }}>{srv.name}</strong>
                    <span className="pill">{srv.transport}</span>
                    <span className="pill pill-emerald">{srv.tools.length} tools</span>
                  </div>
                  <button
                    className="btn btn-danger btn-xs"
                    onClick={() => void api.disconnectMCPServer(srv.name).then((r) => setServers(r.servers))}
                  >
                    Disconnect
                  </button>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {srv.tools.map((t) => (
                    <div
                      key={t.namespaced_name}
                      style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, paddingTop: 4, borderTop: "1px solid var(--border-subtle)" }}
                    >
                      <div>
                        <div className="mono" style={{ fontSize: 12, color: "var(--text-primary)" }}>{t.namespaced_name}</div>
                        <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>{t.description}</div>
                      </div>
                      <button className="btn btn-xs" onClick={() => void invokeTool(srv.name, t.name)}>
                        Test Call
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <div className="section-label">Direct MCP Tool Call Payload (JSON)</div>
        <input className="input mono" value={testArgs} onChange={(e) => setTestArgs(e.target.value)} />
        {testResult && <pre className="pre-code" style={{ marginTop: 8 }}>{testResult}</pre>}
      </div>
    </div>
  );
}
