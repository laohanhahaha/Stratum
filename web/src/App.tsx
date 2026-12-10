import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  BookOpen,
  GitBranch,
  Layers,
  Map as MapIcon,
  MessageSquare,
  Network,
  Plug,
  Plus,
  Sparkles,
} from "lucide-react";
import { api, streamPrompt } from "./api/client";
import { ChatPanel, type LiveSubagentItem, type LiveToolItem } from "./components/ChatPanel";
import { DocsRagPanel, EvalsPanel, MCPPanel, MultiAgentPanel, RepoMapPanel, SkillsPanel } from "./components/Inspectors";
import { SessionTreePanel } from "./components/SessionTreePanel";
import { TelemetryRail } from "./components/TelemetryRail";
import type {
  HealthResponse,
  PendingApproval,
  SSEEvent,
  SessionStateDTO,
  SessionSummaryDTO,
} from "./types/api";

type ActiveTab = "chat" | "agents" | "mcp" | "tree" | "repomap" | "docs" | "skills" | "evals";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [sessions, setSessions] = useState<SessionSummaryDTO[]>([]);
  const [activeSession, setActiveSession] = useState<SessionStateDTO | null>(null);
  const [selectedModel, setSelectedModel] = useState("faux/demo-coder");
  const [apiKey, setApiKey] = useState("");
  const [injectRepoMap, setInjectRepoMap] = useState(true);
  const [sandboxMode, setSandboxMode] = useState<"local" | "auto" | "docker">("local");
  const [tab, setTab] = useState<ActiveTab>("chat");

  const [running, setRunning] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [streamingThinking, setStreamingThinking] = useState("");
  const [liveTools, setLiveTools] = useState<LiveToolItem[]>([]);
  const [liveSubagents, setLiveSubagents] = useState<LiveSubagentItem[]>([]);
  const [pendingApproval, setPendingApproval] = useState<PendingApproval | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const abortCtrlRef = useRef<AbortController | null>(null);

  const refreshSessions = useCallback(async () => {
    const list = await api.listSessions();
    setSessions(list.sessions);
  }, []);

  const createNewSession = useCallback(
    async (model = selectedModel) => {
      const created = await api.createSession({
        model,
        api_key: apiKey.trim() || undefined,
        inject_repo_map: injectRepoMap,
        sandbox_mode: sandboxMode,
      });
      setActiveSession(created);
      setErrorBanner(null);
      await refreshSessions();
      return created;
    },
    [apiKey, injectRepoMap, refreshSessions, sandboxMode, selectedModel],
  );

  useEffect(() => {
    void (async () => {
      try {
        const h = await api.health();
        setHealth(h);
        const list = await api.listSessions();
        setSessions(list.sessions);
        if (list.sessions.length > 0) {
          setActiveSession(await api.getSession(list.sessions[0].id));
        } else {
          const created = await api.createSession({
            model: "faux/demo-coder",
            inject_repo_map: true,
          });
          setActiveSession(created);
          await refreshSessions();
        }
      } catch (err) {
        setErrorBanner(
          `Backend not reachable (${err instanceof Error ? err.message : String(err)}). Start server with: stratum-web --cwd .`,
        );
      }
    })();
  }, [refreshSessions]);

  const handleSend = async (prompt: string) => {
    let target = activeSession;
    if (!target) {
      target = await createNewSession();
    }
    setRunning(true);
    setStreamingText("");
    setStreamingThinking("");
    setLiveTools([]);
    setLiveSubagents([]);
    setPendingApproval(null);
    setErrorBanner(null);

    // Optimistically show user message in feed
    setActiveSession((prev) =>
      prev
        ? {
            ...prev,
            messages: [...prev.messages, { role: "user", text: prompt, timestamp: Date.now() }],
          }
        : prev,
    );

    const ctrl = new AbortController();
    abortCtrlRef.current = ctrl;

    const handleEvent = (ev: SSEEvent) => {
      switch (ev.type) {
        case "text_delta":
          setStreamingText((prev) => prev + ev.delta);
          break;
        case "thinking_delta":
          setStreamingThinking((prev) => prev + ev.delta);
          break;
        case "tool_start":
          setLiveTools((prev) => [
            ...prev,
            { id: ev.id, name: ev.name, arguments: ev.arguments, status: "running" },
          ]);
          break;
        case "tool_end":
          setLiveTools((prev) =>
            prev.map((t) =>
              t.id === ev.id
                ? { ...t, status: ev.is_error ? "error" : "ok", output: ev.output }
                : t,
            ),
          );
          break;
        case "subagent_start":
          setLiveSubagents((prev) => [
            ...prev,
            { run_id: ev.run_id, role: ev.role, task: ev.task, status: "running" },
          ]);
          break;
        case "subagent_tool":
          setLiveSubagents((prev) =>
            prev.map((s) =>
              s.run_id === ev.run_id ? { ...s, lastTool: `${ev.tool_name} (${ev.status})` } : s,
            ),
          );
          break;
        case "subagent_end":
          setLiveSubagents((prev) =>
            prev.map((s) =>
              s.run_id === ev.run_id
                ? {
                    ...s,
                    status: ev.status,
                    turns: ev.turns,
                    total_tokens: ev.total_tokens,
                    duration_ms: ev.duration_ms,
                  }
                : s,
            ),
          );
          break;
        case "approval_required":
          setPendingApproval({
            approval_id: ev.approval_id,
            tool_name: ev.tool_name,
            arguments: ev.arguments,
            reason: ev.reason,
          });
          break;
        case "budget_exceeded":
          setErrorBanner(`Budget guard stopped execution (${ev.reason}): ${ev.detail}`);
          break;
        case "error":
          setErrorBanner(ev.message);
          break;
        case "state_update":
          setActiveSession(ev.state);
          setStreamingText("");
          setStreamingThinking("");
          setLiveTools([]);
          setLiveSubagents([]);
          break;
        case "done":
          setActiveSession(ev.state);
          setStreamingText("");
          setStreamingThinking("");
          setLiveTools([]);
          setLiveSubagents([]);
          setPendingApproval(null);
          break;
        default:
          break;
      }
    };

    try {
      await streamPrompt(
        target.id,
        {
          prompt,
          model: selectedModel,
          api_key: apiKey.trim() || undefined,
        },
        handleEvent,
        ctrl.signal,
      );
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setRunning(false);
      abortCtrlRef.current = null;
      await refreshSessions();
    }
  };

  const handleAbort = async () => {
    if (!activeSession) return;
    abortCtrlRef.current?.abort();
    await api.abortSession(activeSession.id);
    setRunning(false);
    setPendingApproval(null);
  };

  const handleApprove = async (approvalId: string, approved: boolean) => {
    if (!activeSession) return;
    setPendingApproval(null);
    await api.approveTool(activeSession.id, approvalId, approved);
  };

  const handleCompact = async () => {
    if (!activeSession || running) return;
    const res = await api.compactSession(activeSession.id);
    setActiveSession(res.state);
  };

  const handleSetMode = async (mode: "plan" | "build") => {
    if (!activeSession || running) return;
    const res = await api.setSessionMode(activeSession.id, mode);
    setActiveSession(res.state);
  };

  const handleSwitchBranch = async (targetId: string, summarize: boolean) => {
    if (!activeSession || running) return;
    const res = await api.switchBranch(activeSession.id, targetId, summarize);
    setActiveSession(res.state);
    setTab("chat");
  };

  const handleRollback = async (targetId: string) => {
    if (!activeSession || running) return;
    const res = await api.rollbackSession(activeSession.id, targetId);
    setActiveSession(res.state);
    setErrorBanner(
      `Rolled back to ${targetId}: restored ${res.restored_files.length} file(s), deleted ${res.deleted_files.length} file(s).`,
    );
  };

  return (
    <div className="workbench">
      {/* Left Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <Layers size={18} color="var(--accent-cyan)" />
          <span>STRATUM</span>
          <span className="brand-badge">v0.1</span>
        </div>

        <nav className="nav-tabs">
          <button className={`nav-btn ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>
            <MessageSquare size={15} /> Agent Chat
          </button>
          <button
            className={`nav-btn ${tab === "agents" ? "active" : ""}`}
            style={{ justifyContent: "space-between" }}
            onClick={() => setTab("agents")}
          >
            <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Network size={15} /> Multi-Agent
            </span>
            {(activeSession?.subagents?.length ?? 0) > 0 && (
              <span className="pill pill-cyan">{activeSession?.subagents.length}</span>
            )}
          </button>
          <button className={`nav-btn ${tab === "tree" ? "active" : ""}`} onClick={() => setTab("tree")}>
            <GitBranch size={15} /> Session Tree &amp; Rollback
          </button>
          <button className={`nav-btn ${tab === "repomap" ? "active" : ""}`} onClick={() => setTab("repomap")}>
            <MapIcon size={15} /> RepoMap (AST)
          </button>
          <button className={`nav-btn ${tab === "docs" ? "active" : ""}`} onClick={() => setTab("docs")}>
            <BookOpen size={15} /> Hybrid RAG Docs
          </button>
          <button className={`nav-btn ${tab === "skills" ? "active" : ""}`} onClick={() => setTab("skills")}>
            <Sparkles size={15} /> Progressive Skills
          </button>
          <button className={`nav-btn ${tab === "mcp" ? "active" : ""}`} onClick={() => setTab("mcp")}>
            <Plug size={15} /> MCP Servers
          </button>
          <button className={`nav-btn ${tab === "evals" ? "active" : ""}`} onClick={() => setTab("evals")}>
            <BarChart3 size={15} /> Ablation Evals
          </button>
        </nav>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div className="section-label" style={{ marginBottom: 0 }}>
            Model &amp; Context Config
          </div>
          <select
            className="select mono"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            style={{ fontSize: 12 }}
          >
            {(health?.models ?? [{ key: "faux/demo-coder", api: "faux", context_window: 128000, demo: true }]).map(
              (m) => (
                <option key={m.key} value={m.key}>
                  {m.key} {m.demo ? "(demo)" : ""}
                </option>
              ),
            )}
          </select>
          <input
            className="input mono"
            type="password"
            placeholder="API Key (optional if env set)"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            style={{ fontSize: 12 }}
          />
          <select
            className="select mono"
            value={sandboxMode}
            onChange={(e) => setSandboxMode(e.target.value as "local" | "auto" | "docker")}
            style={{ fontSize: 12 }}
            title="Shell execution sandbox for new sessions"
          >
            <option value="local">sandbox: local (env-sanitized)</option>
            <option value="auto">sandbox: auto ({health?.docker_available ? "docker" : "local fallback"})</option>
            <option value="docker" disabled={!health?.docker_available}>
              sandbox: docker (OS isolated){health?.docker_available ? "" : " [offline]"}
            </option>
          </select>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-secondary)" }}>
            <input
              type="checkbox"
              checked={injectRepoMap}
              onChange={(e) => setInjectRepoMap(e.target.checked)}
            />
            Freeze RepoMap in Zone B
          </label>
        </div>

        <div style={{ flex: 1, display: "flex", flexDirection: "column", minHeight: 0 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
            <div className="section-label" style={{ marginBottom: 0 }}>
              Sessions ({sessions.length})
            </div>
            <button className="btn btn-xs" onClick={() => void createNewSession()} disabled={running}>
              <Plus size={12} /> New
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 4, overflowY: "auto" }}>
            {sessions.map((s) => (
              <button
                key={s.id}
                className={`nav-btn ${activeSession?.id === s.id ? "active" : ""}`}
                style={{ justifyContent: "space-between", fontSize: 12 }}
                onClick={async () => {
                  setActiveSession(await api.getSession(s.id));
                  setTab("chat");
                }}
              >
                <span className="mono">{s.id}</span>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {s.entry_count}e
                </span>
              </button>
            ))}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        <header className="topbar">
          <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
            <span className="pill pill-cyan">{activeSession?.model ?? selectedModel}</span>
            <span
              className="mono"
              style={{ fontSize: 12, color: "var(--text-secondary)", overflow: "hidden", textOverflow: "ellipsis" }}
            >
              {health?.cwd ?? "connecting..."}
            </span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {activeSession && (
              <button
                className="btn btn-xs"
                disabled={running}
                onClick={() => void handleSetMode(activeSession.plan_mode ? "build" : "plan")}
                title="Toggle read-only Plan Mode gate vs Build Mode"
              >
                mode: {activeSession.plan_mode ? "PLAN (read-only)" : "BUILD"}
              </button>
            )}
            {activeSession?.sandbox && (
              <span className={`pill ${activeSession.sandbox.isolated ? "pill-emerald" : "pill-amber"}`}>
                sandbox: {activeSession.sandbox.backend}
                {activeSession.sandbox.isolated ? " (OS)" : " (L1)"}
              </span>
            )}
            <span className={`pill ${health ? "pill-emerald" : "pill-rose"}`}>
              {health ? "API Connected" : "Offline"}
            </span>
          </div>
        </header>

        {tab === "chat" && (
          <ChatPanel
            messages={activeSession?.messages ?? []}
            streamingText={streamingText}
            streamingThinking={streamingThinking}
            liveTools={liveTools}
            liveSubagents={liveSubagents}
            pendingApproval={pendingApproval}
            running={running}
            errorBanner={errorBanner}
            onSend={(p) => void handleSend(p)}
            onAbort={() => void handleAbort()}
            onApprove={(id, ok) => void handleApprove(id, ok)}
          />
        )}
        {tab === "agents" && <MultiAgentPanel session={activeSession} />}
        {tab === "tree" && (
          <SessionTreePanel
            session={activeSession}
            busy={running}
            onSwitchBranch={(id, sum) => void handleSwitchBranch(id, sum)}
            onRollback={(id) => void handleRollback(id)}
          />
        )}
        {tab === "repomap" && <RepoMapPanel />}
        {tab === "docs" && <DocsRagPanel />}
        {tab === "skills" && <SkillsPanel />}
        {tab === "mcp" && <MCPPanel />}
        {tab === "evals" && <EvalsPanel />}
      </main>

      {/* Right Telemetry Rail */}
      <TelemetryRail
        session={activeSession}
        onCompact={() => void handleCompact()}
        onSetMode={(m) => void handleSetMode(m)}
        busy={running}
      />
    </div>
  );
}
