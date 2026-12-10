import { useEffect, useRef, useState } from "react";
import { AlertTriangle, Check, ChevronDown, ChevronRight, Network, Send, ShieldAlert, Square, Terminal, X } from "lucide-react";
import type { PendingApproval, SessionMessageDTO } from "../types/api";

export interface LiveToolItem {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  status: "running" | "ok" | "error";
  output?: string;
}

export interface LiveSubagentItem {
  run_id: string;
  role: "explorer" | "reviewer" | "coder";
  task: string;
  status: "running" | "completed" | "error" | "budget_exceeded" | "cancelled";
  lastTool?: string;
  turns?: number;
  total_tokens?: number;
  duration_ms?: number;
}

interface ChatPanelProps {
  messages: SessionMessageDTO[];
  streamingText: string;
  streamingThinking: string;
  liveTools: LiveToolItem[];
  liveSubagents: LiveSubagentItem[];
  pendingApproval: PendingApproval | null;
  running: boolean;
  errorBanner: string | null;
  onSend: (prompt: string) => void;
  onAbort: () => void;
  onApprove: (approvalId: string, approved: boolean) => void;
}

function ToolCard({
  name,
  argsText,
  output,
  isError,
  statusLabel,
}: {
  name: string;
  argsText?: string;
  output: string;
  isError: boolean;
  statusLabel: string;
}) {
  const [expanded, setExpanded] = useState(isError || output.length < 320);
  const hasDiagnostics = output.includes("<diagnostics>");

  return (
    <div className={`msg-bubble msg-tool ${isError ? "error" : ""}`}>
      <div
        style={{ display: "flex", alignItems: "center", justifyContent: "space-between", cursor: "pointer", gap: 8 }}
        onClick={() => setExpanded((v) => !v)}
      >
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          <Terminal size={13} color="var(--accent-cyan)" />
          <strong style={{ color: "var(--accent-cyan)" }}>{name}</strong>
          {argsText && (
            <span style={{ color: "var(--text-muted)", overflow: "hidden", textOverflow: "ellipsis", maxWidth: 460 }}>
              {argsText}
            </span>
          )}
        </span>
        <span style={{ display: "flex", gap: 6 }}>
          {hasDiagnostics && <span className="pill pill-amber">diagnostics</span>}
          <span className={`pill ${isError ? "pill-rose" : statusLabel === "running" ? "pill-amber" : "pill-emerald"}`}>
            {statusLabel}
          </span>
        </span>
      </div>
      {expanded && output && <pre className="pre-code">{output}</pre>}
    </div>
  );
}

export function ChatPanel({
  messages,
  streamingText,
  streamingThinking,
  liveTools,
  liveSubagents,
  pendingApproval,
  running,
  errorBanner,
  onSend,
  onAbort,
  onApprove,
}: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingText, liveTools.length, liveSubagents.length, pendingApproval]);

  const submit = () => {
    const trimmed = draft.trim();
    if (!trimmed || running) return;
    setDraft("");
    onSend(trimmed);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div className="chat-scroll">
        {messages.length === 0 && !running && (
          <div className="card" style={{ maxWidth: 680, margin: "24px auto", padding: 18 }}>
            <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 6 }}>Stratum Agent Workbench</div>
            <div style={{ color: "var(--text-secondary)", marginBottom: 12 }}>
              Try the zero-key <span className="mono">faux/demo-coder</span> mode immediately, or select{" "}
              <span className="mono">deepseek/deepseek-chat</span>, <span className="mono">openai/gpt-4.1</span>,{" "}
              <span className="mono">anthropic/claude-sonnet-4-5</span>, or{" "}
              <span className="mono">google/gemini-2.5-pro</span> in the sidebar.
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button className="btn btn-xs" onClick={() => onSend("Draft a step-by-step plan before making changes.")}>
                Draft Plan (Plan Mode)
              </button>
              <button className="btn btn-xs" onClick={() => onSend("Inspect this repository with repo_map and summarize its layers.")}>
                Inspect repo with RepoMap
              </button>
              <button className="btn btn-xs" onClick={() => onSend("Run a parallel multi-agent audit of this repository using explorer and reviewer.")}>
                Run Parallel Multi-Agent Audit
              </button>
              <button className="btn btn-xs" onClick={() => onSend("Run a guarded git commit to test HITL approval.")}>
                Test HITL Approval Card
              </button>
            </div>
          </div>
        )}

        {messages.map((msg, idx) => {
          if (msg.role === "user") {
            return (
              <div key={idx} className="msg-bubble msg-user">
                <div className="section-label" style={{ marginBottom: 3, color: "#a5b4fc" }}>
                  User
                </div>
                <div style={{ whiteSpace: "pre-wrap" }}>{msg.text}</div>
              </div>
            );
          }

          if (msg.role === "assistant") {
            return (
              <div key={idx} className="msg-bubble msg-assistant">
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="pill pill-cyan">{msg.model}</span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    in={msg.usage.input_tokens} cache_r={msg.usage.cache_read_tokens} out={msg.usage.output_tokens} · $
                    {msg.usage.cost.total.toFixed(5)}
                  </span>
                </div>
                {msg.thinking && <div className="thinking-box">{msg.thinking}</div>}
                {msg.text && <div style={{ whiteSpace: "pre-wrap" }}>{msg.text}</div>}
                {msg.tool_calls.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                    {msg.tool_calls.map((tc) => (
                      <span key={tc.id} className="pill">
                        call: {tc.name}({JSON.stringify(tc.arguments).slice(0, 60)})
                      </span>
                    ))}
                  </div>
                )}
                {msg.error_message && (
                  <div style={{ marginTop: 8, color: "var(--accent-rose)" }}>Error: {msg.error_message}</div>
                )}
              </div>
            );
          }

          return (
            <ToolCard
              key={idx}
              name={msg.tool_name}
              output={msg.text}
              isError={msg.is_error}
              statusLabel={msg.is_error ? "error" : "ok"}
            />
          );
        })}

        {/* Active streaming turn preview */}
        {running && (streamingThinking || streamingText || liveTools.length > 0 || liveSubagents.length > 0) && (
          <>
            {(streamingThinking || streamingText) && (
              <div className="msg-bubble msg-assistant" style={{ borderColor: "rgba(34, 211, 238, 0.4)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="pill pill-cyan">streaming...</span>
                </div>
                {streamingThinking && <div className="thinking-box">{streamingThinking}</div>}
                {streamingText && <div style={{ whiteSpace: "pre-wrap" }}>{streamingText}</div>}
              </div>
            )}
            {liveSubagents.length > 0 && (
              <div className="card" style={{ borderColor: "rgba(99, 102, 241, 0.45)", padding: 10 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, fontWeight: 600, marginBottom: 6, color: "#a5b4fc" }}>
                  <Network size={14} /> Active Isolated Subagents ({liveSubagents.length})
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
                  {liveSubagents.map((s) => (
                    <div key={s.run_id} className="metric-box" style={{ textAlign: "left" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                        <span className="pill pill-cyan">{s.role}</span>
                        <span className={`pill ${s.status === "completed" ? "pill-emerald" : s.status === "running" ? "pill-amber" : "pill-rose"}`}>
                          {s.status}
                        </span>
                      </div>
                      <div style={{ fontSize: 12, color: "var(--text-primary)", marginBottom: 3 }}>{s.task}</div>
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {s.lastTool ? `tool: ${s.lastTool}` : "initializing..."}
                        {s.total_tokens !== undefined ? ` · ${s.total_tokens} tok · ${s.duration_ms ?? 0}ms` : ""}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {liveTools.map((t) => (
              <ToolCard
                key={t.id}
                name={t.name}
                argsText={JSON.stringify(t.arguments)}
                output={t.output ?? "Executing..."}
                isError={t.status === "error"}
                statusLabel={t.status}
              />
            ))}
          </>
        )}

        {errorBanner && (
          <div className="card" style={{ borderColor: "var(--accent-rose)", color: "#fda4af", display: "flex", gap: 8 }}>
            <AlertTriangle size={16} />
            <span>{errorBanner}</span>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Interactive HITL Approval Banner */}
      {pendingApproval && (
        <div className="approval-banner">
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, color: "var(--accent-amber)" }}>
            <ShieldAlert size={16} /> Human-in-the-Loop Approval Required
          </div>
          <div style={{ fontSize: 12.5 }}>{pendingApproval.reason}</div>
          <pre className="pre-code" style={{ maxHeight: 90 }}>
            {pendingApproval.tool_name}({JSON.stringify(pendingApproval.arguments, null, 2)})
          </pre>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              className="btn btn-success btn-xs"
              onClick={() => onApprove(pendingApproval.approval_id, true)}
            >
              <Check size={13} /> Approve Execution
            </button>
            <button
              className="btn btn-danger btn-xs"
              onClick={() => onApprove(pendingApproval.approval_id, false)}
            >
              <X size={13} /> Deny &amp; Block
            </button>
          </div>
        </div>
      )}

      {/* Composer */}
      <div className="composer">
        <div className="composer-row">
          <textarea
            className="textarea"
            rows={2}
            placeholder="Ask stratum to inspect, edit, test, search manuals, or load a skill... (Enter to send, Shift+Enter for newline)"
            value={draft}
            disabled={running}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
          />
          {running ? (
            <button className="btn btn-danger" onClick={onAbort} style={{ height: 46 }}>
              <Square size={14} /> Stop
            </button>
          ) : (
            <button className="btn btn-primary" onClick={submit} disabled={!draft.trim()} style={{ height: 46 }}>
              <Send size={14} /> Send
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
