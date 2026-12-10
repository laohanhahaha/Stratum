import { Activity, CheckCircle2, ClipboardList, Cpu, Database, Fingerprint, Layers, Minimize2 } from "lucide-react";
import type { SessionStateDTO } from "../types/api";

interface TelemetryRailProps {
  session: SessionStateDTO | null;
  onCompact: () => void;
  onSetMode: (mode: "plan" | "build") => void;
  busy: boolean;
}

export function TelemetryRail({ session, onCompact, onSetMode, busy }: TelemetryRailProps) {
  if (!session) {
    return (
      <aside className="telemetry-rail">
        <div className="section-label">Context Telemetry</div>
        <div className="card" style={{ color: "var(--text-secondary)" }}>
          Create or select a session to inspect live context budget, prompt cache hit rate, and prefix stability.
        </div>
      </aside>
    );
  }

  const { context, cache, usage } = session;
  const ctxPct = Math.min(100, (context.estimated_tokens / Math.max(1, context.context_window)) * 100);
  const hitPct = cache.overall_hit_rate * 100;
  const missReasons = Object.entries(cache.by_reason);

  return (
    <aside className="telemetry-rail">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div className="section-label" style={{ marginBottom: 0 }}>
          Context &amp; Cache Telemetry
        </div>
        <button
          className="btn btn-xs"
          onClick={onCompact}
          disabled={busy || session.messages.length < 2}
          title="Compact older history into a structured working-memory summary"
        >
          <Minimize2 size={12} /> Compact
        </button>
      </div>

      {/* Execution Plan & Mode Gate */}
      {(session.plan_mode || session.plan.steps.length > 0) && (
        <div className="card" style={{ borderColor: session.plan_mode ? "rgba(245, 158, 11, 0.5)" : "var(--border)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <ClipboardList size={14} color="var(--accent-amber)" /> Execution Plan
            </span>
            <span className={`pill ${session.plan_mode ? "pill-amber" : "pill-emerald"}`}>
              {session.plan_mode ? "PLAN (read-only)" : session.plan.approved ? "APPROVED" : "BUILD"}
            </span>
          </div>
          {session.plan.goal && (
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 6 }}>{session.plan.goal}</div>
          )}
          {session.plan.steps.length === 0 ? (
            <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
              Write/edit/bash are blocked. Ask the agent to draft a plan first.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              {session.plan.steps.map((st, idx) => (
                <div key={idx} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                  <span
                    className={`pill ${
                      st.status === "done"
                        ? "pill-emerald"
                        : st.status === "in_progress"
                          ? "pill-cyan"
                          : st.status === "blocked"
                            ? "pill-rose"
                            : ""
                    }`}
                  >
                    {st.status}
                  </span>
                  <span style={{ color: st.status === "done" ? "var(--text-muted)" : "var(--text-primary)" }}>
                    {st.title}
                  </span>
                </div>
              ))}
            </div>
          )}
          {session.plan_mode && (
            <button
              className="btn btn-success btn-xs"
              style={{ marginTop: 8, width: "100%", justifyContent: "center" }}
              disabled={busy}
              onClick={() => onSetMode("build")}
            >
              <CheckCircle2 size={13} /> Approve Plan &amp; Switch to Build
            </button>
          )}
        </div>
      )}

      {/* Context Window Gauge */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
            <Cpu size={14} color="var(--accent-cyan)" /> Context Window
          </span>
          <span className="mono" style={{ fontSize: 12, color: "var(--accent-cyan)" }}>
            {ctxPct.toFixed(1)}%
          </span>
        </div>
        <div className="progress-track">
          <div
            className="progress-fill"
            style={{
              width: `${ctxPct}%`,
              background: ctxPct > 80 ? "var(--accent-rose)" : ctxPct > 55 ? "var(--accent-amber)" : "var(--accent-cyan)",
            }}
          />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 5, fontSize: 11.5, color: "var(--text-secondary)" }}>
          <span className="mono">{context.estimated_tokens.toLocaleString()} tok</span>
          <span className="mono">/ {context.context_window.toLocaleString()}</span>
        </div>
      </div>

      {/* Prompt Cache Hit Rate */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
            <Activity size={14} color="var(--accent-emerald)" /> Prompt Cache
          </span>
          <span className="mono" style={{ fontSize: 12, color: "var(--accent-emerald)" }}>
            {hitPct.toFixed(1)}%
          </span>
        </div>
        <div className="progress-track">
          <div
            className="progress-fill"
            style={{ width: `${Math.min(100, hitPct)}%`, background: "var(--accent-emerald)" }}
          />
        </div>
        <div className="metric-grid" style={{ marginTop: 9 }}>
          <div className="metric-box">
            <div className="metric-val">{cache.total_cache_read_tokens.toLocaleString()}</div>
            <div className="metric-lbl">Cache Read</div>
          </div>
          <div className="metric-box">
            <div
              className="metric-val"
              style={{ color: cache.missed_tokens > 0 ? "var(--accent-rose)" : "var(--accent-emerald)" }}
            >
              {cache.missed_tokens.toLocaleString()}
            </div>
            <div className="metric-lbl">Unexpected Miss</div>
          </div>
        </div>
        {missReasons.length > 0 && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 8 }}>
            {missReasons.map(([reason, count]) => (
              <span key={reason} className="pill pill-rose">
                {reason}: {count}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Prefix Fingerprint & Zone B State */}
      <div className="card">
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, marginBottom: 7 }}>
          <Fingerprint size={14} color="var(--accent-indigo)" /> Three-Zone State
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          <span className="pill pill-cyan">prefix: {context.prefix_fingerprint}</span>
          <span className={`pill ${context.repo_map_injected ? "pill-emerald" : ""}`}>
            Zone B RepoMap: {context.repo_map_injected ? "frozen" : "off"}
          </span>
          <span className="pill">L1 Skills: {context.skills_discovered}</span>
        </div>
      </div>

      {/* Working Set & Cost Counters */}
      <div className="card">
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, marginBottom: 8 }}>
          <Layers size={14} color="var(--accent-amber)" /> Session Accounting
        </div>
        <div className="metric-grid">
          <div className="metric-box">
            <div className="metric-val">${usage.cost.total.toFixed(5)}</div>
            <div className="metric-lbl">Total Cost</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{cache.total_turns}</div>
            <div className="metric-lbl">LLM Turns</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{context.tracked_files}</div>
            <div className="metric-lbl">Tracked Files</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{context.stale_read_count}</div>
            <div className="metric-lbl">Stale Reads</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{context.epoch_collapses}</div>
            <div className="metric-lbl">Epoch Collapses</div>
          </div>
          <div className="metric-box">
            <div className="metric-val">{context.compactions}</div>
            <div className="metric-lbl">Compactions</div>
          </div>
        </div>
        {context.modified_files.length > 0 && (
          <div style={{ marginTop: 9 }}>
            <div className="section-label">Modified Files</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {context.modified_files.map((f) => (
                <div key={f} className="mono" style={{ fontSize: 11.5, color: "var(--accent-amber)" }}>
                  M {f}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Disk Checkpoints */}
      <div className="card">
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, marginBottom: 4 }}>
          <Database size={14} color="var(--text-secondary)" /> Checkpoints
        </div>
        <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          {session.checkpoints.length} pre-mutation disk snapshots captured for atomic rollback.
        </div>
      </div>
    </aside>
  );
}
