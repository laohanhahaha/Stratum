import { GitBranch, RotateCcw } from "lucide-react";
import type { SessionStateDTO, SessionTreeNodeDTO } from "../types/api";

interface SessionTreePanelProps {
  session: SessionStateDTO | null;
  busy: boolean;
  onSwitchBranch: (targetId: string, summarize: boolean) => void;
  onRollback: (targetId: string) => void;
}

function badgeClass(entryType: string): string {
  switch (entryType) {
    case "compaction":
      return "pill-cyan";
    case "epoch_collapse":
      return "pill-amber";
    case "branch_summary":
      return "pill-emerald";
    default:
      return "";
  }
}

function TreeNodeView({
  node,
  depth,
  busy,
  onSwitchBranch,
  onRollback,
}: {
  node: SessionTreeNodeDTO;
  depth: number;
  busy: boolean;
  onSwitchBranch: (targetId: string, summarize: boolean) => void;
  onRollback: (targetId: string) => void;
}) {
  return (
    <div style={{ marginLeft: depth * 18 }}>
      <div className={`tree-node ${node.is_active_leaf ? "active" : ""}`}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
          <span className="mono" style={{ fontSize: 11.5, color: "var(--accent-cyan)" }}>
            {node.id}
          </span>
          <span className={`pill ${badgeClass(node.type)}`}>{node.type}</span>
          <span
            style={{
              fontSize: 12.5,
              color: "var(--text-secondary)",
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
              maxWidth: 420,
            }}
          >
            {node.preview}
          </span>
          {node.is_active_leaf && <span className="pill pill-emerald">HEAD</span>}
        </div>
        {!node.is_active_leaf && (
          <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
            <button
              className="btn btn-xs"
              disabled={busy}
              onClick={() => onSwitchBranch(node.id, false)}
              title="Navigate active branch head to this node"
            >
              <GitBranch size={12} /> Switch
            </button>
            <button
              className="btn btn-xs btn-danger"
              disabled={busy}
              onClick={() => onRollback(node.id)}
              title="Atomically revert disk files and session tree back to this entry"
            >
              <RotateCcw size={12} /> Rollback
            </button>
          </div>
        )}
      </div>
      {node.children.map((child) => (
        <TreeNodeView
          key={child.id}
          node={child}
          depth={depth + 1}
          busy={busy}
          onSwitchBranch={onSwitchBranch}
          onRollback={onRollback}
        />
      ))}
    </div>
  );
}

export function SessionTreePanel({ session, busy, onSwitchBranch, onRollback }: SessionTreePanelProps) {
  if (!session) {
    return <div className="panel-scroll">No active session selected.</div>;
  }

  return (
    <div className="panel-scroll">
      <div className="card">
        <div style={{ fontWeight: 600, marginBottom: 4 }}>Append-Only Session Tree &amp; Time-Travel</div>
        <div style={{ color: "var(--text-secondary)", fontSize: 12.5 }}>
          Raw history is never overwritten on disk. Switch to any node to fork a branch, or use{" "}
          <strong>Rollback</strong> to atomically revert both disk files and session position.
        </div>
      </div>

      {session.tree.length === 0 ? (
        <div className="card" style={{ color: "var(--text-muted)" }}>
          No entries yet. Send a prompt in Chat to build the session tree.
        </div>
      ) : (
        <div>
          {session.tree.map((root) => (
            <TreeNodeView
              key={root.id}
              node={root}
              depth={0}
              busy={busy}
              onSwitchBranch={onSwitchBranch}
              onRollback={onRollback}
            />
          ))}
        </div>
      )}

      {session.checkpoints.length > 0 && (
        <div className="card">
          <div className="section-label">Captured File Snapshots ({session.checkpoints.length})</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Anchor Entry</th>
                <th>Path</th>
                <th>Before State</th>
              </tr>
            </thead>
            <tbody>
              {session.checkpoints.map((cp, i) => (
                <tr key={i}>
                  <td className="mono">{cp.anchor_entry_id ?? "root"}</td>
                  <td className="mono">{cp.rel_path}</td>
                  <td>{cp.existed_before ? `sha256:${cp.before_sha256}` : "new file (will delete on rollback)"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
