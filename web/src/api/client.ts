import type {
  DocChunkDTO,
  DocEntryDTO,
  DocSearchHitDTO,
  EvalReportDTO,
  HealthResponse,
  MCPServerDTO,
  RepoMapResponse,
  SSEEvent,
  SessionStateDTO,
  SessionSummaryDTO,
  SkillDetailDTO,
  SkillSummaryDTO,
  SubagentRoleSpecDTO,
} from "../types/api";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${body.slice(0, 300)}`);
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => jsonFetch<HealthResponse>("/api/health"),

  listSessions: () => jsonFetch<{ sessions: SessionSummaryDTO[] }>("/api/sessions"),

  createSession: (params: {
    model: string;
    api_key?: string;
    inject_repo_map: boolean;
    sandbox_mode?: "local" | "docker" | "auto";
  }) =>
    jsonFetch<SessionStateDTO>("/api/sessions", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  getSession: (sessionId: string) => jsonFetch<SessionStateDTO>(`/api/sessions/${sessionId}`),

  abortSession: (sessionId: string) =>
    jsonFetch<{ aborted: boolean }>(`/api/sessions/${sessionId}/abort`, { method: "POST" }),

  setSessionMode: (sessionId: string, mode: "plan" | "build") =>
    jsonFetch<{ mode: "plan" | "build"; state: SessionStateDTO }>(`/api/sessions/${sessionId}/mode`, {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),

  approveTool: (sessionId: string, approvalId: string, approved: boolean) =>
    jsonFetch<{ resolved: boolean; approved: boolean }>(`/api/sessions/${sessionId}/approve`, {
      method: "POST",
      body: JSON.stringify({ approval_id: approvalId, approved }),
    }),

  compactSession: (sessionId: string, instructions?: string) =>
    jsonFetch<{ compacted: boolean; entry_id: string | null; state: SessionStateDTO }>(
      `/api/sessions/${sessionId}/compact`,
      {
        method: "POST",
        body: JSON.stringify({ instructions: instructions || null }),
      },
    ),

  switchBranch: (sessionId: string, targetId: string, summarize: boolean) =>
    jsonFetch<{ switched_to: string; branch_summary_id: string | null; state: SessionStateDTO }>(
      `/api/sessions/${sessionId}/tree/switch`,
      {
        method: "POST",
        body: JSON.stringify({ target_id: targetId, summarize }),
      },
    ),

  rollbackSession: (sessionId: string, targetId: string | null) =>
    jsonFetch<{
      target_entry_id: string | null;
      restored_files: string[];
      deleted_files: string[];
      undone_entries: number;
      state: SessionStateDTO;
    }>(`/api/sessions/${sessionId}/rollback`, {
      method: "POST",
      body: JSON.stringify({ target_id: targetId }),
    }),

  getRepoMap: (maxTokens: number) =>
    jsonFetch<RepoMapResponse>(`/api/repomap?max_tokens=${encodeURIComponent(String(maxTokens))}`),

  listDocs: () => jsonFetch<{ documents: DocEntryDTO[] }>("/api/docs"),

  indexDocs: (path: string) =>
    jsonFetch<{
      indexed_files: number;
      skipped_unchanged: number;
      total_chunks: number;
      documents: DocEntryDTO[];
    }>("/api/docs/index", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  searchDocs: (query: string, topK = 6) =>
    jsonFetch<{ query: string; hits: DocSearchHitDTO[] }>(
      `/api/docs/search?q=${encodeURIComponent(query)}&top_k=${topK}`,
    ),

  readDocChunk: (chunkId: string, neighbors = 1) =>
    jsonFetch<{ chunks: DocChunkDTO[] }>(
      `/api/docs/chunk/${encodeURIComponent(chunkId)}?neighbors=${neighbors}`,
    ),

  listSkills: () =>
    jsonFetch<{
      skills: SkillSummaryDTO[];
      catalog_preview: string;
      diagnostics: Array<{ path: string; message: string }>;
    }>("/api/skills"),

  getSkill: (name: string) => jsonFetch<SkillDetailDTO>(`/api/skills/${encodeURIComponent(name)}`),

  getSkillResource: (name: string, path: string) =>
    jsonFetch<{ name: string; path: string; content: string }>(
      `/api/skills/${encodeURIComponent(name)}/resource?path=${encodeURIComponent(path)}`,
    ),

  getLatestEvals: () => jsonFetch<EvalReportDTO>("/api/evals/latest"),

  getMultiAgentRoles: () => jsonFetch<{ roles: SubagentRoleSpecDTO[] }>("/api/multi-agent/roles"),

  listMCPServers: () => jsonFetch<{ servers: MCPServerDTO[]; errors: Record<string, string> }>("/api/mcp/servers"),

  connectMCPServer: (payload: {
    name: string;
    transport?: "stdio" | "http";
    command?: string;
    args?: string[];
    url?: string;
    use_demo?: boolean;
  }) =>
    jsonFetch<{ server: MCPServerDTO; servers: MCPServerDTO[] }>("/api/mcp/connect", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  disconnectMCPServer: (name: string) =>
    jsonFetch<{ disconnected: boolean; servers: MCPServerDTO[] }>(`/api/mcp/servers/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),

  callMCPTool: (server: string, tool: string, argumentsObj: Record<string, unknown>) =>
    jsonFetch<{ text: string; is_error: boolean }>("/api/mcp/call", {
      method: "POST",
      body: JSON.stringify({ server, tool, arguments: argumentsObj }),
    }),
};

/**
 * Custom POST-SSE stream client over Fetch ReadableStream.
 * Supports request JSON bodies, AbortSignal cancellation, and partial-chunk line buffering.
 */
export async function streamPrompt(
  sessionId: string,
  payload: { prompt: string; model?: string; api_key?: string },
  onEvent: (event: SSEEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`/api/sessions/${sessionId}/prompt`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!resp.ok || !resp.body) {
    const text = await resp.text();
    throw new Error(`Stream HTTP ${resp.status}: ${text.slice(0, 300)}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const flushFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const parsed = JSON.parse(dataLines.join("\n")) as SSEEvent;
      onEvent(parsed);
    } catch {
      // Ignore malformed trailing frame
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let splitIdx = buffer.indexOf("\n\n");
    while (splitIdx !== -1) {
      const frame = buffer.slice(0, splitIdx);
      buffer = buffer.slice(splitIdx + 2);
      flushFrame(frame);
      splitIdx = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    flushFrame(buffer);
  }
}
