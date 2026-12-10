export interface ModelOption {
  key: string;
  api: string;
  context_window: number;
  demo: boolean;
}

export interface HealthResponse {
  status: string;
  cwd: string;
  models: ModelOption[];
  skills_count: number;
  docs_count: number;
  mcp_servers_count: number;
  docker_available: boolean;
}

export interface CostBreakdown {
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  total: number;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  reasoning_tokens: number;
  total_tokens: number;
  cost: CostBreakdown;
}

export interface ToolCallItem {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface UserMessageDTO {
  role: "user";
  text: string;
  timestamp: number;
}

export interface AssistantMessageDTO {
  role: "assistant";
  text: string;
  thinking: string;
  tool_calls: ToolCallItem[];
  provider: string;
  model: string;
  stop_reason: string;
  error_message?: string | null;
  usage: Usage;
  timestamp: number;
}

export interface ToolResultMessageDTO {
  role: "tool_result";
  tool_call_id: string;
  tool_name: string;
  text: string;
  is_error: boolean;
  details: Record<string, unknown>;
  timestamp: number;
}

export type SessionMessageDTO = UserMessageDTO | AssistantMessageDTO | ToolResultMessageDTO;

export interface SessionTreeNodeDTO {
  id: string;
  parent_id: string | null;
  type: string;
  timestamp: string;
  preview: string;
  is_active_leaf: boolean;
  children: SessionTreeNodeDTO[];
}

export interface ContextSnapshotDTO {
  estimated_tokens: number;
  context_window: number;
  tracked_files: number;
  modified_files: string[];
  stale_read_count: number;
  epoch_collapses: number;
  compactions: number;
  repo_map_injected: boolean;
  skills_discovered: number;
  prefix_fingerprint: string;
}

export interface CacheReportDTO {
  total_turns: number;
  total_prompt_tokens: number;
  total_cache_read_tokens: number;
  total_cache_write_tokens: number;
  overall_hit_rate: number;
  missed_tokens: number;
  missed_cost_usd: number;
  miss_count: number;
  compaction_resets: number;
  epoch_resets: number;
  by_reason: Record<string, number>;
}

export interface CheckpointDTO {
  anchor_entry_id: string | null;
  rel_path: string;
  existed_before: boolean;
  before_sha256: string | null;
}

export interface SubagentRunDTO {
  run_id: string;
  role: "explorer" | "reviewer" | "coder";
  task: string;
  focus_files: string[];
  status: "completed" | "error" | "budget_exceeded" | "cancelled";
  turns: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  total_tokens: number;
  cost_usd: number;
  duration_ms: number;
  summary: string;
  error: string | null;
}

export interface SubagentTotalsDTO {
  runs: number;
  total_tokens: number;
  total_cost_usd: number;
  total_tool_calls: number;
}

export interface SubagentRoleSpecDTO {
  role: "explorer" | "reviewer" | "coder";
  description: string;
  allowed_tools: string[];
  default_max_turns: number;
  can_mutate_workspace: boolean;
}

export interface SandboxStatusDTO {
  backend: string;
  isolated: boolean;
}

export interface PlanStepDTO {
  title: string;
  status: "pending" | "in_progress" | "done" | "blocked";
  note: string;
}

export interface PlanStateDTO {
  goal: string;
  approved: boolean;
  done_count: number;
  total_count: number;
  steps: PlanStepDTO[];
}

export interface SessionStateDTO {
  id: string;
  cwd: string;
  model: string;
  api: string;
  inject_repo_map: boolean;
  leaf_id: string | null;
  running: boolean;
  messages: SessionMessageDTO[];
  tree: SessionTreeNodeDTO[];
  context: ContextSnapshotDTO;
  cache: CacheReportDTO;
  usage: Usage;
  checkpoints: CheckpointDTO[];
  subagents: SubagentRunDTO[];
  subagent_totals: SubagentTotalsDTO;
  sandbox: SandboxStatusDTO;
  plan_mode: boolean;
  plan: PlanStateDTO;
}

export interface SessionSummaryDTO {
  id: string;
  model: string;
  running: boolean;
  entry_count: number;
  total_cost_usd: number;
}

export interface PendingApproval {
  approval_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  reason: string;
}

export type SSEEvent =
  | { type: "text_delta"; delta: string }
  | { type: "thinking_delta"; delta: string }
  | { type: "tool_start"; id: string; name: string; arguments: Record<string, unknown> }
  | { type: "tool_end"; id: string; name: string; is_error: boolean; output: string; details: Record<string, unknown> }
  | { type: "subagent_start"; run_id: string; role: "explorer" | "reviewer" | "coder"; task: string; focus_files: string[] }
  | { type: "subagent_tool"; run_id: string; role: "explorer" | "reviewer" | "coder"; tool_name: string; status: "running" | "ok" | "error" }
  | ({ type: "subagent_end" } & SubagentRunDTO)
  | { type: "approval_required"; approval_id: string; tool_name: string; arguments: Record<string, unknown>; reason: string }
  | { type: "budget_exceeded"; reason: string; detail: string }
  | { type: "assistant_done"; stop_reason: string; usage: Usage }
  | { type: "state_update"; state: SessionStateDTO }
  | { type: "done"; state: SessionStateDTO }
  | { type: "error"; message: string };

export interface RepoMapResponse {
  text: string;
  estimated_tokens: number;
  files_indexed: number;
  files_included: number;
  ranked_files: Array<{ path: string; score: number; symbols: number }>;
}

export interface DocEntryDTO {
  path: string;
  chunks: number;
}

export interface DocSearchHitDTO {
  chunk_id: string;
  doc_path: string;
  chunk_index: number;
  page: number | null;
  heading_path: string;
  snippet: string;
  score: number;
  bm25_rank: number | null;
  vector_rank: number | null;
}

export interface DocChunkDTO {
  chunk_id: string;
  doc_path: string;
  page: number | null;
  heading_path: string;
  content: string;
  token_estimate: number;
}

export interface SkillSummaryDTO {
  name: string;
  description: string;
  scope: string;
  tags: string[];
  resources: string[];
}

export interface SkillDetailDTO {
  name: string;
  description: string;
  scope: string;
  resources: string[];
  instructions: string;
}

export interface EvalRunDTO {
  task_id: string;
  config_name: string;
  passed: boolean;
  turns: number;
  tool_calls: number;
  peak_prompt_tokens: number;
  total_prompt_tokens: number;
  cache_read_tokens: number;
  cache_hit_rate: number;
  missed_tokens: number;
  missed_cost_usd: number;
  epoch_collapses: number;
  compactions: number;
  total_cost_usd: number;
  duration_sec: number;
  error: string | null;
}

export interface EvalReportDTO {
  available: boolean;
  mode: string | null;
  model: string | null;
  runs: EvalRunDTO[];
}

export interface MCPToolDTO {
  name: string;
  namespaced_name: string;
  description: string;
  input_schema: Record<string, unknown>;
}

export interface MCPServerDTO {
  name: string;
  transport: "stdio" | "http";
  command: string | null;
  args: string[];
  url: string | null;
  server_info: Record<string, unknown>;
  tools: MCPToolDTO[];
}
