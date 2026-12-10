# stratum Architecture

`stratum` is a Python 3.12 coding agent built around an async event-driven loop, append-only tree sessions, unified multi-protocol streaming, a **four-layer cache-aware context management engine**, **Tree-sitter code intelligence**, **hybrid technical-manual RAG**, and **three-level progressive Skill loading**.

## 1. Layered Design

```mermaid
flowchart TD
    CLI["CLI (rich + prompt_toolkit)"] --> Runtime["AgentSession"]
    Runtime --> Session["SessionManager (Append-Only Tree JSONL)"]
    Runtime --> Loop["AgentLoop + BudgetTracker"]
    Runtime --> Context["Context Engine"]
    Context --> Tracker["FileVersionTracker"]
    Context --> Masker["Epoch ObservationMasker"]
    Context --> Prefix["Three-Zone PrefixBuilder"]
    Context --> Compactor["Structured Compactor + Anchor Validator"]
    Context --> CacheStats["CacheStats Miss Attribution"]
    Prefix --> Retry["Retry & Fallback Layer"]
    Retry --> AI["Unified LLM Layer (OpenAI / Anthropic / Gemini / Faux)"]
    Loop --> Guard["WorkspacePolicyGuard (Path/Secret/HITL)"]
    Loop --> Ckpt["CheckpointManager (Atomic Disk+Session Rollback)"]
    Loop --> Tools["Tools"]
    Tools --> Sandbox["SandboxBackend (Local Env-Sanitized / Docker OS)"]
    Tools --> MultiAgent["SubagentOrchestrator (Isolated Explorer/Reviewer/Coder)"]
    Tools --> MCP["MCPManager (JSON-RPC 2.0 stdio + Streamable HTTP)"]
    MCP --> RAG["Standalone RAG MCP Server (stratum-rag-mcp, Single-Writer SQLite FTS5 + RRF)"]
    Tools --> CodeIntel["CodeIntel (Tree-sitter AST + PageRank RepoMap + Diagnostics)"]
    Tools --> Skills["Progressive Skills (L1 Zone B / L2-L3 Zone C)"]
```

## 2. One Unifying Design Principle: Three-Zone Context Discipline

Almost every subsystem in `stratum` follows the same cache-friendly memory rule:

- **Zone A (Static Prefix)**: immutable system instructions + deterministically sorted tool schemas (`CacheBreakpoint` #1).
- **Zone B (Frozen Semi-Static)**: compact, high-leverage indexes frozen across ordinary turns — **L1 Skill metadata catalog** + **Personalized PageRank RepoMap** (`CacheBreakpoint` #2). Only refreshed at Epoch or Compaction boundaries.
- **Zone C (Volatile Tail)**: append-only turns, on-demand **L2/L3 Skill bodies**, on-demand **RAG manual lookups**, and file/tool results — all eligible for amortized **Epoch-gated Observation Masking** without mid-epoch KV-Cache invalidation.

## 3. Key Architectural Invariants

1. **Append-only tree session history (`stratum/session/store.py`)**
   - Every message, compaction, epoch collapse, model change, and branch summary is an immutable entry linked by `parent_id`.
   - Raw tool outputs are never overwritten on disk. Collapsing or compacting only appends a new metadata entry (`EpochCollapseEntry` / `CompactionEntry`), preserving full replay and auditability.
2. **Error-as-data LLM stream contract (`stratum/ai/`)**
   - All adapters (`openai-completions`, `openai-responses`, `anthropic-messages`, `google-genai`) expose `ProviderAdapter.stream() -> AssistantEventStream`.
   - HTTP/network errors and cancellations never raise uncaught exceptions into the agent loop; they resolve to `AssistantMessage(stop_reason="error" | "aborted")`.
3. **Protocol-normalized prompt-cache accounting (`stratum/ai/types.py`)**
   - Every provider normalizes usage to `prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens` so cost and hit-rate metrics are directly comparable across OpenAI, Anthropic, and Gemini.
4. **Decoupled context pipeline (`stratum/agent/loop.py` -> `stratum/context/`)**
   - `AgentLoop` exposes `prepare_next_turn` and `build_request` hooks, allowing the entire context engine (compaction, epoch masking, prefix layout) to be swapped or ablated without touching the core execution loop.
5. **Semantic code navigation + immediate edit feedback (`stratum/codeintel/`)**
   - `tree-sitter-python` extracts class/method/function definitions and cross-file identifier references.
   - Personalized PageRank ranks modules by incoming cross-file references (boosted by active working files) and trims output strictly to `max_tokens`.
   - `write` and `edit` run immediate syntax + `ruff` checks on `.py` files and attach `<diagnostics>` directly to tool results, eliminating wasted "edit -> run full pytest -> re-read traceback" turns.
6. **Standalone Single-Writer Hybrid RAG MCP Server (`stratum/rag/mcp_server.py`, CLI `stratum-rag-mcp`)**
   - Keeps the core coding agent pure: `WorkspaceService` and `AgentSession` never open `knowledge.sqlite` directly.
   - `RagMCPServer` owns `knowledge.sqlite` exclusively in its own process, serving `docs_index`, `docs_list`, `docs_search`, `docs_read`, and `docs_delete` over JSON-RPC 2.0 `stdio` with both LLM-friendly `content` text and typed `structuredContent` JSON (reusable by `stratum`, Cursor, or Claude Desktop).
   - Internally chunks Markdown/PDF by structure (keeping register tables and fenced blocks intact with breadcrumbs) and fuses SQLite FTS5 BM25 (`tokenchars '_-'` + CJK bigrams) with optional `OpenAICompatEmbedder` (`/v1/embeddings`) cosine similarity via RRF.
7. **Local resilience, policy guard, and atomic disk+session rollback (`stratum/ai/retry.py`, `stratum/agent/budget.py`, `stratum/policy/`, `stratum/recovery/`)**
   - Bounded exponential backoff retry on transient `429`/`5xx`/network errors with optional fallback models; hard stopping on `max_turns`, `max_wall_time`, `max_total_tokens`, `max_cost_usd`, `max_tool_calls`, and repeated failing tool loops (`stuck_loop`).
   - Workspace path confinement, secret-file blocking (`.env`, `*.pem`, `*.key`), dangerous shell deny rules, and HITL confirmation callback.
   - `CheckpointManager` captures pre-mutation file bytes bound to session entries so `/rollback <entry_id>` atomically reverts both disk mutations and session tree position.
8. **Three-level progressive Skill loading (`stratum/skills/`, `stratum/tools/skills.py`)**
   - Level 1: scans `.stratum/skills/*/SKILL.md` (overriding `~/.stratum/skills/*/SKILL.md`), parses YAML frontmatter only, and freezes the sorted compact catalog into Zone B (Semi-Static) for zero cache breakage.
   - Level 2 & 3: full skill instructions (`skill_load`) and path-confined bundled resources (`skill_read_resource`) are loaded lazily into Zone C (Volatile Tail) and reclaimed/deduplicated at Epoch boundaries by `ObservationMasker`.
9. **Context-isolated Multi-Agent orchestration (`stratum/agent/multi_agent.py`, `stratum/tools/multi_agent.py`)**
   - `SubagentOrchestrator` spawns isolated child sessions (`explorer`, `reviewer`, `coder`) so noisy exploratory reads stay out of the Coordinator's prompt cache and only compact summaries return to Zone C.
   - Enforces least-privilege tool allowlists, strips delegation tools from children (recursion guard), fans out read-only roles concurrently under `asyncio.Semaphore`, serializes `coder` writes with `_write_lock`, and anchors `coder` file checkpoints to the parent session leaf for atomic rollback.
10. **Pluggable execution sandbox (`stratum/policy/sandbox.py`, `stratum/tools/bash.py`)**
    - `LocalRestrictedSandbox` (L1, zero-dependency): strips host secret env vars (`*_KEY`, `*_TOKEN`, `*_SECRET`, `AWS_*`, etc.), confines `TEMP/TMP` to `.stratum/tmp`, and kills whole process trees on timeout or `cancel_event`.
    - `DockerSandbox` (L2, OS-isolated): mounts only the workspace (`-v <cwd>:/workspace:rw`), disables networking (`--network=none`), drops all capabilities (`--cap-drop=ALL --security-opt=no-new-privileges:true`), and enforces memory/CPU/PID/read-only-rootfs limits with fail-closed selection (`--sandbox docker`).
11. **Standard MCP client & tool integration (`stratum/mcp/`)**
    - Implements JSON-RPC 2.0 `initialize` / `notifications/initialized` / `tools/list` (paginated) / `tools/call` over both `stdio` (sanitized env subprocess) and Streamable `HTTP` (JSON + SSE frames + `Mcp-Session-Id` persistence).
    - Loads `.stratum/mcp.json` (overriding `~/.stratum/mcp.json`), namespaces tools as `mcp__<server>__<tool>` sorted deterministically in Zone A to protect Prompt Cache, and truncates outputs in Zone C.
