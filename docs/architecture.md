# stratum Architecture

Stratum is a Python 3.12 harness for long-running agents. The kernel owns execution, state, budgets, async compaction and recovery. Plugins supply reusable capabilities and domain policies. Profiles select which ones an agent receives. The CLI and evaluations use `CodingProfile` as a reference configuration.

## 1. Layered Design (Kernel + Plugins + Profiles)

```mermaid
flowchart TD
    Apps["Applications (CLI / Evaluation / Python host)"] --> Profiles["Profiles (stratum.profiles)"]
    Profiles --> CodingP["CodingProfile (default / reviewer / explorer)"]
    Profiles --> Custom["AgentProfile with host-selected capabilities"]
    CodingP --> Plugins["Plugins (stratum.plugins)"]
    Custom --> Plugins
    Plugins --> GenericP["Reusable capabilities including Planning, Workflow, MultiAgent and MCP"]
    Plugins --> CodingDom["Coding: RepoMap / DiffDiagnostics / Shell / CodeSearch / FileCheckpoint / CodingSummary"]
    Plugins --> Kernel["Stratum Kernel (stratum.agent / context / session)"]
    Kernel --> Runtime["AgentSession + ToolCatalog + GuidanceCatalog + AgentLoop"]
    Kernel --> Session["SessionManager (Append-Only Tree History + RunState)"]
    Kernel --> Hooks["HookPipeline (before_turn / before_tool / on_tool_allowed / after_tool)"]
    Kernel --> Context["ContextEngine (SummaryPolicy + ContextContributors + Three-Zone PrefixBuilder)"]
    Kernel --> Background["BackgroundCompaction (One Speculative Draft per Session)"]
    Kernel --> MultiAgent["SubagentOrchestrator + RoleRegistry (Dynamic Schema + Write Lock)"]
    Kernel --> GuardWindow["Tool Output Previews + Fail-Closed Recovery Gate"]
    Kernel --> Retry["Retry & Fallback Layer"]
    Retry --> AI["Model Providers (OpenAI / Anthropic / Gemini / Faux)"]
```

### Kernel vs. Plugins vs. Profiles Boundary

| Layer | Core Responsibility | Invariants / Extension Points |
|---|---|---|
| **Kernel** (`stratum.agent`, `stratum.context`, `stratum.session`, `stratum.ai`) | Execution loop, session persistence, `HookPipeline`, `ToolCatalog`, async compaction & version validation, budget control, persistent child channels, independent supervision & managed processes, fail-closed recovery gate, cancellation, tracing | [AST checks](../tests/architecture/test_layer_boundaries.py) cover direct imports of named upper/domain packages (including `stratum.resources` and `stratum.experts`) in 25 kernel modules. Compatibility exports and profile assembly entry points sit outside this check. Undeclared tools default to `side_effect="mutating"`. |
| **Plugins** (`stratum.plugins`) | Concrete tools, domain `ContextContributor`s, `SummaryPolicy` implementations, `RecoveryVerifier` / `RollbackProvider` adapters, and `AccessPolicy` guards | Explicit Python module composition via `CapabilityPlugin.install(PluginAssemblyContext)` — no dynamic discovery or cross-process plugin RPC. |
| **Profiles** (`stratum.profiles`) | Identity, plugins, role registry and default policies | `assemble_agent()` accepts an `AgentProfile`. `CodingProfile` provides default, reviewer and explorer configurations. |
| **Hosts** (`cli`, `evals`, Python callers) | Interaction, approval and evaluation | Select profiles and authorize operations. |

### Resource ownership & unified assembly

- **Tool & guidance ownership (`stratum/agent/catalog.py`)**: `AgentSession` exposes an immutable `tools` snapshot backed by `ToolCatalog` and `GuidanceCatalog`. Duplicate tool registrations fail loudly before any model call; explicit `replace_tool` updates schema and executor atomically and records a shadow stack so removing a plugin restores the previous host tool automatically. Hooks running `on_setup`/`on_teardown` automatically bind registered resources to `owner="hook:<name>"`, and the host guarantees transactional cleanup on setup failure or hook removal. MCP tools use `owner="mcp"` for safe live refresh.
- **Unified profile assembly**. `assemble_agent(profile, ...)` installs plugins explicitly. The CLI and evaluations call `build_coding_agent(CodingAgentConfig(...))`, backed by `CodingProfile.from_config(...)`. `extra_plugins` lets a host add capabilities to this profile.
- **Role snapshots**. Each [orchestrator](../src/stratum/agent/multi_agent.py) takes a frozen `RoleRegistry.snapshot()` during assembly. Both delegation schemas, generated guidance, role checks and execution use that snapshot. The original registry remains editable. To change roles, edit the original or call `orchestrator.role_registry.copy()`, then assemble a new agent. Calling `register()` or `unregister()` on the active snapshot raises `RuntimeError`. [Regression tests](../tests/profiles/test_coding_profile.py) compare two sessions built from the same configuration.
- **Tool and summary contracts**. `AgentTool` accepts both class-level schemas (`StaticSchemaTool`) and instance-specific schemas (`BoundSchemaTool`). Both implement the same `execute()` contract. `SummaryPolicy` exposes `name` and `system_prompt` for reading, so frozen policy objects can supply them.
- **Parent/child execution parity**. Mutating subagents receive parent-anchored hooks from installed plugins (`FileCheckpointPlugin` and `DiffDiagnosticsPlugin`) via `RuntimeContext.build_child_hooks`. Parent and child sessions share the same `before_tool` veto, `on_tool_allowed` preparation and cleanup, and `after_tool` processing.
- **History and context** have separate owners. [SessionManager](../src/stratum/session/store.py) stores domain-agnostic branch entries and resolves `active_view()`. [ContextEngine](../src/stratum/context/engine.py) projects active history through installed `ContextContributor`s (e.g., `RepoMapContributor`, `SkillCatalogContributor`) and summarizes via the active `SummaryPolicy` (`DefaultSummaryPolicy`, `CodingSummaryPolicy`). [ContextPolicy](../src/stratum/agent/context_policy.py) chooses when to compact. [BackgroundCompaction](../src/stratum/agent/background.py) manages one speculative draft per session.

### Planning and workflows

[PlanPlugin](../src/stratum/plugins/plan.py) publishes `update_plan`. The tracker restores the most recent successful plan on the active branch. A change to the goal or any step invalidates the old approval flag. This flag records review of a particular plan. The access policy separately controls whether the session can make changes. A plan can exist without a workflow, and a workflow can be proposed without a plan.

[WorkflowPlugin](../src/stratum/plugins/workflow.py) adds one model-facing tool, `propose_workflow`. The tool validates a declarative graph and returns the normalized draft as tool-result metadata. The entry ID identifies the draft on the active branch. `run_workflow(session, proposal_id)` is a host API. It rejects Plan Mode, stale IDs and paused parent prompts. The CLI exposes it as `/workflow run <proposal-id>`. `/build` alone never runs a draft.

```text
parent ReAct → propose_workflow → validated draft in the branch
host approval → topological order → text → react → join
                                            ↓
                                 isolated AgentSession
```

[WorkflowDefinition.compile](../src/stratum/workflow.py) checks IDs, dependencies, cycles, role membership, registered operations and limits during proposal and again on execution. `WorkflowPlugin(max_nodes=64, max_concurrency=3)` schedules ready nodes as slots open. A failed node stops new scheduling. In-flight siblings settle before the host releases the session. Each node has an independent status and successful output. A late success cannot mask a sibling's failure. A `text` node emits fixed text. A `join` node combines direct inputs in the order given. Only `react` invokes `SubagentOrchestrator.run_task`. Its prompt contains its task and the outputs of direct dependencies. The plugin filters tools by read-only metadata and removes the proposal and parent recall tools. The orchestrator applies the role allowlist and excludes delegation. The CLI offers only `explorer` here. Child contexts still share the workspace.

The host can register trusted, read-only transforms. An operation receives a fresh mapping of direct dependency IDs to strings and a cooperative cancellation event. Each input batch and output is limited to 16,000 characters. The callback runs as trusted host Python outside the tool policy pipeline. Only register functions that are safe to run concurrently and retry. Keep operation names versioned when changing semantics because replay reuses existing results by proposal and node ID.

```python
from stratum.plugins import WorkflowPlugin
from stratum.workflow import WorkflowTransform

async def unique_lines(inputs, cancel):
    lines = (line for text in inputs.values() for line in text.splitlines())
    return "\n".join(dict.fromkeys(lines))

plugin = WorkflowPlugin(transforms={
    "unique_v1": WorkflowTransform("Remove duplicate lines in input order", unique_lines),
})
```

Use `{"id":"summary","kind":"transform","operation":"unique_v1","depends_on":["first","second"]}` in the draft. The model can select only names exposed by this host. A host without transforms omits this node from the proposal schema.

`AgentSession.host_operation()` reserves the session between prompts and drains speculative compaction. The kernel provides this exclusive operation, generic branch-local `ExtensionEntry` records and optional `extension` trace spans. It has no graph scheduler. The workflow capability writes node starts and outcomes to JSONL outside model-visible history. A trace recorder links each `workflow.node` span to the child execution. `cumulative_usage(include_subagents=True)` includes those calls.

`/workflow` reads the latest successful proposal and its results on this branch. Reopening a session starts no work. Running the same ID reuses completed nodes and starts a fresh attempt for an incomplete node. A crash between a child finishing and the result being saved can cause a repeated model call. Each explicit retry has a fresh per-node budget. The 24-turn default caps the sum of declared `max_turns` in one graph. It does not cap lifetime spend across retries. This version supports read-only ReAct tasks and deterministic text processing. It does not run arbitrary commands as graph nodes.

### Session inputs

The [session inbox](../src/stratum/agent/inbox.py) lives on the same event loop as the owner. `steer` stages a user message between complete tool batches and the next turn, preserving the current run ID. It can also request a further turn when the model has just answered without tools. Both paths use the same budget. A steering receipt acknowledges local acceptance, independent of the model's eventual response. `enqueue` waits for the current event stream or host operation to finish, then submits follow-ups in FIFO order. Explicit interruption requests cooperative cancellation and resumes with updated instructions. Unfinished side effects still require recovery checks. Branch changes invalidate queued inputs. The queue and undelivered instructions are process-local. Do not await the queue from inside the tool or host operation it is waiting for.

### Background execution

[JobManager](../src/stratum/agent/jobs.py) runs trusted host executors on the owner's asyncio loop, with three active jobs by default (`AgentSession(max_background_jobs=...)`). The timeout starts when a worker acquires a slot. Blocking work belongs in a host worker or thread. Executors must propagate cancellation and manage external work themselves. Cancelling a local coroutine does not confirm that a remote side effect stopped. Closing the session cancels local tasks. A prompt ending leaves them running.

`pending` and `running` lead to `succeeded`, `failed`, `cancelled` or `timed_out`. File-backed sessions atomically replace a sibling `.jobs.json` snapshot on transitions. Keep one writer per session. The snapshot holds job IDs, anchors, delivery flags, outcomes, errors and child metadata. Host payloads stay in memory. Return small JSON values or asset IDs. Protect job files like session logs. A restarted owner treats unfinished jobs as `unknown` and never resubmits them. The host can verify an external outcome by ID and call `reconcile`. Re-register executors for new work. In-memory sessions have no restart recovery.

`events` is a process-local queue for the trusted host. SDK lookups and deferred notifications check that the submission anchor is on the active branch. Root submissions are session-wide. The worker writes the job store and its own child log. The parent alone commits messages. Opted-in notifications use [SteeringInbox](../src/stratum/agent/inbox.py) after complete tool batches, or join the next prompt when idle. Delivery can request another turn in the current budget. An idle session starts no inference. A crash between committing a notice and acknowledging it can repeat that notice. Use the stable job ID to deduplicate. Tool schemas and frozen prefix blocks remain unchanged as jobs progress.

[Background delegation](../src/stratum/agent/multi_agent.py) reuses the orchestrator semaphore, isolated session, role limits and `UsageLedger`. It accepts new read-only tasks, strips delegation and all tools lacking explicit `read_only` metadata, and supports `bind_child_session` for session-bound tools. Host tools and hooks must tolerate concurrent calls. Writes, foreground child recovery and parents with token or cost caps use waiting delegation. The `background_job` tool accesses only subagent jobs. Fetching `result` while running returns status immediately. Failures can include partial findings. After a crash, the ledger recovers reported child usage from the child log when available. The host still verifies the outcome. Trace events named `background_job` carry IDs, anchors, status and elapsed time.

### Media inputs

[Input blocks](../src/stratum/ai/types.py) store an HTTPS reference, MIME type and optional `alt`. Audio and video require a positive `duration_seconds`. Images may provide both `width` and `height`. Session JSONL retains references and tool `details`. Compaction uses text descriptions. The host manages asset access, lifetime and any transcription or sampling.

`ModelSpec.input_modalities` declares supported inputs and `supports_images` remains compatible. OpenAI Responses and Anthropic accept tool images directly. Chat Completions attaches them after related tool results. Gemini appends `fileData` parts after function responses and supports audio and video references. Unsupported blocks become descriptions by default. `media_fallback` also accepts `"reject"` or a pure synchronous function returning nonempty text. Estimation and serialization may both call it. Validate remote URL access and accepted MIME types on each deployment. Offline HTTP tests cover request structure and streamed response handling.

The [provider estimates](../src/stratum/ai/providers/media.py) charge native images 1,536 tokens by default, with a tile estimate for Gemini when dimensions are known. Local audio and video heuristics use 32 and 300 tokens per second respectively. Override `ModelSpec.media_estimator` for a deployment. Unsupported blocks use only the projected text budget. The latest valid prompt and output usage plus estimates for subsequent messages drive prefetch. Window protection also checks a fresh estimate of the whole request. Media traces include `media_tokens_estimated`, `media_fallback_count`, `estimated_input_tokens`, reported `actual_input_tokens` and signed relative error when usage is available. Estimates guide scheduling. Billing precision depends on provider-reported usage and pricing.

### Hook lifecycle

`AgentLoopConfig` freezes the tool sequence at construction and captures independent schema copies. Executors retain their original object identity. A custom `build_request` may reorder the schemas from `config.tool_schemas()` but must preserve their names and contents. The loop validates the result before sending it to a provider.

`AgentSession` binds one `HookPipeline`. Hooks run in ascending priority order, with registration order breaking ties. Use a separate instance of each stateful hook per session. `add_hook` rejects duplicate names. `replace_hook` keeps the original tie-break order. `remove_hook` returns `False` for an unknown name. Change the pipeline between prompts so each run sees a consistent tool list and set of hooks.

| Phase | Contract |
| --- | --- |
| `on_setup` | Register resources owned by this hook. The pipeline rejects nested hook changes during setup and teardown. If setup fails, the pipeline calls its optional `on_teardown`. During replacement it also attempts to set up the previous hook again. |
| `before_turn` | Each hook receives the preceding hook's message view. The next turn starts from persisted active history. An exception ends the run and surfaces as `HookExecutionError` through iteration and `result()`. |
| `before_tool` | Make decisions without side effects. A denial, approval request or exception stops the call before preparation. |
| `on_tool_allowed` | Prepare snapshots only after all gates allow the call. Optionally return a synchronous cleanup callback. If another preparation fails, callbacks run in reverse order. |
| `after_tool` | Transform the result in order. A failure produces an error result with the original call ID. Later hooks receive that error for cleanup and cannot override it. The tool may already have changed state. |
| `on_teardown` | Release only owned resources. Support partially completed setup. Removing `MultiAgentHook` preserves pre-existing tools and guidance. |

### Selecting a context policy

```python
from pathlib import Path

from stratum.agent import CodingAgentConfig, build_coding_agent, session_async_compaction
from stratum.ai import resolve_model

config = CodingAgentConfig(
    cwd=Path.cwd(),
    model=resolve_model("deepseek/deepseek-flash"),
    context_policy=session_async_compaction,
    inject_repo_map=True,
)
agent = build_coding_agent(config).session
```

The [CLI options](../README.md#choosing-a-compaction-policy) select a policy at assembly time. A prompt is one user submission. Each model request inside that prompt starts a new turn. A host that uses `session` must keep the same `AgentSession` and event loop alive between prompts. Call `await agent.aclose()` in a `finally` block when the session ends.

| Policy | CLI flag | Draft lifetime |
| --- | --- | --- |
| `compaction_only` | `sync` (default) | Summarize inline when the estimated size exceeds the compaction threshold. |
| `async_compaction` | `request` | Overlap a draft with work in this prompt. Release unused drafts at prompt end. |
| `session_async_compaction` | `session` | After a successful final reply, keep a valid draft or start one if the last reply crossed the prefetch threshold. |

`context_policy=None` omits `ContextGovernanceHook`. A custom sync or async callable receives a `ContextTurn` and returns `None` to keep the incoming view or a sequence of messages for this request. Preserve tool call/result pairs. `await turn.compact()` requests a foreground summary. `await turn.prefetch(resident)` delegates to the session when the callback is available. The built-in async policies fall back to the synchronous policy when it is absent. Install temporary message injection after governance (priority greater than 20) so a refresh preserves it.

### Following a draft across prompts

The [threshold helpers](../src/stratum/context/compaction.py) use the smaller of the model window and any configured cap. The coding harness sets `guard_window=True` and `target_ratio=0.35`. A directly constructed `CompactionSettings()` leaves these options off. The following example uses `--max-context-tokens 272000` with a model that supports at least that many tokens and the CLI's default output reserve of 16,384.

| Boundary | Example | Decision at the next request |
| --- | ---: | --- |
| Prefetch `P = H * 15 // 16` | 204,000 | At or above `P`, the async policies may snapshot the branch and start a draft. The current request keeps the existing view. |
| Compaction `H = min(int(window * ratio), S)` | 217,600 | Strictly above `H`, commit a ready, valid draft. A jump past `H` without a draft triggers foreground compaction. |
| Safe input `S = window - output_reserve - window // 50` | 250,176 | With a pending draft above `H`, continue on the old view below `S`. At or above `S`, wait for the remaining work. The final request check can also reject an oversized projection. |

The default ratio is 80% through 384,000 tokens, 75% through 512,000 and 65% above that. The [evaluation presets](../evals/configs.py) use different reserves. For example, the guarded 272K presets reserve 34,000 tokens, so their safe input limit is 232,560. The 128K presets use 131,072 tokens, while 200K and 272K use decimal thousands.

1. When [BackgroundCompaction.before_turn](../src/stratum/agent/background.py) starts a draft, the foreground captures an ordered branch snapshot, its depth, last entry ID and navigation version. The background worker calls `ContextEngine.generate_summary()` on that snapshot. A finished worker has no authority to change the active leaf.
2. The foreground checks that the original branch is still a prefix, that every added entry is a message and that navigation, model, summary settings, registry, system blocks and tool schemas still match. It checks again after waiting. A successful commit appends a single `CompactionEntry` to the **current** leaf.
3. `SessionManager.active_view()` starts the retained segment at `first_kept_entry_id`. This includes the recent messages in the snapshot and all messages added since, including a follow-up from the user. Replaying the active view once preserves their order and avoids duplicating the new messages.

The retained history budget accounts for growth while the worker runs. `recent_budget()` subtracts fixed prompt tokens, a possible refreshed map, up to 1.5 summary output budgets and the space between `P` and `S` from the target size. It clamps the result to `[0, keep_recent_tokens]`. A valid cut keeps tool calls paired with their results. The 35% target is an estimate, since the nearest valid cut and the actual new messages can change the final size.

### Recovery and user feedback

| Situation | Runtime behavior |
| --- | --- |
| A follow-up arrives during an idle draft | The session accepts the new user message and runs the same checks before the first model request. A draft below the compaction threshold can remain pending even when ready. |
| The draft fails or produces no summary | When the foreground needs the draft, discard it and attempt synchronous compaction once. A synchronous error propagates through `before_turn`. An absent safe cut leaves history unchanged. |
| Branch, model, policy or tool configuration changes | Invalidate the draft or reject it at validation. When the session is idle, manual `/compact` closes the outstanding draft before summarizing the current branch. A prompt and an external manual compaction cannot run concurrently. |
| Cancellation, failed prompt or shutdown | `session` carries a draft only across successful prompts. The CLI signals cancellation and allows 250 ms for the producer to exit. `AgentSession.aclose()` drains foreground and background summaries. Drafts live only in memory. |
| A tool returns a large result | [ToolOutputBudget](../src/stratum/context/window.py) divides available headroom among the calls, with a per-turn and per-call cap. The store keeps the original result and a stable preview for the model. `session_recall` can retrieve original text when installed. |
| A single follow-up plus fixed instructions and tools exceeds the input limit | `AgentSession.prompt()` checks the new message before persisting it. The CLI prints an error and accepts a shorter follow-up. |
| The first full request or its summary exceeds the window | [SessionManager.stage_prompt](../src/stratum/session/store.py#L314) makes the input visible to the policy in memory. If a local window check raises `ContextWindowError`, `finish_pending_prompt(rejected=True)` restores the previous leaf and removes the unsent input and any staged summary. Reported summary usage survives in `detached_usage`. An oversized manual summary returns HTTP 400 and releases the session. |
| A later tool turn or fallback model has less room | Once the first full request passes `guard_request()`, its input and summaries are persisted. A later window error preserves those entries and any tool results. The [retry layer](../src/stratum/ai/retry.py) checks the request against each fallback window, skips candidates that cannot fit it and caps the output budget for the selected model. |

The [CLI](../src/stratum/cli/main.py) observes `AgentSession.waiting_for_compaction`. A foreground wait of about a second brings up a transient status. During an interrupted tool batch, the loop persists completed results in call order and marks any missing results as interrupted. Check the workspace before retrying an operation that may have changed files.

### Task recovery

Each task uses the first user entry ID as its `run_id`. The user record includes the initial status and budget. Later `run` records, `navigation` records, checkpoints and subtask metadata stay outside the message tree. A pending input that passed its individual size check has a temporary `.jsonl.pending` file during the first full context check. A rejected request drops it. After a crash the loader accepts it only for the same session, log position and branch. It ignores an invalid unterminated JSONL tail, then trims it on the next append. A malformed complete line fails loading.

| Last observed event | On opening the session | Next action |
| --- | --- | --- |
| User stopped execution | `paused` | Continue with corrections or abandon |
| Process exited while running or provider failed | `interrupted` | Check the workspace and unresolved calls |
| A budget or stuck-loop guard fired | `budget_exhausted` | Explicitly raise the exhausted threshold or abandon |
| Successful final answer or explicit abandonment | `completed` or `cancelled` | Start a new task |

`AgentSession.resume()` builds a new turn with the goal, uncertain tools, domain checks, child progress and optional instructions. Coding verifies managed file fingerprints. The runtime reconstructs spend from original entries, including those hidden by compaction, reported discarded usage and recorded child usage. Time spent paused is excluded. A hard crash loses time after the last persisted boundary and any usage yet to be reported. Background drafts are transient. Only committed summaries can be used after restart.

Multi-call batches journal returned results before the whole batch finishes. Recovery pairs these with the original calls in order and inserts explicit error results for missing outcomes. It never directly executes recorded calls. An interrupted operation may already have taken effect. The coding guard requests confirmation for subsequent calls of the same potentially mutating tool during the resumed run. Different tool names can cause equivalent effects, so inspect external state before continuing. The check does not provide exactly-once execution. Rollback checks the target paths and fingerprints before modifying files. Multi-file rollback can itself be interrupted by an OS error or crash.

Persistent child sessions use `<parent>.children/<run_id>.jsonl`. The coordinator can pass `resume_id` to `delegate_task` for an unfinished child of the same role. Child tools retain the role allowlist and parent checkpoint manager. Completed children cannot be resumed. New in-memory sessions have no cross-process recovery.

Saved settings exclude API keys, custom endpoint URLs and pending approval decisions. Reopen a session from its original workspace.

### Usage and observability

`AgentSession.cumulative_usage()` counts assistant messages, compaction summaries and branch summaries on the active branch. It includes usage already reported by a pending draft. After commit, the entry owns that usage. When a draft is discarded, the JSONL store keeps its reported usage in `detached_usage` outside the conversation tree. Restoring it leaves the active leaf unchanged. `include_subagents=True` adds the shared ledger once. Per-run cost and token limits count newly appended summaries during turn preparation before the next model request. Replaying older entries is free. The [restricted context experiments](../evals/results/restricted_context/SUMMARY.md) separate input peaks, input plus output, summary usage, and verified retrieval.

Strict `max_cost_usd` or `max_total_tokens` budgets disable speculation. The summarizer serializes a separate transcript with `cache_retention="none"`. The provider can still report cached input. Use the returned usage to calculate cost, including drafts that were never committed.

| Trace event | What to check |
| --- | --- |
| `context_prefetch` | `started` marks a snapshot. `idle=true` identifies work started between prompts. A `discarded` event records the reason and reported usage. |
| `context_compaction` | Compare `tokens_before`, `tokens_after` and `recent_budget` to detect repeated compaction. `background_ms` measures the worker lifetime. `foreground_wait_ms` measures the time the foreground spent waiting. `ready_at_commit` describes readiness when the foreground attempted to commit. |
| Summary details on `context_compaction` | Match `summary_prompt_tokens`, `summary_output_tokens` and `summary_stop_reasons` by position. One commit can cover two model calls when a turn is split. Inspect `summary_truncated` for a segment stopped by the output limit. Older traces may lack these fields. |
| `tool_output_guard` | Find the original result by entry ID and compare its size to the model preview. |

### Interpreting long-session evaluations

The [reproduction commands](../README.md#evaluating-long-sessions) cover five experiments. Each answers a different question.

1. [Recorded session replay](../evals/replay_sessions.py) simulates request timing and estimates history growth from recorded messages and provider usage. `ready_rate` counts drafts ready on the **first** threshold crossing among crossings with a draft. A draft can finish later while the old view still fits. `--verify-runtime` additionally checks multiple switches and tool pairs in two 128K prefixes using local models. The timing model cannot measure live rate limits or task correctness.
2. [Summary-only replay](../evals/live_summary_replay.py) uses recorded main replies and tool results with controlled delays. `--live` sends only summary requests to the provider. Compare `summary_ms`, `overlap_ms` and `foreground_wait_ms`. A matched keyword can survive in a truncated summary, so inspect `stop_reason` alongside `anchors`.
3. The [follow-up probe](../evals/resident_probe.py) reuses one recorded history. `--live` generates both the summaries and the answers. Compare `gap_ms`, `foreground_wait_ms` and `first_text_ms` in the [two runs](../evals/results/long_horizon/RESIDENT_PROBE.md). Each run checks that the first question survives the switch. The second run also checks that its answer appears exactly once. The `ready` case deliberately inserts a gap until the draft is ready.
4. [Resident FeatureBench sessions](../evals/resident_session.py) share history and workspace across tasks within each strategy. `first_response_ms` includes time to the first text, reasoning or tool-call event. The `grade` and `final_grade` fields show whether later changes regressed earlier work. A run with zero commits offers no evidence about post-compaction accuracy. The script checks its own soft spending limit after messages to keep prefetch enabled. `--audit` reconciles main calls, committed summaries and discarded draft usage against the JSONL traces.

5. The [live window audit](../evals/live_window.py) measures both foreground calls and summaries in three calibrated public histories. Compare `foreground_wait_ms`, `wall_ms` and the two `first_text_ms` values in the [results](../evals/results/long_horizon/LIVE_WINDOW.md). A faster first answer can leave more waiting for the next prompt.

## 2. One Unifying Design Principle: Three-Zone Context Discipline

Almost every subsystem in `stratum` follows the same cache-friendly memory rule:

- **Zone A (Static Prefix)**: immutable system instructions + deterministically sorted tool schemas (`CacheBreakpoint` #1).
- **Zone B** holds the L1 skill catalog and the optional opening RepoMap. Ordinary turns and summary commits preserve these blocks. Branch navigation or rollback can refresh the map.
- **Zone C** holds the active conversation, tool previews, loaded skills and RAG results. Compaction replaces the older part of this view with a summary and, when enabled, a new RepoMap focused on the snapshot's working files. The opening map remains in Zone B.

### Deferred tools

Use the [capability discovery plugin](../src/stratum/plugins/capabilities.py) for tools whose schemas would otherwise take up space in every prompt. The host supplies a trusted catalog and can withdraw permission between calls. Tools in `extra_tools` or `mcp_tools` stay in the public prefix. Register each name once.

```python
from stratum.plugins import CapabilityDiscoveryPlugin
from stratum.profiles import AgentProfile, assemble_agent

tools = manager.get_agent_tools()
allowed = {tool.name for tool in tools}
discovery = CapabilityDiscoveryPlugin(tools, allowed=allowed.__contains__)
profile = AgentProfile("research", "Use tools to check claims.", plugins=(discovery,))
agent = assemble_agent(profile, cwd=workspace, model=model).session
```

The host owns `manager` and its lifetime. Removing a name from `allowed` prevents subsequent execution, including after an approval wait. The model can still see the old record. Discovery cannot install Python code, start an unconfigured server, or change the host's allowed set. Child roles and workflow nodes receive neither the catalog nor the gateway from the parent. A host can supply individual static tools to a role using its normal allowlist.

1. A keyword or exact-name search returns up to four complete schemas within an estimated 4,096 tokens. The plugin appends the result as a normal tool message. A single schema above the limit must be pinned or simplified. The top-level tools and frozen Zone B stay unchanged.
2. The [Responses adapter](../src/stratum/ai/providers/openai_compat.py) translates the search pair to `tool_search_call` and `tool_search_output` for DeepSeek Flash. The other adapters use a fixed gateway. The original call ID, name and arguments survive serialization so the provider sees a consistent history.
3. The router validates the target against the **current request history**, the registered schema, JSON Schema arguments and current permission. A search and invocation in one batch cannot use each other's results. A missing, clipped or outdated definition requires a new search. [The loop](../src/stratum/agent/loop.py) sends the real target and its arguments through the existing policy, preparation, execution and trace path. `resolved_name` preserves the recovery target across a crash.
4. At summary commit, `HistoryContributor` checks the retained messages including calls made while an asynchronous summary was running. If a retained call depends on an earlier search, it carries the most recently used matching definitions within an estimated 2,048 tokens. The projected search pair follows the summary. The stored conversation and billing records stay unchanged. Other definitions can be found again through search.

The [offline audit](../evals/capability_prefix.py) repeats four demo-server schemas across 50 namespaces and scripts two requests for different tools after a 400,000-character input. It checks serialized top-level tools, system instructions and the complete previous message sequence at every transition. Dynamic Top-1 knows the correct tool in advance. The hybrid group pins the first tool. Counts include the search turns.

| Protocol | Strategy | Initial tools (UTF-8 bytes) | Model requests | Prefix changes |
|---|---|---:|---:|---:|
| Chat Completions | All static | 53,961 | 4 | 0 |
| Chat Completions | Dynamic Top-1 | 314 | 4 | 1 |
| Chat Completions | Stable gateway | 656 | 6 | 0 |
| Responses | All static | 51,361 | 4 | 0 |
| Responses | Native search | 291 | 6 | 0 |
| Responses | One pinned + native search | 591 | 5 | 0 |

These figures describe compact JSON produced by the adapters. They exclude provider-side tokenization, server cache eviction, model selection accuracy and actual billing. Use provider usage and time-to-first-token measurements to assess live performance.

## 3. Key Architectural Invariants

1. **Append-only tree session history (`stratum/session/store.py`)**
   - Every message, compaction, model change and branch summary is an immutable entry linked by `parent_id`. Compaction preserves the original history on disk.
   - The store can still read `EpochCollapseEntry` records from older sessions. Observation masking and its cost gate are isolated in [historical evaluation controls](../evals/legacy_masking.py).
2. **Error-as-data LLM stream contract (`stratum/ai/`)**
   - All adapters (`openai-completions`, `openai-responses`, `anthropic-messages`, `google-genai`) expose `ProviderAdapter.stream() -> AssistantEventStream`.
   - HTTP/network errors and cancellations never raise uncaught exceptions into the agent loop; they resolve to `AssistantMessage(stop_reason="error" | "aborted")`.
3. **Protocol-normalized prompt-cache accounting (`stratum/ai/types.py`)**
   - Every provider normalizes usage to `prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens` so cost and hit-rate metrics are directly comparable across OpenAI, Anthropic, and Gemini.
4. **Decoupled context pipeline (`stratum/agent/loop.py` -> `stratum/context/`)**
   - `AgentLoop` exposes `prepare_next_turn` and `build_request` callbacks. The host can change the compaction policy and prefix layout without editing the execution loop.
5. **Semantic code navigation + immediate edit feedback (`stratum/codeintel/`, `stratum/agent/hooks.py`)**
   - `tree-sitter-python` extracts class/method/function definitions and cross-file identifier references.
   - Personalized PageRank ranks modules by incoming cross-file references (boosted by active working files) and trims output strictly to `max_tokens`.
   - Under unified coding assembly, `DiffDiagnosticsHook` runs diff-scoped syntax + `ruff` checks after `write`/`edit` (for both parent and mutating `coder` subagents) and attaches `<diagnostics>` directly to tool results, eliminating wasted "edit -> run full pytest -> re-read traceback" turns. Inline tool diagnostics remain an opt-in compatibility flag for standalone tool callers.
6. **Standalone Single-Writer Hybrid RAG MCP Server (`stratum/rag/mcp_server.py`, CLI `stratum-rag-mcp`)**
   - The agent accesses the knowledge store through MCP tools. `AgentSession` never opens `knowledge.sqlite` directly.
   - `RagMCPServer` owns `knowledge.sqlite` exclusively in its own process, serving `docs_index`, `docs_list`, `docs_search`, `docs_read`, and `docs_delete` over JSON-RPC 2.0 `stdio` with both LLM-friendly `content` text and typed `structuredContent` JSON (reusable by `stratum`, Cursor, or Claude Desktop).
   - Internally chunks Markdown/PDF by structure (keeping register tables and fenced blocks intact with breadcrumbs) and fuses SQLite FTS5 BM25 (`tokenchars '_-'` + CJK bigrams) with optional `OpenAICompatEmbedder` (`/v1/embeddings`) cosine similarity via RRF.
7. **Local resilience, policy guard, and file recovery (`stratum/ai/retry.py`, `stratum/agent/budget.py`, `stratum/policy/`, `stratum/recovery/`)**
   - The main agent has no default turn limit in the CLI or evaluations. An explicit `BudgetConfig.max_turns` takes priority over the optional session limit. `evals.runner` accepts `--max-turns` and defaults to `--task-timeout 180` seconds. `evals.resident_session` defaults to `--timeout 1200` seconds per prompt. Subagents retain their role budgets.
   - Cancellation, repeated failing tool calls (`stuck_loop`) and configured time, token, cost and tool-call budgets can still stop a run. Transient `429`/`5xx`/network errors use bounded exponential backoff with optional fallback models.
   - Workspace path confinement, secret-file blocking (`.env`, `*.pem`, `*.key`), dangerous shell deny rules, and HITL confirmation callback.
   - `CheckpointManager` captures pre-mutation bytes and post-write fingerprints bound to session entries. `/rollback <entry_id>` checks for conflicts, restores files in reverse order and moves the active branch head.
8. **Three-level progressive Skill loading (`stratum/skills/`, `stratum/tools/skills.py`)**
   - Level 1: scans `.stratum/skills/*/SKILL.md` (overriding `~/.stratum/skills/*/SKILL.md`), parses YAML frontmatter only, and freezes the sorted compact catalog into Zone B (Semi-Static) for zero cache breakage.
   - Levels 2 and 3 load full skill instructions (`skill_load`) and path-confined bundled resources (`skill_read_resource`) into Zone C on demand. The same tool preview budget and compaction policy apply to their results.
9. **Context-isolated Multi-Agent orchestration (`stratum/agent/multi_agent.py`, `stratum/tools/multi_agent.py`)**
   - `SubagentOrchestrator` spawns isolated child sessions (`explorer`, `reviewer`, `coder`) so noisy exploratory reads stay out of the Coordinator's prompt cache and only compact summaries return to Zone C.
   - Enforces least-privilege tool allowlists, strips delegation tools from children (recursion guard), fans out read-only roles concurrently under `asyncio.Semaphore`, serializes `coder` writes with `_write_lock`, and anchors `coder` file checkpoints to the parent session leaf for atomic rollback.
10. **Pluggable execution sandbox (`stratum/policy/sandbox.py`, `stratum/tools/bash.py`)**
    - `LocalRestrictedSandbox` (L1, zero-dependency): strips host secret env vars (`*_KEY`, `*_TOKEN`, `*_SECRET`, `AWS_*`, etc.), confines `TEMP/TMP` to `.stratum/tmp`, and kills whole process trees on timeout or `cancel_event`.
    - `DockerSandbox` (L2, OS-isolated): mounts only the workspace (`-v <cwd>:/workspace:rw`), disables networking (`--network=none`), drops all capabilities (`--cap-drop=ALL --security-opt=no-new-privileges:true`), and enforces memory/CPU/PID/read-only-rootfs limits with fail-closed selection (`--sandbox docker`).
11. **Standard MCP client & tool integration (`stratum/mcp/`)**
    - Implements JSON-RPC 2.0 `initialize` / `notifications/initialized` / `tools/list` (paginated) / `tools/call` over both `stdio` (sanitized env subprocess) and Streamable `HTTP` (JSON + SSE frames + `Mcp-Session-Id` persistence).
    - Loads `.stratum/mcp.json` (overriding `~/.stratum/mcp.json`) and namespaces tools as `mcp__<server>__<tool>`. The static set is sorted in Zone A. Optional deferred definitions and tool results appear in Zone C.

## Project memory across sessions

The [append-only memory design](memory-injection.md) covers the multi-turn projection, preference order and refresh boundaries.

[ProjectMemory](../src/stratum/memory.py) stores one short note per key in a workspace-local SQLite index. It reuses [KnowledgeStore](../src/stratum/rag/store.py) for atomic replacement, BM25 ranking, optional vector search and deletion. The host controls promotion of candidates into the project index. Document RAG has a separate database and lifecycle.

The SDK host owns the store lifetime. Include [MemoryPlugin](../src/stratum/plugins/memory.py) in `extra_plugins` and keep the store open until the agent closes.

```python
from contextlib import closing
from pathlib import Path

from stratum.agent import CodingAgentConfig, build_coding_agent
from stratum.ai import ModelSpec
from stratum.memory import ProjectMemory
from stratum.plugins import MemoryPlugin


async def ask(cwd: Path, model: ModelSpec, question: str):
    with closing(ProjectMemory(cwd)) as notes:
        config = CodingAgentConfig(cwd=cwd, model=model, extra_plugins=[MemoryPlugin(notes)])
        agent = build_coding_agent(config).session
        try:
            return await agent.prompt(question).result()
        finally:
            await agent.aclose()
```

Call `notes.save(key, text)` to add or replace a note of up to 1,000 characters. `notes.keys()`, `notes.search(query)` and `notes.forget(key)` support inspection and removal. Deleting a note leaves prior transcripts and model responses intact.

The hook uses the first 2,000 characters of a new user prompt. It retrieves up to three whole notes within 512 estimated tokens by default, including the wrapper. The original user message stays in the session. After the window guard accepts the request, the hook saves the reference events in SQLite by session, compaction ID and message ID. It replays only visible anchors and revalidates them across tool calls. A regular update appends a replacement event. An expiration appends a revocation when possible. Forgetting deletes the associated reference events. Tool loops or tight budgets can force removal of obsolete blocks. The read-only `memory_search` tool returns up to five matches as an actual tool result, which is part of the transcript.

Pass a `RankingPolicy` to `ProjectMemory(..., ranking=...)` to tune the bounded adjustment to reciprocal rank fusion. The default decay term has a 90-day half-life and a maximum penalty of 12%. Explicit use and verification feedback can boost a candidate by up to 4% and 10% respectively. Call `notes.feedback(key, version=note.version, verified=True)` after independent verification. Omit `verified` to record effective use. Retrieval alone has no effect on either counter. Updates reset feedback.

The CLI keeps memory retrieval local even when `--embed-model` is set for documents. SDK hosts can pass `ProjectMemory(cwd, embedder=...)` to enable vector search fused with BM25. The embedding service receives saved notes and query text. Use the same embedding model for writes and searches. Save existing keys again to populate or refresh their vectors after a model change.

### Local extraction, review and retention

The CLI passes the latest `AgentEndEvent.messages` to `notes.suggest(messages)` after a completed Build Mode prompt. SDK hosts can pass the messages returned by `await agent.prompt(...).result()` after checking for a completed run. The plugin handles retrieval independently of this review step.

With `--memory-semantic` the CLI also feeds [SemanticBatch](../src/stratum/memory_semantic.py) up to 600 characters per user request and final answer. Batches run on the current model without tools. A separate usage record accounts for the call. A workspace revision captured when the batch starts prevents delayed candidates from replacing a newer write or reviving a forgotten key. Switching models, navigating branches and rolling back discard queued evidence.

[Extraction rules](../src/stratum/memory_extraction.py) recognize single-line Chinese and English conventions, explicit requests such as `记住 tests: 测试命令是 python -m pytest -q`, and allowlisted test commands with successful shell metadata. The extractor ignores assistant prose, command output, multi-line prompts and some common secret patterns. The filter is heuristic. Check suggestions for sensitive data before saving. The CLI scans only the finished prompt's new messages, so restarting a session does not replay previous suggestions.

`notes.pending()` returns candidates and the active note each would replace. The latest candidate per key stays in process memory. `notes.reject(key)` dismisses it. `notes.accept(key)` checks the reviewed state again in a SQLite write transaction. If another local session changed the note, or its deadline passed, the stale candidate is discarded. The index, note source, and expiration metadata are updated together. Earlier notes without metadata are treated as manual entries without expiration.

`notes.save(key, text, ttl_seconds=3600)` sets a one-hour lifetime. `notes.update(key, text)` and accepted changes preserve the current deadline. `notes.expire(key, seconds)` changes it, and `notes.expire(key, None)` removes it while the note is active. Lookups filter expired keys before BM25 and vector candidate limits. `notes.prune()` removes expired rows from the index and metadata. Retention applies to the project index only. SQLite deletion does not guarantee secure erasure.

The [offline evaluation](../evals/memory.py) reports key extraction accuracy, Recall@3, MRR@3, unrelated queries with hits, and lifecycle checks. It uses synthetic prompts with a single expected key per positive query. It exits unsuccessfully on a top-ranked mismatch or failed check. It measures local keyword retrieval and extraction, independently of model answer quality or embedding providers.

## 4. Harness Upgrade: Lazy Discovery, Shared Resources, Explicit Experts & Supervision

To support general-purpose tasks and multi-domain specialization without bloating the kernel or first-turn prompt prefix, Stratum extends the layered architecture with five orthogonal subsystems while keeping `CodingProfile`, `mcp_loading="static"`, CLI defaults, Web defaults, and JSONL sessions backward-compatible (see [docs/harness-migration.zh-CN.md](harness-migration.zh-CN.md)).

### 4.1 Unified On-Demand Capability Discovery & Lazy First-Use Initialization

[CapabilityRegistry](../src/stratum/plugins/capabilities.py) unifies deferred tools, lazy factory-backed plugins (`LazyCapability`), L1/L2/L3 skill metadata (`SkillCapabilityEntry`), and lazy MCP servers (`LazyMCPServerSpec`, supporting both manifest-driven tool discovery and server-first connection) under a single BM25 index and four explicit lifecycle states (`installed` -> `discoverable` -> `initialized` -> `loaded_in_context`):

- **Minimal General Entry Point ([profiles/general.py](../src/stratum/profiles/general.py))**: `build_general_agent` / `AgentFactory.build_general` keeps only `read`, `search_capabilities`, and `invoke_capability` (plus host-pinned tools) resident in Zone A.
- **Singleflight & Fail-Closed Guards**: Concurrent first-use calls serialize behind per-capability / per-server `asyncio.Lock` gates (`MCPManager.ensure_connected`), rolling back failed or cancelled startups so later retries stay clean. If a lazily initialized tool escalates `side_effect` (e.g. declared `read_only` but initializes as `mutating`) or mutates its schema past validation, invocation fails closed.
- **Policy & Governance Parity**: `_LazyToolProxy` carries declared `side_effect` and parameter schemas before initialization so `WorkspacePolicyGuard`, Plan Mode, and approval callbacks execute *before* starting any lazy factory or MCP subprocess.

**Measured First-Turn Tool Definition Footprint & Lazy Launch Counts**

Measured offline in an isolated temporary workspace on `openai/gpt-4.1` via compact UTF-8 JSON serialization of `tools` produced by `build_completions_payload` and `build_responses_payload` (with local `stratum.mcp.demo_server` stdio manifest attached to the General Agent, plus 11 lazy built-in capabilities = 15 discoverable entries):

| Entry Point | Resident Tools | `openai-completions` `tools` (UTF-8 bytes) | `openai-responses` `tools` (UTF-8 bytes) |
|---|---|---:|---:|
| `CodingProfile` (`build_coding_agent`) | 12 (`read`, `write`, `edit`, `grep`, `repo_map`, `symbol_outline`, `find_references`, `bash`, `session_recall`, `delegate_task`, `delegate_parallel`, `background_job`) | 9,444 | 9,288 |
| `build_general_agent` (`GeneralAgentConfig`) | 3 (`read`, `search_capabilities`, `invoke_capability`) | 1,183 | 1,144 |

Lifecycle verification on a 4-turn offline `FauxProvider` prompt (`search_capabilities` -> `grep` + `mcp__demo__eval_math` -> second `mcp__demo__eval_math` -> final reply):

| Checkpoint | Discoverable | Initialized Capabilities | Factory Init Count | Local `demo` MCP Process Launches |
|---|---:|---:|---:|---:|
| After assembly (startup) | 15 | 0 | 0 | 0 |
| After `search_capabilities` only | 15 | 0 | 0 | 0 |
| After 1× `grep` + 2× `mcp__demo__eval_math` | 13 | 2 (`grep`, `mcp__demo__eval_math`) | 2 (`1` each) | 1 (reused on 2nd call) |

### 4.2 Centralized Resource Management (`stratum.resources`)

[ResourceManager](../src/stratum/resources/manager.py) scans and manages shared Skills, MCP servers, and Plugins with deterministic precedence (`project > user > builtin`), never relocating existing user files:

- **7-State Diagnostics**: Classifies every declared dependency as `ready`, `not_installed`, `version_conflict`, `unconfigured`, `auth_required`, `disabled_by_policy`, or `unavailable`, using zero-dependency SemVer evaluation ([semver.py](../src/stratum/resources/semver.py)).
- **Preview-First Transactional Installation**: `plan_install()` produces a pure preview (`reuse`, `install`, `update`, `conflict`, `manual`, `blocked`); `apply_plan(..., confirmed=True)` enforces path confinement, symlink/secret blocking, SHA-256 integrity verification ([security.py](../src/stratum/resources/security.py)), and full filesystem rollback on partial failure.
- **Reference Tracking & Safe Cleanup**: `.stratum/resources.lock.json` tracks consumer references (e.g. `expert:architect`, `expert:urban-analyst`) without secrets. Uninstalling an expert removes only its reference; `prune_unreferenced()` explicitly cleans only zero-reference managed resources while preserving user-managed assets.

### 4.3 Explicit Expert Profiles (`stratum.experts`)

[ExpertManager](../src/stratum/experts/manager.py) and [ExpertSessionController](../src/stratum/experts/controller.py) implement declarative, explicit-only expert presets (`profile.yaml` + `PROFILE.md`):

- **Strict Package Validation**: Rejects bundled `SKILL.md`, `skills/`, executable `*.py`, `mcp.json`, MCP launch keys (`command`/`args`/`url`), embedded secrets, or `activation != explicit`.
- **Explicit-Only Activation**: Ordinary prompts remain a neutral general assistant. Experts activate only through explicit host actions (`--expert`, `/expert use`, leading user-input `@<expert>`, or the Web Expert Square), never from model prose, tool output, quoted text, or subagent messages.
- **Atomic Switching & Zero-Residue Restoration**: At most one active expert per session. Required dependencies are checked *before* mutating session state so failed switches leave the previous state intact. Active expert instructions mount into Zone A under `owner="expert:<id>"` and persist as branch-local `ExtensionEntry(namespace="expert")` records; reload, branch switch, and compaction restore or clear guidance and capability scope with zero permission residue.

### 4.4 Persistent Subagents & Controlled Parent-Child Channel

[ParentChildChannel](../src/stratum/agent/child_channel.py) and [SubagentOrchestrator](../src/stratum/agent/multi_agent.py) extend context-isolated delegation with persistent child sessions (`spawn_child`, `assign_task`, `steer_child`, `reply_child`, `wait_child`, `cancel_child`, `close_child`):

- **Strict Parent-Child Topology**: Distinct `agent_id`, `task_id`, `job_id`, and `message_id`. Children may only emit `result`, `blocked`, or `finding` to their runtime-bound parent via `ReportParentTool`; forged recipients, cross-session delivery, sibling messaging, broadcast, nested delegation, and `search_capabilities`/`invoke_capability` bypasses are rejected by the runtime.
- **Safe Delivery & Recovery**: Messages filter by active branch, deduplicate by `message_id`, enforce queue caps, wake waiters via `asyncio.Event` without polling, and persist atomically to `<parent>.children/channel.json` for file-backed sessions (marking in-flight tasks `unknown` after restart; in-memory sessions stay process-local). Idle sessions do not trigger paid inference unless the host opts into bounded `auto_wake_on_child_done`.

Each persistent child can have one outstanding blocking question. A concurrent question receives an actionable tool error. The reply identifies the original message and task. Reply, timeout and cancellation retire that question. The runtime acknowledges accepted assignments and synchronously delivered results so repeated tasks do not consume pending queue capacity.

### 4.5 Independent Supervision, Timeouts & Managed Process Isolation

[TaskSupervisor](../src/stratum/agent/supervisor.py), `ProgressTracker`, and `ManagedProcessRunner` govern execution independently of LLM turns with injectable clocks:

- **Liveness vs. Forward Progress**: Separates `heartbeat()` from `progress()`, distinguishing `waiting_slot`, `waiting_approval`, `waiting_parent`, `running`, `stalled`, `failed`, `timed_out`, `cancelled`, and `unknown`.
- **Independent Timeouts & Safe Retries**: `AgentLoop` enforces independent `llm_timeout_sec` and `tool_timeout_sec`. `TaskSupervisor` retries only explicitly safe/idempotent work with bounded backoff; mutating timeouts, unresponsive cancellations past grace period, and crashes settle to `unknown` with a `reconciliation_id` and `reconcile()` hook—never blindly replaying uncertain side effects.
- **Process-Isolation Boundary**: Async cancellation handles cooperative coroutines; work that can block the event loop or spawn external trees runs through `ManagedProcessRunner` in an isolated OS process group (`taskkill /F /T` on Windows, `os.killpg` on POSIX), ensuring timeout/stall/cancel/`aclose` leaves zero orphan processes. In-process supervision explicitly cannot forcibly preempt arbitrary C-extension or uncooperative third-party threads without process isolation.

Every orchestrator uses independent supervision. The default task deadline comes from `default_wall_time_sec` (180 seconds) unless the host supplies `SupervisionConfig.task_timeout_sec`. Tool timeouts use the actual timeout context to distinguish an upstream exception from expiry of the framework deadline.

Cancellation signals the worker and waits up to `cancel_grace_sec`. An interrupted write without a confirmed result and an unresponsive worker both require reconciliation. The task retains all unresolved tool IDs in `reconciliation_ids`, with the first ID available as `reconciliation_id`. The latest persistent task record is stored with the child binding. Opening the file session restores the pending outcome. The host verifies all effects before calling `orchestrator.supervisor.reconcile(task_id, succeeded=...)`. The verified status is saved without replaying the task.

### 4.6 Local Web Expert Square & Shared Resource Hub

[web/src/Experts.tsx](../web/src/Experts.tsx) and [src/stratum/web.py](../src/stratum/web.py) integrate a searchable, tag-filterable Expert Square and Shared Resource view into the local Web UI. All mutating operations (`expert_install`, `expert_create`, `expert_import`, `expert_export`, `expert_uninstall`, `resource_prune`) respect Plan/Build Mode gating and the existing loopback host/origin restrictions. Web sessions keep external MCP disabled by default (`allow_external_mcp=False`, opt-in via `--allow-external-mcp`) in alignment with the local Web security boundary, and dynamically mount expert-required skill tools (`skill_load`, `skill_read_resource`) into the active session when an expert is summoned (releasing them cleanly on exit).

The Web client sends the displayed `plan_id` with its confirmation. The host recomputes the fingerprint from the expert manifest, selected options, and plan items including source, version, permissions, and package digest. A mismatch returns a fresh preview with `applied=false`. The installer checks the candidate digest again before applying the operation. An opted-in Web host refreshes changed MCP servers and updates the live tool catalog, reusing unchanged connections. Host restrictions on skill loading are checked during preview, activation, and session restoration.
