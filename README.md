# Stratum

Stratum is a Python SDK for building agents that can resume long-running tasks after an interruption. It manages model calls, tool execution, session history and context compaction.

Applications can combine planning, workflows, background tasks and multi-agent delegation through plugins.

## Official example · Coding Agent

The `stratum` CLI runs the [Coding Agent](src/stratum/profiles/coding.py), the SDK’s reference application. It can explore a repository, propose changes, edit files and run tests.

With Python 3.12 or later, run these commands from the repository root.

```sh
python -m pip install -e .
stratum --plan --cwd .
```

Set `OPENAI_API_KEY` for the default model before sending a prompt. In Plan Mode, try asking “Where does the CLI assemble the coding agent? Trace the calls from the entry point.” Use `/build` when you’re ready to allow edits and shell commands.

Basic tests with a simulated model cover the Coding Agent’s tool calls, file edits and session reloads.

See the [architecture overview](docs/architecture.md) for how the kernel, plugins and profiles work together.

## Local Web UI

The [React and TypeScript frontend](web/) connects to the coding profile over a loopback WebSocket. From a source checkout, install the Python web extra and build the browser assets once.

```sh
python -m pip install -e ".[web]"
npm --prefix web ci
npm --prefix web run build
python -m stratum.web --cwd .
```

Open [the local workspace](http://127.0.0.1:8765). Set your provider's API key in the server environment before launch. Settings shows which environment variables are available. Select a model before sending a task. Use `@` to insert a relative path, Enter to submit and Shift+Enter for a newline. The model can request file contents with its tools.

Click the project name in the header to open a subdirectory, switch back to an open project, or choose a trusted folder with the native picker (requires a desktop and Tk). The server remembers opened folders until it exits. To make other projects available at startup, add one `--workspace PATH` per directory. Each tab keeps its own project on refresh. Finish or stop the current task before switching. Switching starts a new connection in Plan Mode and discards unsent drafts, pending suggestions and temporary keys. Saved chats, memory and indexes stay in the original project.

New and reopened chats start in read-only Plan Mode. Build Mode permits edits and local commands. Only commands flagged by the workspace policy prompt for approval. Use a trusted workspace and keep the service local. It has no separate user authentication. The web host accepts one running task at a time and requests cancellation on disconnect. Reopen a saved chat from the sidebar to continue it. Sessions live in `.stratum/sessions/`.

Workspace settings persist in browser storage per project and apply on the next prompt. Choose reasoning effort, context cap and compaction policy, task turn limit, tool concurrency, diagnostics, subagents, skills, repo map and local or network-disabled Docker execution. Docker mode fails closed. The built-in provider catalog also accepts temporary keys over the loopback connection. They override the provider environment variable for that connection only and are excluded from preferences and session settings. The status indicator reports key presence, not a successful API call.

In Workspace Settings → Model Services, add a trusted provider, choose the protocol, enter the base URL and register one or more model IDs. OpenAI-compatible services can optionally load IDs from the models endpoint. For Chat Completions and Responses, include the API version prefix when required by the server. For Anthropic, the adapter adds the v1 messages path. For Gemini, include the API version in the base URL. Set the context window, maximum output and reasoning or image capabilities per model. Save the service, then select a model and save the workspace settings to use it by default.

The browser stores custom profiles per project without API keys. Enter a dedicated temporary key per service when connecting. Changing the address or protocol clears the old key. Remote endpoints require HTTPS. OpenAI-compatible servers on loopback can use HTTP and opt into anonymous requests. The connection test sends a short prompt without project data or tools and may incur provider charges. It verifies a streaming response. Tool support and billing accuracy require separate checks. Custom model pricing is unspecified.

Project memory and RAG are opt-in for the agent. Build Mode permits manual note edits, suggestion review and indexing individual project documents (Markdown, text or PDF up to 20 MiB). Semantic extraction makes extra model calls. Pending suggestions expire on disconnect. The bundled RAG MCP server exposes read-only tools to the Web agent. External MCP servers are disabled by default in Web. Start the host with `--allow-external-mcp` to enable configured servers for trusted workspaces. A running Web session refreshes its MCP tools after a confirmed installation.

Open run details to inspect the plan, token usage, cache hit rate and files tracked by the agent. Historical sessions show the saved plan and persisted branch usage. Live context metrics refresh after a turn. To update the frontend during development, run `npm --prefix web run watch` and refresh the browser after a rebuild.

## Project memory

Start `stratum --memory --cwd .` on each launch to reuse notes across sessions, including when using `--resume`. The CLI stores notes in a workspace-local SQLite file. Retrieval and rule-based extraction run locally. You can also pass `--rag` to search a separate collection of indexed documents.

After a successful prompt in Build Mode, the CLI suggests notes for explicit requests such as `Remember tests: Run unit tests with python -m pytest -q`, recognized project conventions, and a small set of successful test commands. Review a suggestion before storing it.

```text
/memory pending
/memory accept tests
/memory show tests
```

Use `/memory reject tests` to dismiss a suggestion. Pending suggestions disappear on exit. To save a note directly, use `/memory save tests Run unit tests with python -m pytest -q`. Exit, start a new session in the same workspace with `--memory`, and ask “How do I run unit tests?”

Each new request can add up to three matching notes within 512 estimated tokens. Earlier references replay in their original positions on the active branch. Changes and expiration notices take priority over new matches. The agent can also call the read-only `memory_search` tool. See the [memory design](docs/memory-injection.md) for cache and compaction behavior.

For optional semantic extraction, use `stratum --memory-semantic --cwd .`. This enables project memory and sends excerpts of eligible Build prompts and final answers to the current model in a separate call. It runs after six eligible prompts by default or when a compaction commits. Change the interval with `--memory-batch-size`. Only the last twelve eligible pairs are retained in the batch. Review suggestions with `/memory pending`. Standard `--memory` makes no extraction calls.

| Command | Effect |
| --- | --- |
| `/memory list` | List active keys. |
| `/memory search tests` | Search active keys and text using local full-text search, including Chinese bigrams. |
| `/memory update tests Run unit tests with uv run pytest` | Change an existing note and preserve its deadline. A direct `save` replaces the note and resets its deadline. |
| `/memory expire tests 7` | Stop retrieving this note in seven days. Use `never` to clear a deadline before it passes. |
| `/memory prune` | Delete expired notes and their index entries. |
| `/memory forget tests` | Immediately remove a note and any local suggestion for that key. |
| `/memory forget-sensitive tests` | Also filter exact copies of available note text in future model messages and summaries while memory is enabled. |
| `/memory used tests` | Mark effective use of the current version for ranking. |
| `/memory verify tests` | Record independent verification and refresh the ranking age. |

Plan Mode allows inspection only. Notes are stored in plaintext in `.stratum/memory.sqlite`. Matching notes can be sent to the configured chat model. Keep secrets out of notes. Forgetting a note leaves previous chats and responses intact.

Sensitive forgetting stores lengths and SHA-256 fingerprints in the project database. It also filters matching text in new requests, including other sessions with memory enabled. It cannot catch paraphrases or partial quotes, erase session logs, or retract earlier model calls. Resuming without memory disables this filter.

Run `python -m evals.memory` from the repository root for an offline regression report. The evaluation creates temporary workspaces and needs no API key.

## General Agent, Explicit Experts & Shared Resources

In addition to the default Coding Agent, Stratum provides a lean general-purpose entry point with on-demand capability discovery, centralized resource management, and explicit Expert Profiles:

- **Minimal General Entry Point**: Start with `stratum --general --cwd .` (or `AgentFactory.build_general(...)` in Python). By default, only `read`, `search_capabilities`, and `invoke_capability` stay in the first-turn tool schema; built-in tools, skills, and MCP servers initialize lazily on first authorized use.
- **Explicit Expert Profiles**: Expert presets declare instructions (`PROFILE.md`) and shared resource dependencies (`profile.yaml`) without bundling skills, code, MCP launch configs, or secrets. Ordinary chat stays a neutral general assistant—experts activate only via explicit user action (`--expert <id>`, `/expert use <id>`, leading `@<expert>`, or the Web Expert Square).
- **Centralized Shared Resources**: Skills, MCP servers, and plugins are inspected and managed centrally (`project > user > builtin`) with 7-state diagnostics, dry-run install plans, explicit confirmation, transactional rollback, and reference tracking (`/resources list`, `/resources prune`).
- **Examples & Web Expert Square**: Try the bundled zero-secret fixtures in [examples/experts/](examples/experts/) (`architect`, `urban-analyst`) and [examples/resource_catalog/](examples/resource_catalog/):

```sh
stratum --general --cwd . --expert-dir examples/experts --resource-source examples/resource_catalog
python -m stratum.web --cwd . --expert-dir examples/experts --resource-source examples/resource_catalog
```

See the [architecture overview](docs/architecture.md) for measured tool-schema sizes and runtime invariants, and the [harness migration guide](docs/harness-migration.zh-CN.md) for adopting lazy MCP manifests, declarative experts, persistent subagents, and process-isolated supervision without breaking existing Coding workflows.
