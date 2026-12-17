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
