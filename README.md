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
