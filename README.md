# Stratum

Stratum is a Python SDK for building agents that can resume long-running tasks after an interruption. It manages model calls, tool execution, session history and context compaction.

Applications can combine planning, workflows, background tasks and multi-agent delegation through plugins. The included coding CLI shows how to put these capabilities together.

## Quick start

With Python 3.12 or later, run these commands from the repository root.

```sh
python -m pip install -e .
stratum --help
```

See the [architecture overview](docs/architecture.md) for how the kernel, plugins and profiles work together.
