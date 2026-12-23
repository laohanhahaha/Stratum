"""Interactive CLI entry point for stratum."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sqlite3
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from prompt_toolkit import PromptSession
from rich.console import Console

from stratum.agent.hooks import HookExecutionError
from stratum.agent.runtime import AgentSession
from stratum.agent.types import (
    AgentEndEvent,
    AgentEvent,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from stratum.ai.pricing import MODEL_CATALOG, resolve_model
from stratum.ai.types import (
    DoneEvent,
    ErrorEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from stratum.application import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MCP_LOADING,
    AgentFactory,
    AgentOptions,
    RagOptions,
    WorkflowOptions,
    WorkspaceResources,
)
from stratum.codeintel.repo_map import build_repo_map
from stratum.experts import (
    ExpertManager,
    ExpertSessionController,
    parse_explicit_expert_command,
)
from stratum.memory import PendingNote, ProjectMemory
from stratum.plugins.workflow import run_workflow
from stratum.policy import ApprovalRequest
from stratum.resources import LocalDirectorySource, ResourceManager
from stratum.session.store import SessionManager
from stratum.tools import PlanTracker
from stratum.workflow import DEFAULT_MAX_NODES, WorkflowState


def _print_usage(console: Console, agent: AgentSession) -> None:
    u = agent.cumulative_usage(include_subagents=True)
    hit_rate = (u.cache_read_tokens / u.prompt_tokens * 100.0) if u.prompt_tokens > 0 else 0.0
    console.print(
        f"[cyan]Usage[/cyan] input={u.input_tokens} cache_read={u.cache_read_tokens} "
        f"cache_write={u.cache_write_tokens} output={u.output_tokens} "
        f"cache_hit={hit_rate:.1f}% cost=${u.cost.total:.5f}"
    )


def _print_cache_stats(console: Console, agent: AgentSession) -> None:
    report = agent.cache_report()
    console.print(
        f"[cyan]Cache Stats[/cyan] turns={report.total_turns} "
        f"prompt={report.total_prompt_tokens} cache_read={report.total_cache_read_tokens} "
        f"hit_rate={report.overall_hit_rate * 100:.1f}%"
    )
    console.print(
        f"  misses={report.miss_count} missed_tokens={report.missed_tokens} "
        f"missed_cost=${report.missed_cost_usd:.5f} "
        f"compaction_resets={report.compaction_resets}"
    )
    if report.by_reason:
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(report.by_reason.items()))
        console.print(f"  reasons: {reasons}")


def _print_context_snapshot(console: Console, agent: AgentSession) -> None:
    snap = agent.context_snapshot()
    pct = (snap.estimated_tokens / snap.context_window * 100.0) if snap.context_window > 0 else 0.0
    compact_hint = f" compact_at={snap.compaction_threshold}" if snap.compaction_threshold > 0 else ""
    console.print(
        f"[cyan]Context[/cyan] ~{snap.estimated_tokens}/{snap.context_window} tokens ({pct:.1f}%){compact_hint} "
        f"prefix={snap.prefix_fingerprint}"
    )
    console.print(
        f"  files={snap.tracked_files} modified={len(snap.modified_files)} "
        f"stale_reads={snap.stale_read_count} "
        f"compactions={snap.compactions} skills={snap.skills_discovered} "
        f"repo_map={'on' if snap.repo_map_injected else 'off'}"
    )
    if "deferred_tools" in snap.metrics:
        loaded = snap.metrics["loaded_tools"]
        console.print(f"  deferred tools in history={len(loaded)}/{snap.metrics['deferred_tools']} {', '.join(loaded)}", markup=False)


def _print_tree(console: Console, session: SessionManager) -> None:
    nodes = session.get_tree()
    if not nodes:
        console.print("[dim](empty session)[/dim]")
        return

    pending = [(node, "", node is nodes[-1]) for node in reversed(nodes)]
    while pending:
        node, prefix, is_last = pending.pop()
        branch = "└─ " if is_last else "├─ "
        marker = " [green]*[/green]" if node.entry.id == session.leaf_id else ""
        console.print(f"{prefix}{branch}[bold]{node.entry.id}[/bold] ({node.entry.type}){marker}")
        if not is_last or len(node.children) > 1:
            prefix += "   " if is_last else "│  "
        pending.extend((child, prefix, child is node.children[-1]) for child in reversed(node.children))


@asynccontextmanager
async def _compaction_status(console: Console, agent: AgentSession) -> AsyncIterator[None]:
    async def watch() -> None:
        loop = asyncio.get_running_loop()
        while True:
            while not agent.waiting_for_compaction:
                await asyncio.sleep(0.1)
            started = loop.time()
            while agent.waiting_for_compaction and loop.time() - started < 1.0:
                await asyncio.sleep(0.1)
            if agent.waiting_for_compaction:
                with console.status("正在整理上下文…"):
                    while agent.waiting_for_compaction:
                        await asyncio.sleep(0.1)

    monitor = asyncio.create_task(watch())
    try:
        yield
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor


async def _prompt_events(console: Console, agent: AgentSession, text: str) -> AsyncIterator[AgentEvent]:
    async with _compaction_status(console, agent):
        previous = signal.getsignal(signal.SIGINT)
        cancel = asyncio.Event()
        closing: asyncio.Task[None] | None = None
        try:
            if text == "/resume" or text.startswith("/resume "):
                instruction = text[7:].strip()
                limit = None
                if instruction.startswith("--limit "):
                    value, _, instruction = instruction[8:].partition(" ")
                    limit = float(value)
                stream = agent.resume(instruction, cancel_event=cancel, new_limit=limit)
            elif agent.session.run is not None and agent.session.run.resumable is True:
                stream = agent.resume(text, cancel_event=cancel)
            else:
                stream = agent.prompt(text, cancel_event=cancel)
            loop = asyncio.get_running_loop()

            def pause() -> None:
                nonlocal closing
                if not cancel.is_set():
                    cancel.set()
                    closing = loop.create_task(stream.aclose(grace=0.25))

            signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(pause))
            async for event in stream:
                yield event
            await stream.result()
        except asyncio.CancelledError:
            if not cancel.is_set():
                raise
        except (HookExecutionError, ValueError) as exc:
            console.print(str(exc), markup=False, style="red")
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
            if closing:
                await closing


def _open_session(args: argparse.Namespace, cwd: Path) -> SessionManager:
    directory = cwd / ".stratum" / "sessions"
    if args.session:
        path = Path(args.session).resolve()
    elif args.resume:
        candidates = [path for path in directory.glob("*.jsonl")
                      if not path.is_symlink() and (path.stem.startswith("cli-") or path.stem == "latest")]
        if not candidates:
            raise ValueError("No previous CLI session in this workspace.")
        path = max(candidates, key=lambda item: item.stat().st_mtime_ns)
    else:
        path = directory / f"cli-{uuid.uuid4().hex[:12]}.jsonl"
    if not path.exists():
        if args.resume:
            raise ValueError(f"Session not found: {path}")
        return SessionManager.create(str(cwd), path)
    session = SessionManager.open(path)
    if Path(session.header.cwd).resolve() != cwd:
        raise ValueError("Reopen this session from its original workspace.")
    return session


def _show_recovery(console: Console, agent: AgentSession) -> None:
    info = agent.recovery_info()
    if not isinstance(info, dict):
        return
    console.print(
        f"{info['status']} ({info['reason']}) · {info['goal'][:160]}\n"
        f"{info['turns']} turns · {info['tokens']} tokens · ${info['cost_usd']:.5f}\n"
        f"Check before retrying: {info['pending_tools']} · files: {info['files']}\n"
        "/resume [additional instructions]  /abandon (keep files and history)",
        markup=False, style="yellow",
    )
    if info["status"] == "budget_exhausted":
        console.print(f"Use /resume --limit NEW_TOTAL for {info['reason']}. Current limits: {info['limits']}", markup=False)
    for key, child in info["children"].items():
        console.print(f"{key} · {child['role']} · {child['status']} · {child['task'][:120]}", markup=False)


async def _workflow_command(console: Console, agent: AgentSession, command: str) -> None:
    if agent.hooks.get("workflow") is None:
        console.print("Start with --workflow to enable workflow proposals and execution.")
        return
    parts = command.split()
    if len(parts) == 1:
        state = WorkflowState.current(agent.session)
        if not state:
            console.print("No workflow proposal on this branch. Ask the agent to call propose_workflow.")
            return
        console.print(state.definition.model_dump_json(indent=2), markup=False)
        console.print(f"/workflow run {state.proposal_id}", markup=False)
    elif len(parts) == 3 and parts[1] == "run":
        previous = signal.getsignal(signal.SIGINT)
        cancel = asyncio.Event()
        loop = asyncio.get_running_loop()
        try:
            signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(cancel.set))
            state = await run_workflow(agent, parts[2], cancel_event=cancel)
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
    else:
        console.print("Usage: /workflow or /workflow run <proposal-id>", markup=False)
        return
    console.print(
        f"Workflow {state.proposal_id} · {state.status} · {len(state.outputs)}/{len(state.definition.nodes)} completed",
        markup=False,
    )
    for name, output in state.outputs.items():
        console.print(f"{name}\n{output}", markup=False)
    if state.error:
        console.print(f"{state.last_node} · {state.error}", markup=False, style="red")


async def _run_interactive(args: argparse.Namespace) -> int:
    async with AsyncExitStack() as resources:
        try:
            return await _interactive_session(args, resources)
        except (ValueError, OSError) as exc:
            Console().print(str(exc), markup=False, style="red")
            return 1


_MEMORY_HELP = (
    "/memory list | show <key> | search <query> | save <key> <text> | update <key> <text>\n"
    "/memory pending | accept <key> | reject <key> | expire <key> <days|never> | forget <key> | forget-sensitive <key> | prune | used <key> | verify <key>"
)

_EXPERT_HELP = (
    "/expert list | show <id> | import <dir> | check <id> | plan <id> | install <id> | use <id_or_name> | exit | status"
)


async def _expert_command(
    console: Console,
    controller: ExpertSessionController | None,
    expert_manager: ExpertManager,
    resource_manager: ResourceManager,
    prompt_session: PromptSession[str],
    line: str,
) -> None:
    parts = line.split(maxsplit=2)
    if len(parts) < 2:
        console.print(_EXPERT_HELP, markup=False)
        return
    action = parts[1].strip().lower()
    arg = parts[2].strip() if len(parts) == 3 else ""

    if action == "list":
        expert_manager.refresh()
        experts = expert_manager.list_experts()
        if not experts:
            console.print("[dim](no experts found in .stratum/experts or ~/.stratum/experts)[/dim]")
            return
        active_id = controller.active_expert.id if controller and controller.active_expert else None
        for exp in experts:
            marker = " [green]*active*[/green]" if exp.id == active_id else ""
            dep_report = resource_manager.check_dependencies(exp.dependencies, consumer_id=exp.consumer_id)
            badge = "ready" if dep_report.can_activate else f"missing:{len(dep_report.blocking_issues)}"
            console.print(
                f"  [bold]{exp.id}[/bold] · {exp.name} (v{exp.version}, {exp.source_scope}, {badge}){marker} — {exp.description}"
            )
        return

    if action == "status":
        active = controller.active_expert if controller else None
        if active is None:
            console.print("Active identity: general assistant (no expert active).")
        else:
            console.print(f"Active expert: {active.name} ({active.id} v{active.version})", markup=False)
        return

    if action == "exit":
        if controller is None:
            console.print("Expert controller unavailable in this session.", style="yellow")
            return
        res = controller.exit_expert()
        console.print(res.message, markup=False, style="green" if res.ok else "red")
        return

    if not arg:
        console.print(_EXPERT_HELP, markup=False)
        return

    if action == "import":
        imported = expert_manager.import_expert(Path(arg))
        console.print(
            f"Imported expert '{imported.name}' ({imported.id} v{imported.version}) into project experts.",
            markup=False,
            style="green",
        )
        return

    if action == "show":
        expert_manager.refresh()
        manifest = expert_manager.get(arg)
        if manifest is None:
            console.print(f"Unknown expert '{arg}'.", markup=False, style="red")
            return
        console.print(f"{manifest.name} ({manifest.id} v{manifest.version}) · {manifest.description}", markup=False)
        if manifest.tags:
            console.print(f"Tags: {', '.join(manifest.tags)}", markup=False)
        for dep in manifest.dependencies:
            ver = f" ({dep.version})" if dep.version else ""
            feat = f" [{dep.feature}]" if dep.feature else ""
            console.print(f"  dep {dep.level}: {dep.kind}:{dep.id}{ver}{feat}", markup=False)
        return

    if action == "check":
        expert_manager.refresh()
        report = expert_manager.check_dependencies(arg, resource_manager)
        console.print(f"Can activate '{arg}': {report.can_activate}", markup=False)
        for item in report.items:
            console.print(
                f"  [{item.status}] {item.spec.kind}:{item.spec.id} ({item.spec.level}) — {item.impact}",
                markup=False,
            )
            for step in item.resolution_steps:
                console.print(f"    -> {step}", markup=False, style="dim")
        return

    if action in ("plan", "install"):
        expert_manager.refresh()
        plan = expert_manager.plan_dependencies(arg, resource_manager)
        console.print(plan.summary, markup=False)
        for item in plan.items:
            console.print(
                f"  [{item.action}] {item.key} ({item.level}) target={item.target_version or '-'} "
                f"source={item.source_id or '-'} — {item.reason}",
                markup=False,
            )
            for step in item.manual_steps:
                console.print(f"    manual: {step}", markup=False, style="yellow")
        if action == "plan":
            return
        if not plan.executable:
            console.print("Plan cannot be applied automatically; resolve conflicts/manual items first.", style="red")
            return
        answer = (await prompt_session.prompt_async("Apply this resource plan? [y/N] ")).strip().lower()
        if answer not in ("y", "yes"):
            console.print("Installation cancelled.")
            return
        applied = resource_manager.apply_plan(plan, confirmed=True)
        if applied.applied:
            if controller is not None:
                controller.refresh_runtime_capabilities()
            console.print(
                f"Applied: installed={list(applied.installed)} updated={list(applied.updated)} reused={list(applied.reused)}",
                markup=False,
                style="green",
            )
        else:
            console.print(f"Install failed (rolled back={applied.rolled_back}): {applied.error}", markup=False, style="red")
        return

    if action == "use":
        if controller is None:
            console.print("Expert switching unavailable in this session.", style="yellow")
            return
        res = controller.activate(arg)
        console.print(res.message, markup=False, style="green" if res.ok else "yellow")
        for warn in res.warnings:
            console.print(f"  warning: {warn}", markup=False, style="yellow")
        if res.plan is not None:
            console.print(f"  {res.plan.summary} (run `/expert install {arg}` to apply)", markup=False)
        if res.disambiguation_choices:
            for choice in res.disambiguation_choices:
                console.print(f"  - {choice}", markup=False)
        return

    console.print(_EXPERT_HELP, markup=False)


def _resources_command(resource_manager: ResourceManager, line: str) -> str:
    parts = line.split()
    if len(parts) == 2 and parts[1] == "prune":
        removed = resource_manager.prune_unreferenced()
        return (
            f"Removed unreferenced managed resources: {', '.join(removed)}"
            if removed
            else "No unreferenced managed resources to remove."
        )
    records = resource_manager.list_resources()
    if not records:
        return "(no resources discovered)"
    lines = [
        f"{rec.kind}:{rec.id} v{rec.version or '-'} [{rec.status}] scope={rec.source_scope} "
        f"managed={rec.managed} consumers={list(rec.consumers)}"
        for rec in records
    ]
    return "\n".join(lines)


def _preview_note(candidate: PendingNote) -> str:
    item = candidate.suggestion
    change = f"replace {candidate.previous.text!r} with" if candidate.previous else "add"
    return f"[{item.source}] {item.key}: {change} {item.text!r}"


def _memory_command(memory: ProjectMemory | None, line: str, *, plan_mode: bool) -> str:
    if memory is None:
        return "Project memory is off. Start with --memory to enable it."
    parts = line.split(maxsplit=2)
    if len(parts) < 2:
        return _MEMORY_HELP
    action = parts[1]
    arg = parts[2] if len(parts) == 3 else ""
    if action == "list" and not arg:
        return "\n".join(memory.keys()) or "No project notes."
    if action == "pending" and not arg:
        return "\n".join(map(_preview_note, memory.pending())) or "No pending suggestions."
    if action == "search" and arg:
        hits = memory.search(arg, top_k=10)
        return "\n".join(f"{key}: {text}" for key, text in hits.items()) or "No matching project notes."
    if action == "show" and arg:
        note = memory.get(arg)
        if not note:
            return "No active note with that key."
        expiry = datetime.fromtimestamp(note.expires_at, UTC).isoformat() if note.expires_at is not None else "never"
        return f"{note.key}: {note.text}\nsource={note.source} updated={note.updated_at} expires={expiry}"
    if plan_mode:
        return "Project memory is read-only in Plan Mode. Use /build to change notes."
    if action == "prune" and not arg:
        return f"Removed {memory.prune()} expired project notes."
    if not arg:
        return _MEMORY_HELP
    pair = arg.split(maxsplit=1)
    if action in ("save", "update") and len(pair) == 2:
        if action == "update":
            memory.update(pair[0], pair[1])
        else:
            memory.save(pair[0], pair[1])
        return f"Saved project note {pair[0]}."
    if action == "expire" and len(pair) == 2:
        if pair[1] != "never" and not pair[1].isdecimal():
            raise ValueError("Use a whole number of days or never.")
        memory.expire(pair[0], None if pair[1] == "never" else float(pair[1]) * 86400)
        return f"Changed expiration for {pair[0]}."
    if action == "forget":
        return f"Forgot project note {arg}." if memory.forget(arg) else "No such project note."
    if action == "forget-sensitive":
        if memory.forget(arg, sensitive=True):
            return "Forgot note and enabled exact-text filtering. Session files are unchanged."
        return "No such project note."
    if action in ("used", "verify"):
        note = memory.get(arg)
        if not note:
            return "No active note with that key."
        memory.feedback(arg, version=note.version, verified=action == "verify")
        return f"Recorded feedback for {arg} v{note.version}."
    if action == "accept":
        memory.accept(arg)
        return f"Saved project note {arg}."
    if action == "reject":
        return "Suggestion dismissed." if memory.reject(arg) else "No such suggestion."
    return _MEMORY_HELP


async def _interactive_session(args: argparse.Namespace, resources: AsyncExitStack) -> int:
    console = Console()
    cwd = Path(args.cwd).resolve()
    session = _open_session(args, cwd)
    saved = session.settings
    if saved.get("custom_endpoint") and not args.base_url and not args.model:
        raise ValueError("Specify --base-url again or choose a model explicitly with --model.")
    model = resolve_model(args.model or saved.get("model", "openai/gpt-4.1"), api=args.api or saved.get("api"), base_url=args.base_url)
    args.compaction_policy = args.compaction_policy or saved.get("compaction_policy", "sync")
    args.thinking = args.thinking or saved.get("thinking_level", "off")
    args.repo_map = args.repo_map or saved.get("inject_repo_map", False)
    args.plan = args.plan or saved.get("plan_mode", False)
    args.workflow = args.workflow or saved.get("workflow", False)
    if args.workflow_max_nodes is None:
        args.workflow_max_nodes = saved.get("workflow_max_nodes", DEFAULT_MAX_NODES)
    if args.workflow_concurrency is None:
        args.workflow_concurrency = saved.get("workflow_concurrency", 3)
    use_general = bool(getattr(args, "general", False) or getattr(args, "expert", None))
    default_loading = "deferred" if use_general else DEFAULT_MCP_LOADING
    loading = args.mcp_loading or saved.get("mcp_loading", default_loading)
    pinned = set(args.mcp_pin if args.mcp_pin is not None else saved.get("mcp_pin", []))
    if args.mcp_pin and loading != "deferred":
        raise ValueError("Use --mcp-loading deferred with --mcp-pin.")
    if loading != "deferred":
        pinned.clear()
    args.sandbox = args.sandbox or saved.get("sandbox_mode", "local")
    if args.max_context_tokens is None:
        args.max_context_tokens = saved.get("max_context_tokens")
    max_retries = (
        args.max_retries
        if args.max_retries is not None
        else saved.get("max_retries", DEFAULT_MAX_RETRIES)
    )

    prompt_session: PromptSession[str] = PromptSession()

    async def _confirm_tool(req: ApprovalRequest) -> bool:
        console.print(f"Approval required for {req.tool_name} {req.arguments!r}\n{req.reason}", markup=False, style="yellow")
        answer = (await prompt_session.prompt_async("Allow this command? [y/N] ")).strip().lower()
        return answer in ("y", "yes")

    plan_tracker = PlanTracker()
    ws_resources = WorkspaceResources(cwd)
    resources.push_async_callback(ws_resources.aclose)

    def _cli_subagent_sink(ev: dict[str, object]) -> None:
        etype = ev.get("type")
        if etype == "subagent_start":
            console.print(f"[magenta]  ↳ subagent[{ev.get('role')}] start[/magenta] {ev.get('run_id')}: {ev.get('task')}")
        elif etype == "subagent_end":
            console.print(
                f"[magenta]  ↲ subagent[{ev.get('role')}] {ev.get('status')}[/magenta] "
                f"turns={ev.get('turns')} tokens={ev.get('total_tokens')} time={ev.get('duration_ms')}ms"
            )

    memory_mode = "semantic" if args.memory_semantic else ("rules" if args.memory else "off")
    extra_sources = [
        LocalDirectorySource(f"cli-{idx}", Path(src_path))
        for idx, src_path in enumerate(getattr(args, "resource_source", None) or ())
    ]
    extra_expert_dirs = [
        Path(p) for p in (getattr(args, "expert_dir", None) or ())
    ]
    resource_manager = ResourceManager(cwd, sources=extra_sources)
    expert_manager = ExpertManager(cwd, extra_dirs=extra_expert_dirs)
    resource_manager.set_consumer_resolver(
        lambda: {
            m.consumer_id: m.dependencies
            for m in expert_manager.list_experts()
            if m.source_scope in ("project", "user")
        }
    )
    options = AgentOptions(
        thinking_level=args.thinking,
        compaction_policy=args.compaction_policy,
        max_context_tokens=args.max_context_tokens,
        sandbox_mode=args.sandbox,
        docker_image=args.docker_image,
        sandbox_network=args.sandbox_network,
        plan_mode=args.plan,
        inject_repo_map=args.repo_map,
        enable_multi_agent=not use_general,
        skills_enabled=True,
        memory_mode=memory_mode,
        memory_batch_size=args.memory_batch_size,
        rag=RagOptions(
            enabled=bool(args.rag),
            read_only_only=False,
            embed_model=args.embed_model,
            embed_base_url=args.embed_base_url,
            embed_dim=args.embed_dim,
        ),
        load_external_mcp=True,
        mcp_loading=loading,
        mcp_pin=frozenset(pinned),
        max_retries=max_retries,
        workflow=WorkflowOptions(
            enabled=bool(args.workflow),
            max_nodes=args.workflow_max_nodes,
            concurrency=args.workflow_concurrency,
        ),
    )
    expert_controller: ExpertSessionController | None = None
    try:
        if use_general:
            built_general = await AgentFactory.build_general(
                resources=ws_resources,
                model=model,
                session=session,
                options=options,
                approval_callback=_confirm_tool,
                plan_tracker=plan_tracker,
                subagent_event_sink=_cli_subagent_sink,
                strict_rag=False,
                expert_id=getattr(args, "expert", None),
                expert_manager=expert_manager,
                resource_manager=resource_manager,
            )
            built = built_general
            expert_controller = built_general.expert_controller
            conflicts_to_print = built_general.conflicts
            missing_pins_to_print: tuple[str, ...] = ()
        else:
            built_coding = await AgentFactory.build(
                resources=ws_resources,
                model=model,
                session=session,
                options=options,
                approval_callback=_confirm_tool,
                plan_tracker=plan_tracker,
                subagent_event_sink=_cli_subagent_sink,
                strict_rag=False,
            )
            built = built_coding
            conflicts_to_print = built_coding.capabilities.conflicts
            missing_pins_to_print = built_coding.capabilities.missing_pins
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot open project memory: {exc}") from exc

    for sname, err in (built.mcp_failures or {}).items():
        console.print(f"[yellow]MCP '{sname}' failed to connect:[/yellow] {err}")
    if built.rag_error:
        console.print(f"[yellow]RAG MCP server failed to start:[/yellow] {built.rag_error}")
    for conflict in conflicts_to_print:
        console.print(conflict, style="yellow", markup=False)
    if missing_pins_to_print:
        console.print(
            f"Unavailable pinned tools: {', '.join(missing_pins_to_print)}",
            style="yellow",
            markup=False,
        )

    memory = built.memory
    semantic = built.semantic
    if memory is not None:
        console.print(_MEMORY_HELP, markup=False, style="dim")
    skill_registry = built.skill_registry or ws_resources.skills()
    assembled = built.assembled
    agent = assembled.session
    if expert_controller is None and isinstance(agent, AgentSession):
        expert_controller = ExpertSessionController(agent, expert_manager, resource_manager)
    resources.push_async_callback(agent.aclose)
    session.save_settings(
        model=model.key, api=args.api or saved.get("api"), custom_endpoint=bool(args.base_url), mcp_loading=loading,
        mcp_pin=sorted(pinned), max_retries=max_retries,
        plan_mode=args.plan, workflow=args.workflow, sandbox_mode=built.sandbox_name,
        inject_repo_map=args.repo_map,
        workflow_max_nodes=args.workflow_max_nodes, workflow_concurrency=args.workflow_concurrency,
        thinking_level=args.thinking, compaction_policy=args.compaction_policy, max_context_tokens=args.max_context_tokens,
    )
    orchestrator = assembled.orchestrator

    mode_label = "general" if use_general else "coding"
    active_exp = expert_controller.active_expert if expert_controller else None
    exp_part = f" expert=[magenta]{active_exp.id}[/magenta]" if active_exp else ""
    console.print(
        f"[bold]stratum[/bold] mode=[cyan]{mode_label}[/cyan]{exp_part} model=[cyan]{model.key}[/cyan] ({model.api}) "
        f"compaction=[cyan]{args.compaction_policy}[/cyan] mcp=[cyan]{loading}[/cyan] "
        f"sandbox=[cyan]{built.sandbox_name}[/cyan]{' (OS-isolated)' if built.sandbox_isolated else ' (env-sanitized)'} cwd={cwd}"
    )
    console.print(
        "[dim]Commands: /plan, /build, /expert, /resources, /usage, /stats, /context, /agents, /mcp, /repomap, /skills, /skill <name>, /index <path>, /docs, "
        "/resume [instructions], /abandon, /rollback <id>, /compact [focus], /tree [id] [--no-summary], /model <provider/id>, /models, /exit[/dim]"
    )
    console.print(f"Session: {session.path} · Ctrl+C pauses an active task", markup=False, style="dim")
    if args.workflow:
        console.print("/workflow to inspect the draft · /workflow run <proposal-id> to run or retry", markup=False)
    _show_recovery(console, agent)

    async def consolidate(*, force: bool) -> None:
        if semantic is None:
            return
        try:
            for item in await semantic.flush(agent, force=force):
                console.print(_preview_note(item), markup=False)
        except Exception as exc:
            console.print(f"Semantic extraction skipped ({type(exc).__name__}).", style="yellow")

    while True:
        try:
            user_input = (await prompt_session.prompt_async("\nstratum> ")).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input.split(maxsplit=1)[0] == "/memory":
            try:
                parts = user_input.split(maxsplit=2)
                if semantic and not agent.plan_mode and len(parts) == 3 and parts[1] in {"forget", "forget-sensitive", "reject"}:
                    semantic.clear()
                console.print(_memory_command(memory, user_input, plan_mode=agent.plan_mode), markup=False)
            except (ValueError, sqlite3.Error) as exc:
                console.print(str(exc), markup=False, style="red")
            continue
        if user_input == "/abandon":
            try:
                agent.abandon()
                console.print("Task abandoned. Files and history retained.")
            except ValueError as exc:
                console.print(str(exc), markup=False, style="red")
            continue
        if user_input == "/workflow" or user_input.startswith("/workflow "):
            try:
                await _workflow_command(console, agent, user_input)
            except (ValueError, RuntimeError, OSError) as exc:
                console.print(str(exc), markup=False, style="red")
            continue
        if user_input == "/plan":
            agent.set_plan_mode(True)
            console.print("[yellow]Mode: PLAN (read-only gate active; write/edit/bash blocked)[/yellow]")
            console.print(plan_tracker.render_markdown(), markup=False)
            continue
        if user_input == "/build":
            agent.set_plan_mode(False)
            console.print("[green]Mode: BUILD (plan approved; write/edit/bash unlocked)[/green]")
            continue
        if user_input == "/mcp":
            servers = ws_resources.list_mcp_servers()
            if not servers:
                console.print("[dim](no MCP servers connected; configure .stratum/mcp.json)[/dim]")
            else:
                for srv in servers:
                    tnames = ", ".join(t["namespaced_name"] for t in srv["tools"])
                    console.print(f"  [bold]{srv['name']}[/bold] ({srv['transport']}, {srv.get('origin', 'unknown')}): {tnames or '(no tools)'}")
            continue
        if user_input == "/usage":
            _print_usage(console, agent)
            continue
        if user_input == "/stats":
            _print_cache_stats(console, agent)
            continue
        if user_input == "/context":
            _print_context_snapshot(console, agent)
            continue
        if user_input == "/expert" or user_input.startswith("/expert "):
            try:
                await _expert_command(
                    console,
                    expert_controller,
                    expert_manager,
                    resource_manager,
                    prompt_session,
                    user_input,
                )
            except (ValueError, KeyError, RuntimeError, PermissionError, OSError) as exc:
                console.print(str(exc), markup=False, style="red")
            continue
        if user_input == "/resources" or user_input.startswith("/resources "):
            try:
                console.print(_resources_command(resource_manager, user_input), markup=False)
            except (ValueError, RuntimeError, PermissionError, OSError) as exc:
                console.print(str(exc), markup=False, style="red")
            continue
        if user_input == "/agents":
            if orchestrator is None or not orchestrator.records:
                console.print("[dim](no subagent runs yet; ask stratum to delegate_task or delegate_parallel)[/dim]")
            else:
                totals = orchestrator.totals()
                console.print(
                    f"[magenta]Subagents[/magenta] runs={totals['runs']} tokens={totals['total_tokens']} "
                    f"cost=${totals['total_cost_usd']:.5f} tools={totals['total_tool_calls']}"
                )
                for r in orchestrator.records:
                    console.print(
                        f"  [bold]{r.run_id}[/bold] [{r.role}] status={r.status} "
                        f"turns={r.turns} tok={r.total_tokens} {r.duration_ms}ms — {r.task[:70]}"
                    )
            continue
        if user_input == "/repomap":
            res = build_repo_map(cwd, max_tokens=1500)
            console.print(res.text, markup=False)
            console.print(
                f"[dim](indexed={res.files_indexed}, included={res.files_included}, ~{res.estimated_tokens} tokens)[/dim]"
            )
            continue
        if user_input == "/skills":
            skills = skill_registry.list_skills()
            if not skills:
                console.print("[dim](no skills discovered in .stratum/skills or ~/.stratum/skills)[/dim]")
            else:
                for s in skills:
                    res_info = f" [{len(s.resources)} files]" if s.resources else ""
                    console.print(f"  [bold]{s.name}[/bold] ({s.scope}): {s.description}{res_info}")
            continue
        if user_input.startswith("/skill "):
            sname = user_input[len("/skill ") :].strip()
            try:
                loaded = skill_registry.load_skill(sname)
            except Exception as exc:
                console.print(f"[red]Skill error:[/red] {exc}")
                continue
            console.print(f"[cyan]Skill {loaded.metadata.name}[/cyan] ({loaded.metadata.scope})")
            console.print(loaded.instructions, markup=False)
            if loaded.metadata.resources:
                console.print(f"[dim]Resources: {', '.join(loaded.metadata.resources)}[/dim]")
            continue
        if user_input.startswith("/index "):
            raw_target = user_input[len("/index ") :].strip()
            try:
                res = await ws_resources.call_builtin_rag("docs_index", {"path": raw_target})
            except KeyError:
                console.print("[yellow]RAG MCP server not connected.[/yellow] Restart with --rag.")
                continue
            if res["is_error"]:
                console.print(f"[red]Index failed:[/red] {res['text']}")
            else:
                console.print(f"[green]{res['text']}[/green]")
            continue
        if user_input == "/docs":
            try:
                res = await ws_resources.call_builtin_rag("docs_list", {})
            except KeyError:
                console.print("[dim](RAG MCP server not connected; restart with --rag)[/dim]")
                continue
            console.print(res["text"], markup=False)
            continue
        if user_input.startswith("/rollback "):
            target_id = user_input[len("/rollback ") :].strip()
            try:
                rb = agent.rollback(target_id)
                if semantic:
                    semantic.clear()
            except Exception as exc:
                console.print(f"[red]Rollback failed:[/red] {exc}")
                continue
            console.print(
                f"[green]Rolled back to {rb.target_entry_id}[/green] "
                f"restored={list(rb.restored_files)} deleted={list(rb.deleted_files)} undone_entries={rb.undone_entries}"
            )
            continue
        if user_input == "/compact" or user_input.startswith("/compact "):
            focus = user_input[len("/compact") :].strip() or None
            try:
                async with _compaction_status(console, agent):
                    comp = await agent.compact(custom_instructions=focus)
            except Exception as exc:
                console.print(f"[red]Compaction failed:[/red] {exc}")
                continue
            if comp is None:
                console.print("[dim]Not enough messages to compact.[/dim]")
            else:
                await consolidate(force=True)
                console.print(
                    f"[green]Compacted[/green] entry={comp.id} tokens_before={comp.tokens_before} "
                    f"first_kept={comp.first_kept_entry_id}"
                )
            continue
        if user_input == "/tree":
            _print_tree(console, session)
            continue
        if user_input.startswith("/tree "):
            parts = user_input[len("/tree ") :].strip().split()
            target_id = parts[0]
            summarize = "--no-summary" not in parts[1:]
            try:
                bs = await agent.switch_branch(target_id, summarize=summarize)
                if semantic:
                    semantic.clear()
            except Exception as exc:
                console.print(f"[red]Branch switch failed:[/red] {exc}")
                continue
            if bs is not None:
                console.print(f"[green]Switched to {target_id}[/green] with branch summary entry={bs.id}")
            else:
                console.print(f"[green]Switched to {target_id}[/green]")
            continue
        if user_input == "/models":
            for key, spec in sorted(MODEL_CATALOG.items()):
                console.print(f"  {key:32s} api={spec.api} ctx={spec.context_window}")
            continue
        if user_input.startswith("/model "):
            target = user_input[len("/model ") :].strip()
            new_model = resolve_model(target)
            agent.set_model(new_model)
            if semantic:
                semantic.clear()
            console.print(f"Switched model to [cyan]{new_model.key}[/cyan] ({new_model.api})")
            continue

        if user_input.startswith("@") and expert_controller is not None:
            mention = parse_explicit_expert_command(user_input, expert_manager)
            if mention is not None:
                if mention.ambiguous:
                    choices = ", ".join(m.id for m in mention.ambiguous)
                    console.print(
                        f"Ambiguous expert '@{mention.raw_ref}'. Use explicit ID: {choices}",
                        markup=False,
                        style="yellow",
                    )
                    continue
                if mention.expert is not None:
                    res = expert_controller.activate(mention.expert.id)
                    console.print(res.message, markup=False, style="green" if res.ok else "yellow")
                    if not res.ok:
                        if res.plan is not None:
                            console.print(
                                f"  {res.plan.summary} (run `/expert install {mention.expert.id}`)",
                                markup=False,
                            )
                        continue
                    if not mention.remaining_prompt:
                        continue
                    user_input = mention.remaining_prompt

        previous_compaction = session.active_view().compaction if semantic else None
        finished: AgentEndEvent | None = None
        wrote_text = False
        async for ev in _prompt_events(console, agent, user_input):
            if isinstance(ev, AssistantStreamForwardEvent):
                inner = ev.event
                if isinstance(inner, ThinkingDeltaEvent):
                    console.print(inner.delta, style="dim", end="", markup=False)
                elif isinstance(inner, TextDeltaEvent):
                    console.print(inner.delta, end="", markup=False)
                    wrote_text = True
                elif isinstance(inner, ErrorEvent):
                    if wrote_text:
                        console.print()
                    console.print(f"[red]Error:[/red] {inner.message.error_message}")
                    wrote_text = False
                elif isinstance(inner, DoneEvent) and wrote_text:
                    console.print()
                    wrote_text = False
            elif isinstance(ev, AgentEndEvent):
                finished = ev
            elif isinstance(ev, ToolExecutionStartEvent):
                if wrote_text:
                    console.print()
                    wrote_text = False
                console.print(f"[yellow]→ tool[/yellow] {ev.tool_call.name}({ev.tool_call.arguments})")
            elif isinstance(ev, ToolExecutionEndEvent):
                status = "[red]error[/red]" if ev.result.is_error else "[green]ok[/green]"
                console.print(f"[yellow]← tool[/yellow] {ev.tool_call.name}: {status}")
            elif isinstance(ev, BudgetExceededEvent):
                if wrote_text:
                    console.print()
                    wrote_text = False
                console.print(f"[red]Stopped ({ev.reason}):[/red] {ev.detail}")

        if (memory and finished and not agent.plan_mode and session.run
                and session.run.status == "completed"):
            try:
                for candidate in memory.suggest(finished.messages):
                    console.print(_preview_note(candidate), markup=False)
                    console.print(f"/memory accept {candidate.suggestion.key} or /memory reject {candidate.suggestion.key}", markup=False)
                if semantic:
                    semantic.observe(finished.messages)
                    await consolidate(force=session.active_view().compaction is not previous_compaction)
            except sqlite3.Error as exc:
                console.print(f"Project memory suggestions skipped ({exc}).", markup=False, style="yellow")
        _print_usage(console, agent)
        _show_recovery(console, agent)

    return 0


def _positive_limit(value: str) -> int:
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return limit


def _non_negative_limit(value: str) -> int:
    limit = int(value)
    if limit < 0:
        raise argparse.ArgumentTypeError("Expected a non-negative integer")
    return limit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stratum", description="Stratum agent harness CLI with the coding profile")
    parser.add_argument("--model", help="Model spec as provider/model_id (default: openai/gpt-4.1)")
    parser.add_argument(
        "--api",
        default=None,
        choices=["openai-completions", "openai-responses", "anthropic-messages", "google-genai"],
        help="Override protocol API adapter",
    )
    parser.add_argument("--base-url", default=None, help="Override API base URL")
    parser.add_argument("--mcp-loading", choices=["static", "deferred"],
                        help="Expose MCP schemas up front (default) or load them through history on demand")
    parser.add_argument("--mcp-pin", action="append", metavar="TOOL",
                        help="Keep this MCP tool in the static prefix in deferred mode (repeatable)")
    parser.add_argument("--max-retries", type=_non_negative_limit, default=None,
                        help=f"Maximum LLM retries on transient errors (default {DEFAULT_MAX_RETRIES})")
    parser.add_argument("--cwd", default=".", help="Workspace directory")
    parser.add_argument("--session", default=None, help="Session JSONL file path (open or create)")
    parser.add_argument("--resume", action="store_true", help="Reopen the last CLI session or --session file, without running it")
    parser.add_argument("--thinking", choices=["off", "low", "medium", "high"])
    parser.add_argument(
        "--repo-map",
        action="store_true",
        help="Inject frozen opening Tree-sitter RepoMap into Zone B (programmatically refreshed into post-compaction context)",
    )
    parser.add_argument(
        "--compaction-policy",
        choices=("sync", "request", "session"),
        help="Compact synchronously (sync), prefetch during a request (request), or keep drafts across prompts (session)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="Override effective context budget (tokens) for tiered compaction (<=384k: 80%%, <=512k: 75%%, >512k: 65%%)",
    )
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Enable draft workflows with read-only ReAct nodes and explicit /workflow run approval",
    )
    parser.add_argument("--workflow-max-nodes", type=_positive_limit, help="Maximum nodes per draft (default 64)")
    parser.add_argument("--workflow-concurrency", type=_positive_limit, help="Parallel ready nodes (default 3, 1 for serial)")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Start in read-only Plan Mode (blocks write/edit/bash until /build approves the plan)",
    )
    parser.add_argument("--memory-semantic", action="store_true",
                        help="Batch excerpts of successful prompts and replies for review using the current model (implies --memory)")
    parser.add_argument("--memory-batch-size", type=_positive_limit, default=6,
                        help="Eligible prompts per semantic extraction call (default 6)")
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Enable /memory and automatically retrieve matching project notes with local RAG",
    )
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Auto-connect standalone Hybrid RAG MCP server (stratum-rag-mcp) over stdio",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Optional OpenAI-compatible embedding model for RAG MCP server (implies --rag)",
    )
    parser.add_argument("--embed-base-url", default=None, help="Optional base URL for /v1/embeddings (e.g. Ollama)")
    parser.add_argument("--embed-dim", type=int, default=None, help="Optional Matryoshka embedding output dimension")
    parser.add_argument(
        "--sandbox",
        choices=["local", "docker", "auto"],
        help="Shell execution sandbox: local (env-sanitized), docker (OS container, fail-closed), or auto",
    )
    parser.add_argument("--docker-image", default="python:3.12-slim", help="Container image for Docker sandbox")
    parser.add_argument(
        "--sandbox-network",
        action="store_true",
        help="Allow outbound network inside Docker sandbox (disabled by default via --network=none)",
    )
    parser.add_argument(
        "--general",
        action="store_true",
        help="Start the minimal general-purpose agent with on-demand capability discovery",
    )
    parser.add_argument(
        "--expert",
        default=None,
        help="Explicitly activate an installed expert profile ID on startup (implies --general)",
    )
    parser.add_argument(
        "--expert-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="Register an extra directory containing declarative expert packages (repeatable)",
    )
    parser.add_argument(
        "--resource-source",
        action="append",
        default=[],
        metavar="DIR",
        help="Register a trusted local resource catalog directory (repeatable)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_interactive(args))


if __name__ == "__main__":
    sys.exit(main())
