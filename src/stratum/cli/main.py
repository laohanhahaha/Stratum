"""Interactive CLI entry point for stratum."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from prompt_toolkit import PromptSession
from rich.console import Console

from stratum.agent.runtime import AgentSession
from stratum.agent.types import (
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from stratum.ai.pricing import MODEL_CATALOG, resolve_model
from stratum.ai.retry import RetryConfig
from stratum.ai.types import (
    DoneEvent,
    ErrorEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from stratum.codeintel.repo_map import build_repo_map
from stratum.context.compaction import CompactionSettings
from stratum.mcp import MCPManager, MCPServerConfig
from stratum.policy import ApprovalRequest, SandboxConfig, WorkspacePolicyGuard, create_sandbox
from stratum.recovery import CheckpointManager
from stratum.session.store import SessionManager
from stratum.skills import SkillRegistry
from stratum.tools import PlanTracker, attach_multi_agent, create_default_tools


def _print_usage(console: Console, agent: AgentSession) -> None:
    u = agent.cumulative_usage()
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
        f"compaction_resets={report.compaction_resets} epoch_resets={report.epoch_resets}"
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
        f"stale_reads={snap.stale_read_count} epochs={snap.epoch_collapses} "
        f"compactions={snap.compactions} skills={snap.skills_discovered} "
        f"repo_map={'on' if snap.repo_map_injected else 'off'}"
    )


def _print_tree(console: Console, session: SessionManager) -> None:
    nodes = session.get_tree()
    if not nodes:
        console.print("[dim](empty session)[/dim]")
        return

    def _walk(node_list: list, prefix: str = "") -> None:
        for i, node in enumerate(node_list):
            is_last = i == len(node_list) - 1
            branch = "└─ " if is_last else "├─ "
            marker = " [green]*[/green]" if node.entry.id == session.leaf_id else ""
            console.print(f"{prefix}{branch}[bold]{node.entry.id}[/bold] ({node.entry.type}){marker}")
            child_prefix = prefix + ("   " if is_last else "│  ")
            _walk(node.children, child_prefix)

    _walk(nodes)


async def _run_interactive(args: argparse.Namespace) -> int:
    console = Console()
    cwd = Path(args.cwd).resolve()
    model = resolve_model(args.model, api=args.api, base_url=args.base_url)

    if args.session:
        session_path = Path(args.session).resolve()
        session = SessionManager.open(session_path) if session_path.exists() else SessionManager.create(str(cwd), session_path)
    else:
        sessions_dir = cwd / ".stratum" / "sessions"
        session_path = sessions_dir / "latest.jsonl"
        session = SessionManager.create(str(cwd), session_path)

    prompt_session: PromptSession[str] = PromptSession()

    async def _confirm_tool(req: ApprovalRequest) -> bool:
        console.print(f"[yellow]Approval required:[/yellow] {req.reason}")
        answer = (await prompt_session.prompt_async("Allow this command? [y/N] ")).strip().lower()
        return answer in ("y", "yes")

    skill_registry = SkillRegistry.discover(cwd)
    checkpoint_mgr = CheckpointManager(cwd)
    plan_tracker = PlanTracker()
    policy_guard = WorkspacePolicyGuard(cwd, approval_callback=_confirm_tool, plan_mode=args.plan)
    mcp_manager = MCPManager(cwd)
    mcp_failures = await mcp_manager.connect_from_configs()
    for sname, err in mcp_failures.items():
        console.print(f"[yellow]MCP '{sname}' failed to connect:[/yellow] {err}")

    if (args.rag or args.embed_model) and not any(s["name"] == "rag" for s in mcp_manager.list_servers()):
        rag_args = ["-m", "stratum.rag.mcp_server", "--cwd", str(cwd)]
        if args.embed_model:
            rag_args.extend(["--embed-model", args.embed_model])
        if args.embed_base_url:
            rag_args.extend(["--embed-base-url", args.embed_base_url])
        if args.embed_dim is not None:
            rag_args.extend(["--embed-dim", str(args.embed_dim)])
        try:
            await mcp_manager.connect(
                MCPServerConfig(name="rag", transport="stdio", command=sys.executable, args=tuple(rag_args))
            )
        except Exception as exc:
            console.print(f"[yellow]RAG MCP server failed to start:[/yellow] {exc}")

    sandbox = create_sandbox(
        cwd,
        SandboxConfig(
            mode=args.sandbox,
            docker_image=args.docker_image,
            allow_network=args.sandbox_network,
        ),
    )

    tools = create_default_tools(
        cwd,
        skill_registry=skill_registry,
        sandbox=sandbox,
        plan_tracker=plan_tracker,
        session=session,
    )
    tools.extend(mcp_manager.get_agent_tools())

    agent = AgentSession(
        model=model,
        session=session,
        tools=tools,
        thinking_level=args.thinking,
        inject_repo_map=args.repo_map,
        compaction_settings=CompactionSettings(max_context_tokens=args.max_context_tokens),
        retry_config=RetryConfig(max_retries=2),
        policy_guard=policy_guard,
        checkpoint_manager=checkpoint_mgr,
        skill_registry=skill_registry,
        plan_tracker=plan_tracker,
    )

    def _cli_subagent_sink(ev: dict[str, object]) -> None:
        etype = ev.get("type")
        if etype == "subagent_start":
            console.print(f"[magenta]  ↳ subagent[{ev.get('role')}] start[/magenta] {ev.get('run_id')}: {ev.get('task')}")
        elif etype == "subagent_end":
            console.print(
                f"[magenta]  ↲ subagent[{ev.get('role')}] {ev.get('status')}[/magenta] "
                f"turns={ev.get('turns')} tokens={ev.get('total_tokens')} time={ev.get('duration_ms')}ms"
            )

    orchestrator = attach_multi_agent(agent, event_sink=_cli_subagent_sink)

    console.print(
        f"[bold]stratum[/bold] model=[cyan]{model.key}[/cyan] ({model.api}) "
        f"sandbox=[cyan]{sandbox.name}[/cyan]{' (OS-isolated)' if sandbox.isolated else ' (env-sanitized)'} cwd={cwd}"
    )
    console.print(
        "[dim]Commands: /plan, /build, /usage, /stats, /context, /agents, /mcp, /repomap, /skills, /skill <name>, /index <path>, /docs, "
        "/rollback <id>, /compact [focus], /tree [id] [--no-summary], /model <provider/id>, /models, /exit[/dim]"
    )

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
            servers = mcp_manager.list_servers()
            if not servers:
                console.print("[dim](no MCP servers connected; configure .stratum/mcp.json)[/dim]")
            else:
                for srv in servers:
                    tnames = ", ".join(t["name"] for t in srv["tools"])
                    console.print(f"  [bold]{srv['name']}[/bold] ({srv['transport']}): {tnames or '(no tools)'}")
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
        if user_input == "/agents":
            if not orchestrator.records:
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
                res = await mcp_manager.call_tool("rag", "docs_index", {"path": raw_target})
            except KeyError:
                console.print("[yellow]RAG MCP server not connected.[/yellow] Restart with --rag or configure .stratum/mcp.json.")
                continue
            if res["is_error"]:
                console.print(f"[red]Index failed:[/red] {res['text']}")
            else:
                console.print(f"[green]{res['text']}[/green]")
            continue
        if user_input == "/docs":
            try:
                res = await mcp_manager.call_tool("rag", "docs_list", {})
            except KeyError:
                console.print("[dim](RAG MCP server not connected; restart with --rag or configure .stratum/mcp.json)[/dim]")
                continue
            console.print(res["text"], markup=False)
            continue
        if user_input.startswith("/rollback "):
            target_id = user_input[len("/rollback ") :].strip()
            try:
                rb = agent.rollback(target_id)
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
                comp = await agent.compact(custom_instructions=focus)
            except Exception as exc:
                console.print(f"[red]Compaction failed:[/red] {exc}")
                continue
            if comp is None:
                console.print("[dim]Not enough messages to compact.[/dim]")
            else:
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
            console.print(f"Switched model to [cyan]{new_model.key}[/cyan] ({new_model.api})")
            continue

        stream = agent.prompt(user_input)
        wrote_text = False
        async for ev in stream:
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

        await stream.result()
        _print_usage(console, agent)

    await mcp_manager.close_all()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stratum", description="Python Coding Agent CLI")
    parser.add_argument("--model", default="openai/gpt-4.1", help="Model spec as provider/model_id")
    parser.add_argument(
        "--api",
        default=None,
        choices=["openai-completions", "openai-responses", "anthropic-messages", "google-genai"],
        help="Override protocol API adapter",
    )
    parser.add_argument("--base-url", default=None, help="Override API base URL")
    parser.add_argument("--cwd", default=".", help="Workspace directory")
    parser.add_argument("--session", default=None, help="Session JSONL file path (open or create)")
    parser.add_argument("--thinking", default="off", choices=["off", "low", "medium", "high"])
    parser.add_argument(
        "--repo-map",
        action="store_true",
        help="Inject frozen opening Tree-sitter RepoMap into Zone B (programmatically refreshed into post-compaction context)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="Override effective context budget (tokens) for tiered compaction (<=384k: 80%%, <=512k: 75%%, >512k: 65%%)",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Start in read-only Plan Mode (blocks write/edit/bash until /build approves the plan)",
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
        default="local",
        choices=["local", "docker", "auto"],
        help="Shell execution sandbox: local (env-sanitized), docker (OS container, fail-closed), or auto",
    )
    parser.add_argument("--docker-image", default="python:3.12-slim", help="Container image for Docker sandbox")
    parser.add_argument(
        "--sandbox-network",
        action="store_true",
        help="Allow outbound network inside Docker sandbox (disabled by default via --network=none)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_interactive(args))


if __name__ == "__main__":
    sys.exit(main())
