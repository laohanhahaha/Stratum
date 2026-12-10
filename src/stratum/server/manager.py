"""Session registry, SSE streaming bridge, HITL approval futures, and built-in Demo provider."""

from __future__ import annotations

import asyncio
import sys
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from stratum.agent import (
    AgentSession,
    AssistantStreamForwardEvent,
    BudgetConfig,
    BudgetExceededEvent,
    SubagentOrchestrator,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
)
from stratum.ai import (
    DEFAULT_REGISTRY,
    AssistantMessage,
    DoneEvent,
    ErrorEvent,
    FauxProvider,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    RetryConfig,
    TextContent,
    TextDeltaEvent,
    ThinkingContent,
    ThinkingDeltaEvent,
    ToolCallContent,
    UserMessage,
    compute_usage,
    resolve_model,
)
from stratum.context import compute_prefix_fingerprint, estimate_context_tokens
from stratum.mcp import MCPManager, MCPServerConfig, MCPToolAdapter
from stratum.policy import (
    ApprovalRequest,
    SandboxBackend,
    SandboxConfig,
    SandboxMode,
    WorkspacePolicyGuard,
    create_sandbox,
    is_docker_available,
)
from stratum.recovery import CheckpointManager
from stratum.session import SessionManager
from stratum.skills import SkillRegistry
from stratum.tools import PlanTracker, attach_multi_agent, create_default_tools

from .schemas import serialize_session_state

DEMO_MODEL = ModelSpec(
    provider="faux",
    model_id="demo-coder",
    api="faux",
    context_window=128_000,
    max_output_tokens=8_192,
    cost=ModelCost(input=0.27, output=1.10, cache_read=0.07, cache_write=0.27),
    supports_reasoning=True,
    supports_cache_control=True,
)


def _create_demo_provider() -> FauxProvider:
    """
    Deterministic zero-key demo provider so reviewers can experience streaming text,
    real tool calls (repo_map/read/bash), parallel multi-agent delegation, HITL approval cards,
    and live cache telemetry immediately.
    """
    cache_states: dict[str, dict[str, Any]] = {}

    def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
        key = req.cache_key or "default"
        cache_state = cache_states.setdefault(key, {"prev_fp": None, "prev_count": 0, "prev_prompt": 0})
        prompt_tokens = estimate_context_tokens(req.messages, system_blocks=req.system_blocks, tools=req.tools)
        prev_fp = cache_state["prev_fp"]
        prev_count = int(cache_state["prev_count"])
        prev_prompt = int(cache_state["prev_prompt"])

        cache_read = 0
        if prev_fp is not None and len(req.messages) >= prev_count:
            curr_fp = compute_prefix_fingerprint(req, prefix_message_count=prev_count)
            if curr_fp == prev_fp:
                cache_read = min(prev_prompt, prompt_tokens)
        uncached = max(0, prompt_tokens - cache_read)

        cache_state["prev_fp"] = compute_prefix_fingerprint(req, prefix_message_count=len(req.messages))
        cache_state["prev_count"] = len(req.messages)
        cache_state["prev_prompt"] = prompt_tokens

        usage = compute_usage(
            input_tokens=uncached,
            output_tokens=95,
            cache_read_tokens=cache_read,
            cost_spec=DEMO_MODEL.cost,
        )

        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        last_msg = req.messages[-1] if req.messages else None
        last_user = next((m.text for m in reversed(req.messages) if isinstance(m, UserMessage)), "")
        lowered = last_user.lower()

        # Subagent demo responses (context-isolated child sessions)
        if "Explorer subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        TextContent(text="Scouting repository structure with Tree-sitter repo_map."),
                        ToolCallContent(
                            id=f"sub_exp_{uuid.uuid4().hex[:6]}",
                            name="repo_map",
                            arguments={"max_tokens": 700},
                        ),
                    ),
                    provider="faux",
                    model="demo-coder",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(
                    TextContent(
                        text=(
                            "Explorer Brief:\n"
                            "- Mapped core modules (`agent/`, `context/`, `codeintel/`, `rag/`, `skills/`, `server/`).\n"
                            "- ContextEngine locks Zone A/B prefixes and batches observation masking at Epoch boundaries.\n"
                            "- All exploratory output stayed isolated inside this subagent session."
                        )
                    ),
                ),
                provider="faux",
                model="demo-coder",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if "Reviewer & Verifier subagent" in sys_text:
            if isinstance(last_msg, UserMessage):
                return AssistantMessage(
                    content=(
                        TextContent(text="Scanning for safety and policy guard entrypoints via grep."),
                        ToolCallContent(
                            id=f"sub_rev_{uuid.uuid4().hex[:6]}",
                            name="grep",
                            arguments={"pattern": "WorkspacePolicyGuard", "max_matches": 8},
                        ),
                    ),
                    provider="faux",
                    model="demo-coder",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(
                    TextContent(
                        text=(
                            "Reviewer Brief:\n"
                            "- Verified `WorkspacePolicyGuard` enforces workspace confinement, secret blocking, and HITL shell approval.\n"
                            "- Verified read-only roles have no `write`/`edit` tools registered.\n"
                            "- No high-risk regressions detected."
                        )
                    ),
                ),
                provider="faux",
                model="demo-coder",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        if isinstance(last_msg, UserMessage):
            # Trigger structured Plan Mode demo
            if any(k in lowered for k in ("plan", "计划", "规划")):
                return AssistantMessage(
                    content=(
                        ThinkingContent(
                            thinking="Publishing a concrete, verifiable step-by-step plan via update_plan before modifying any files."
                        ),
                        TextContent(text="I have analyzed the request and drafted a structured plan for your review.\n"),
                        ToolCallContent(
                            id=f"demo_{uuid.uuid4().hex[:6]}",
                            name="update_plan",
                            arguments={
                                "goal": "Inspect repository and implement verified minimal fix",
                                "steps": [
                                    {"title": "Map relevant modules with RepoMap", "status": "done", "note": "read-only"},
                                    {"title": "Pinpoint root cause and edge cases", "status": "in_progress"},
                                    {"title": "Apply minimal patch under CheckpointManager", "status": "pending"},
                                    {"title": "Run pytest and static checks", "status": "pending"},
                                ],
                            },
                        ),
                    ),
                    provider="faux",
                    model="demo-coder",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            # Trigger parallel multi-agent demo
            if any(k in lowered for k in ("multi", "subagent", "swarm", "delegate", "多智能体", "并行", "并发")):
                return AssistantMessage(
                    content=(
                        ThinkingContent(
                            thinking=(
                                "Delegating repository reconnaissance and policy audit to two parallel, "
                                "context-isolated subagents so exploratory noise stays out of the Coordinator prompt cache."
                            )
                        ),
                        TextContent(
                            text="Fanning out two isolated subagents (`explorer` + `reviewer`) concurrently via `delegate_parallel`.\n"
                        ),
                        ToolCallContent(
                            id=f"demo_{uuid.uuid4().hex[:6]}",
                            name="delegate_parallel",
                            arguments={
                                "tasks": [
                                    {
                                        "role": "explorer",
                                        "task": "Map the repository architecture and summarize context-engine entrypoints.",
                                        "max_turns": 4,
                                    },
                                    {
                                        "role": "reviewer",
                                        "task": "Audit WorkspacePolicyGuard references and verify least-privilege boundaries.",
                                        "max_turns": 4,
                                    },
                                ]
                            },
                        ),
                    ),
                    provider="faux",
                    model="demo-coder",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            # Trigger HITL shell approval demo when prompt mentions commit/delete/approval
            if any(k in lowered for k in ("commit", "approve", "hitl", "审批")):
                return AssistantMessage(
                    content=(
                        ThinkingContent(thinking="User asked to test a guarded shell action; PolicyGuard should request HITL approval."),
                        TextContent(text="I will run a guarded git command that requires your confirmation.\n"),
                        ToolCallContent(id=f"demo_{uuid.uuid4().hex[:6]}", name="bash", arguments={"command": "git status && git commit --dry-run -m 'demo'"}),
                    ),
                    provider="faux",
                    model="demo-coder",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            # Otherwise run real repo_map tool to demonstrate live code intelligence
            return AssistantMessage(
                content=(
                    ThinkingContent(thinking="Inspecting the repository symbol graph via Tree-sitter RepoMap first."),
                    TextContent(text="Let me inspect the repository layout with Tree-sitter `repo_map`.\n"),
                    ToolCallContent(id=f"demo_{uuid.uuid4().hex[:6]}", name="repo_map", arguments={"max_tokens": 900}),
                ),
                provider="faux",
                model="demo-coder",
                api="faux",
                usage=usage,
                stop_reason="tool_use",
            )

        return AssistantMessage(
            content=(
                ThinkingContent(thinking="Tool output received; summarizing findings while keeping prompt prefix stable."),
                TextContent(
                    text=(
                        "Completed execution in **Demo Mode** (`faux/demo-coder`).\n\n"
                        "- Check the **right telemetry rail** to see live Context Budget, Prompt Cache Hit Rate, and Prefix Fingerprint.\n"
                        "- Open **Multi-Agent** tab to inspect isolated subagent runs, tool allowlists, and token/cost roll-ups.\n"
                        "- Try prompting `run parallel multi-agent audit` to fan out `explorer` + `reviewer` concurrently, "
                        "`test hitl approval` for PolicyGuard confirmation, or switch to a live model with your API key."
                    )
                ),
            ),
            provider="faux",
            model="demo-coder",
            api="faux",
            usage=usage,
            stop_reason="stop",
        )

    return FauxProvider(handler=_handler)


@dataclass(slots=True)
class ManagedSession:
    session_id: str
    agent: AgentSession
    orchestrator: SubagentOrchestrator
    sandbox: SandboxBackend
    pending_approvals: dict[str, asyncio.Future[bool]] = field(default_factory=dict)
    event_queue: asyncio.Queue[dict[str, Any]] | None = None
    cancel_event: asyncio.Event | None = None
    running: bool = False


class WorkspaceService:
    """Coordinates sessions, HITL approval futures, RepoMap, SkillRegistry, and MCP servers (including RAG) for the Web UI."""

    def __init__(self, cwd: Path, *, auto_connect_rag: bool = True) -> None:
        self.cwd = cwd.resolve()
        self.sessions_dir = self.cwd / ".stratum" / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.skill_registry = SkillRegistry.discover(self.cwd)
        self.mcp_manager = MCPManager(self.cwd)
        self.auto_connect_rag = auto_connect_rag
        self.docker_available: bool = is_docker_available()
        self._sessions: dict[str, ManagedSession] = {}

    async def startup(self) -> None:
        await self.mcp_manager.connect_from_configs()
        if self.auto_connect_rag and not any(s["name"] == "rag" for s in self.mcp_manager.list_servers()):
            # Auto-attach standalone single-writer Hybrid RAG MCP Server over stdio
            await self.connect_mcp(
                name="rag",
                transport="stdio",
                command=sys.executable,
                args=["-m", "stratum.rag.mcp_server", "--cwd", str(self.cwd)],
            )

    async def aclose(self) -> None:
        await self.mcp_manager.close_all()

    async def call_rag_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Proxy Web RAG endpoints through the standalone 'rag' MCP Server (single-writer SQLite ownership)."""
        res = await self.mcp_manager.call_tool("rag", tool_name, arguments)
        if res["is_error"]:
            raise ValueError(str(res["text"]))
        structured = res.get("structured_content")
        return structured if isinstance(structured, dict) else {"text": res["text"]}

    def sync_mcp_tools_to_sessions(self) -> None:
        """Refresh MCPToolAdapter instances across active sessions after connect/disconnect."""
        mcp_tools = self.mcp_manager.get_agent_tools()
        for ms in self._sessions.values():
            base_tools = [t for t in ms.agent.tools if not isinstance(t, MCPToolAdapter)]
            ms.agent.tools = [*base_tools, *mcp_tools]

    async def connect_mcp(
        self,
        *,
        name: str,
        transport: str = "stdio",
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        url: str | None = None,
        headers: dict[str, str] | None = None,
        use_demo: bool = False,
    ) -> dict[str, Any]:
        if use_demo:
            cfg = MCPServerConfig(
                name=name or "demo",
                transport="stdio",
                command=sys.executable,
                args=("-m", "stratum.mcp.demo_server"),
            )
        else:
            cfg = MCPServerConfig(
                name=name,
                transport="http" if transport == "http" else "stdio",
                command=command,
                args=tuple(args or ()),
                env=dict(env or {}),
                url=url,
                headers=dict(headers or {}),
            )
        await self.mcp_manager.connect(cfg)
        self.sync_mcp_tools_to_sessions()
        servers = self.mcp_manager.list_servers()
        return next((s for s in servers if s["name"] == cfg.name), {"name": cfg.name, "tools": []})

    async def disconnect_mcp(self, name: str) -> bool:
        ok = await self.mcp_manager.disconnect(name)
        if ok:
            self.sync_mcp_tools_to_sessions()
        return ok

    def _build_registry(self, model: ModelSpec) -> ProviderRegistry:
        if model.api == "faux":
            reg = ProviderRegistry()
            reg.register("faux", _create_demo_provider())
            return reg
        return DEFAULT_REGISTRY

    def _resolve_model(self, model_key: str, *, api: str | None = None, base_url: str | None = None) -> ModelSpec:
        if model_key == "faux/demo-coder":
            return DEMO_MODEL
        return resolve_model(model_key, api=api, base_url=base_url)  # type: ignore[arg-type]

    def create_session(
        self,
        *,
        model_key: str = "faux/demo-coder",
        api: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        inject_repo_map: bool = True,
        thinking_level: str = "off",
        sandbox_mode: SandboxMode = "local",
        plan_mode: bool = False,
    ) -> ManagedSession:
        session_id = uuid.uuid4().hex[:12]
        session_path = self.sessions_dir / f"{session_id}.jsonl"
        session_mgr = SessionManager.create(str(self.cwd), session_path)
        model = self._resolve_model(model_key, api=api, base_url=base_url)
        sandbox = create_sandbox(self.cwd, SandboxConfig(mode=sandbox_mode))

        managed_holder: dict[str, ManagedSession] = {}

        async def _approval_bridge(req: ApprovalRequest) -> bool:
            ms = managed_holder["ms"]
            approval_id = uuid.uuid4().hex[:10]
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[bool] = loop.create_future()
            ms.pending_approvals[approval_id] = fut
            if ms.event_queue is not None:
                ms.event_queue.put_nowait(
                    {
                        "type": "approval_required",
                        "approval_id": approval_id,
                        "tool_name": req.tool_name,
                        "arguments": req.arguments,
                        "reason": req.reason,
                    }
                )
            try:
                return await asyncio.wait_for(fut, timeout=300.0)
            except TimeoutError:
                return False
            finally:
                ms.pending_approvals.pop(approval_id, None)

        policy_guard = WorkspacePolicyGuard(self.cwd, approval_callback=_approval_bridge, plan_mode=plan_mode)
        ckpt_mgr = CheckpointManager(self.cwd)
        plan_tracker = PlanTracker()
        tools = create_default_tools(
            self.cwd,
            include_semantic=True,
            enable_diagnostics=True,
            skill_registry=self.skill_registry,
            sandbox=sandbox,
            plan_tracker=plan_tracker,
            session=session_mgr,
        )
        tools.extend(self.mcp_manager.get_agent_tools())

        tl: Literal["off", "low", "medium", "high"] = (
            thinking_level if thinking_level in ("off", "low", "medium", "high") else "off"  # type: ignore[assignment]
        )

        agent = AgentSession(
            model=model,
            session=session_mgr,
            tools=tools,
            registry=self._build_registry(model),
            api_key=api_key,
            thinking_level=tl,
            inject_repo_map=inject_repo_map,
            budget_config=BudgetConfig(max_turns=30),
            retry_config=RetryConfig(max_retries=2),
            policy_guard=policy_guard,
            checkpoint_manager=ckpt_mgr,
            skill_registry=self.skill_registry,
            plan_tracker=plan_tracker,
        )

        def _subagent_event_bridge(payload: dict[str, Any]) -> None:
            ms_ref = managed_holder.get("ms")
            if ms_ref is not None and ms_ref.event_queue is not None:
                ms_ref.event_queue.put_nowait(payload)

        orchestrator = attach_multi_agent(agent, max_concurrency=3, event_sink=_subagent_event_bridge)
        ms = ManagedSession(session_id=session_id, agent=agent, orchestrator=orchestrator, sandbox=sandbox)
        managed_holder["ms"] = ms
        self._sessions[session_id] = ms
        return ms

    def get_session(self, session_id: str) -> ManagedSession | None:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sid, ms in self._sessions.items():
            usage = ms.agent.cumulative_usage()
            out.append(
                {
                    "id": sid,
                    "model": ms.agent.model.key,
                    "running": ms.running,
                    "entry_count": len(ms.agent.session.entries),
                    "total_cost_usd": usage.cost.total,
                }
            )
        return out

    def resolve_approval(self, session_id: str, approval_id: str, approved: bool) -> bool:
        ms = self._sessions.get(session_id)
        if ms is None:
            return False
        fut = ms.pending_approvals.get(approval_id)
        if fut is None or fut.done():
            return False
        fut.set_result(approved)
        return True

    def abort_session(self, session_id: str) -> bool:
        ms = self._sessions.get(session_id)
        if ms is None or ms.cancel_event is None:
            return False
        ms.cancel_event.set()
        for fut in list(ms.pending_approvals.values()):
            if not fut.done():
                fut.set_result(False)
        return True

    async def stream_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        model_key: str | None = None,
        api_key: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        ms = self._sessions.get(session_id)
        if ms is None:
            yield {"type": "error", "message": f"Session '{session_id}' not found."}
            return
        if ms.running:
            yield {"type": "error", "message": "Session is already executing a prompt."}
            return

        if model_key and model_key != ms.agent.model.key:
            new_model = self._resolve_model(model_key)
            ms.agent.registry = self._build_registry(new_model)
            ms.agent.set_model(new_model)
        if api_key is not None:
            ms.agent.api_key = api_key or None

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        cancel_event = asyncio.Event()
        ms.event_queue = queue
        ms.cancel_event = cancel_event
        ms.running = True

        async def _producer() -> None:
            try:
                stream = ms.agent.prompt(prompt, cancel_event=cancel_event)
                async for ev in stream:
                    if isinstance(ev, AssistantStreamForwardEvent):
                        inner = ev.event
                        if isinstance(inner, TextDeltaEvent):
                            queue.put_nowait({"type": "text_delta", "delta": inner.delta})
                        elif isinstance(inner, ThinkingDeltaEvent):
                            queue.put_nowait({"type": "thinking_delta", "delta": inner.delta})
                        elif isinstance(inner, ErrorEvent):
                            queue.put_nowait(
                                {"type": "error", "message": inner.message.error_message or "Model error"}
                            )
                        elif isinstance(inner, DoneEvent):
                            queue.put_nowait(
                                {
                                    "type": "assistant_done",
                                    "stop_reason": inner.message.stop_reason,
                                    "usage": inner.message.usage.to_dict(),
                                }
                            )
                    elif isinstance(ev, ToolExecutionStartEvent):
                        queue.put_nowait(
                            {
                                "type": "tool_start",
                                "id": ev.tool_call.id,
                                "name": ev.tool_call.name,
                                "arguments": ev.tool_call.arguments,
                            }
                        )
                    elif isinstance(ev, ToolExecutionEndEvent):
                        queue.put_nowait(
                            {
                                "type": "tool_end",
                                "id": ev.tool_call.id,
                                "name": ev.tool_call.name,
                                "is_error": ev.result.is_error,
                                "output": "\n".join(b.text for b in ev.result.content),
                                "details": ev.result.details,
                            }
                        )
                    elif isinstance(ev, BudgetExceededEvent):
                        queue.put_nowait(
                            {"type": "budget_exceeded", "reason": ev.reason, "detail": ev.detail}
                        )
                    elif isinstance(ev, TurnEndEvent):
                        queue.put_nowait(
                            {
                                "type": "state_update",
                                "state": serialize_session_state(
                                    session_id,
                                    ms.agent,
                                    running=True,
                                    orchestrator=ms.orchestrator,
                                    sandbox=ms.sandbox,
                                ),
                            }
                        )
                await stream.result()
            except Exception as exc:
                queue.put_nowait({"type": "error", "message": str(exc)})
            finally:
                ms.running = False
                ms.event_queue = None
                ms.cancel_event = None
                queue.put_nowait(
                    {
                        "type": "done",
                        "state": serialize_session_state(
                            session_id,
                            ms.agent,
                            running=False,
                            orchestrator=ms.orchestrator,
                            sandbox=ms.sandbox,
                        ),
                    }
                )

        task = asyncio.get_running_loop().create_task(_producer())
        try:
            while True:
                item = await queue.get()
                yield item
                if item.get("type") == "done":
                    break
        finally:
            if not task.done():
                cancel_event.set()
                await task
