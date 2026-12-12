"""Multi-agent orchestration: context-isolated subagents with least-privilege roles and parallel fan-out."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

from stratum.ai.pricing import MODEL_CATALOG
from stratum.ai.types import AssistantMessage, ModelSpec, ToolCallContent, ToolResultMessage
from stratum.context.observation_masker import MaskingPolicy
from stratum.session.entries import MessageEntry
from stratum.session.store import SessionManager

from .budget import BudgetConfig
from .runtime import AgentSession, RuntimeContext
from .types import (
    AgentTool,
    BeforeToolCallResult,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
)

BuiltInSubagentRole = Literal["explorer", "reviewer", "coder"]
SubagentRole = str
SubagentStatus = Literal["completed", "error", "budget_exceeded", "cancelled"]
SubagentEventSink = Callable[[dict[str, Any]], Awaitable[None] | None]

DELEGATION_TOOL_NAMES: frozenset[str] = frozenset({"delegate_task", "delegate_parallel"})

# Default cost-optimized sibling models for read-only scouting/verification roles
# when heterogeneous routing is enabled (same provider -> no extra API key required).
DEFAULT_SCOUT_MODEL_MAP: dict[str, str] = {
    "anthropic/claude-sonnet-4-5": "anthropic/claude-haiku-4-5",
    "openai/gpt-4.1": "openai/gpt-4.1-mini",
    "openai/gpt-4o": "openai/gpt-4.1-mini",
    "google/gemini-2.5-pro": "google/gemini-2.5-flash",
    "deepseek/deepseek-reasoner": "deepseek/deepseek-chat",
    "deepseek/deepseek-v4-pro": "deepseek/deepseek-flash",
}


def default_scout_model_for(parent_model: ModelSpec) -> ModelSpec:
    """Resolve a cheaper, faster same-provider scout model for read-only subagent roles."""
    target_key = DEFAULT_SCOUT_MODEL_MAP.get(parent_model.key)
    if target_key and target_key in MODEL_CATALOG:
        return MODEL_CATALOG[target_key]
    return parent_model

READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read",
        "grep",
        "repo_map",
        "symbol_outline",
        "find_references",
        "session_recall",
        "mcp__rag__docs_search",
        "mcp__rag__docs_read",
        "mcp__rag__docs_list",
        "skill_load",
        "skill_read_resource",
    }
)


@dataclass(frozen=True, slots=True)
class AgentRoleSpec:
    """Declarative role contract: prompt specialization, least-privilege tool allowlist, and turn cap."""

    role: SubagentRole
    description: str
    system_prompt: str
    allowed_tools: frozenset[str]
    default_max_turns: int
    can_mutate_workspace: bool


ROLE_SPECS: dict[SubagentRole, AgentRoleSpec] = {
    "explorer": AgentRoleSpec(
        role="explorer",
        description="Read-only codebase and documentation scout. Inspects files/symbols/docs in an isolated context and returns a concise structured brief.",
        system_prompt=(
            "You are a read-only Explorer subagent working for a Coordinator coding agent. "
            "Your context is isolated so the Coordinator's prompt cache stays clean. "
            "Inspect only what is needed to answer the assigned task, cite exact file paths and line numbers, "
            "and finish with a concise, high-signal structured summary (under 400 words)."
        ),
        allowed_tools=READ_ONLY_TOOL_NAMES,
        default_max_turns=5,
        can_mutate_workspace=False,
    ),
    "reviewer": AgentRoleSpec(
        role="reviewer",
        description="Independent verifier and code reviewer. Can read code and run tests/linters via bash (under PolicyGuard), but cannot write or edit files.",
        system_prompt=(
            "You are an independent Reviewer & Verifier subagent working for a Coordinator coding agent. "
            "Inspect changes objectively, run targeted test or lint commands when helpful, "
            "and report concrete pass/fail status, edge cases, or bugs with exact file paths and line references."
        ),
        allowed_tools=READ_ONLY_TOOL_NAMES | {"bash"},
        default_max_turns=8,
        can_mutate_workspace=False,
    ),
    "coder": AgentRoleSpec(
        role="coder",
        description="Scoped implementation subagent. Can read, edit, write, and run tests under the parent's PolicyGuard and CheckpointManager.",
        system_prompt=(
            "You are a scoped Coder subagent working for a Coordinator coding agent. "
            "Make minimal, well-tested changes strictly within the scope of your assigned task, "
            "verify your edits, and return a concise summary of modified files and test results."
        ),
        allowed_tools=READ_ONLY_TOOL_NAMES | {"write", "edit", "bash"},
        default_max_turns=12,
        can_mutate_workspace=True,
    ),
}


@dataclass(frozen=True, slots=True)
class SubagentTaskSpec:
    role: SubagentRole
    task: str
    focus_files: tuple[str, ...] = ()
    max_turns: int | None = None


@dataclass(frozen=True, slots=True)
class SubagentRunRecord:
    run_id: str
    role: SubagentRole
    task: str
    focus_files: tuple[str, ...]
    status: SubagentStatus
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    total_tokens: int
    cost_usd: float
    duration_ms: int
    summary: str
    error: str | None = None
    model_key: str = ""
    partial_fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "role": self.role,
            "task": self.task,
            "focus_files": list(self.focus_files),
            "status": self.status,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "duration_ms": self.duration_ms,
            "summary": self.summary,
            "error": self.error,
            "model_key": self.model_key,
            "partial_fallback_used": self.partial_fallback_used,
        }


class RoleRegistry:
    """Declarative registry of subagent role contracts (extensible for custom/domain experts)."""

    def __init__(self, specs: Mapping[str, AgentRoleSpec] | None = None) -> None:
        self._specs: dict[str, AgentRoleSpec] = dict(specs) if specs is not None else dict(ROLE_SPECS)

    @classmethod
    def default(cls) -> RoleRegistry:
        return cls(ROLE_SPECS)

    def register(self, spec: AgentRoleSpec) -> None:
        self._specs[spec.role] = spec

    def get(self, role: str) -> AgentRoleSpec | None:
        return self._specs.get(role)

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def render_directory(self) -> str:
        lines = ["Available subagent roles:"]
        for spec in self._specs.values():
            mode = "mutating" if spec.can_mutate_workspace else "read-only"
            lines.append(f"- {spec.role} ({mode}): {spec.description}")
        return "\n".join(lines)

    def __contains__(self, role: object) -> bool:
        return isinstance(role, str) and role in self._specs


class SubagentOrchestrator:
    """
    Spawns and coordinates context-isolated subagents via a narrow RuntimeContext facade.

    Key engineering guarantees:
    1. Context isolation: each subagent runs in an ephemeral SessionManager so exploratory
       tool noise never pollutes the Coordinator's prompt cache.
    2. Least privilege: tool allowlists are physically enforced per role via RoleRegistry.
    3. Recursion guard: child sessions never receive delegation tools.
    4. Write serialization: read-only roles fan out concurrently up to `max_concurrency`, while
       mutating roles acquire a write lock and anchor file checkpoints to the parent session leaf.
    5. Shared accounting & cancellation: subagent usage records into RuntimeContext.usage_ledger
       and parent `cancel_event` stops all active subagents.
    """

    def __init__(
        self,
        parent_or_ctx: AgentSession | RuntimeContext,
        *,
        max_concurrency: int = 3,
        max_parallel_tasks: int = 4,
        max_summary_chars: int = 3_500,
        default_wall_time_sec: float = 180.0,
        event_sink: SubagentEventSink | None = None,
        model_override: ModelSpec | None = None,
        role_models: Mapping[SubagentRole, ModelSpec] | None = None,
        auto_heterogeneous_routing: bool = False,
        role_registry: RoleRegistry | None = None,
    ) -> None:
        if isinstance(parent_or_ctx, RuntimeContext):
            self._ctx = parent_or_ctx
        else:
            self._ctx = parent_or_ctx.runtime_context()
        self.role_registry = role_registry or RoleRegistry.default()
        self.max_concurrency = max(1, max_concurrency)
        self.max_parallel_tasks = max(1, max_parallel_tasks)
        self.max_summary_chars = max(500, max_summary_chars)
        self.default_wall_time_sec = default_wall_time_sec
        self.event_sink = event_sink
        self.model_override = model_override
        self.role_models: dict[SubagentRole, ModelSpec] = dict(role_models) if role_models else {}
        self.auto_heterogeneous_routing = auto_heterogeneous_routing
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._write_lock = asyncio.Lock()
        self.records: list[SubagentRunRecord] = []

    def resolve_model_for_role(self, role: SubagentRole) -> ModelSpec:
        """
        Choose the model for a subagent role:
        1. Explicit per-role `role_models[role]`
        2. Global `model_override`
        3. Automatic heterogeneous routing (read-only scout roles -> cheaper fast sibling model)
        4. Parent Coordinator model
        """
        if role in self.role_models:
            return self.role_models[role]
        if self.model_override is not None:
            return self.model_override
        spec = self.role_registry.get(role)
        if self.auto_heterogeneous_routing and spec is not None and not spec.can_mutate_workspace:
            return default_scout_model_for(self._ctx.model)
        return self._ctx.model

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self.event_sink is None:
            return
        res = self.event_sink(payload)
        if inspect.isawaitable(res):
            await res

    def _select_tools(self, spec: AgentRoleSpec) -> list[AgentTool]:
        """Filter parent's tools to the role allowlist and strip all delegation tools (recursion guard)."""
        selected: list[AgentTool] = []
        for tool in self._ctx.get_tools():
            if tool.name in DELEGATION_TOOL_NAMES:
                continue
            if tool.name in spec.allowed_tools:
                selected.append(tool)
        return selected

    def _build_child_prompt(self, task_spec: SubagentTaskSpec) -> str:
        if not task_spec.focus_files:
            return task_spec.task
        files_text = "\n".join(f"- {p}" for p in task_spec.focus_files)
        return f"{task_spec.task}\n\nFocus files:\n{files_text}"

    def _truncate_summary(self, text: str) -> str:
        cleaned = text.strip()
        if len(cleaned) <= self.max_summary_chars:
            return cleaned
        return cleaned[: self.max_summary_chars] + "\n...[truncated by SubagentOrchestrator to protect parent context]"

    def _extract_partial_findings(
        self,
        child_session: SessionManager,
        *,
        status: SubagentStatus,
        error_msg: str | None,
    ) -> str:
        """
        Graceful failure fallback: when a subagent hits budget_exceeded/error/cancelled before
        emitting a final summary, harvest concrete file paths and tool findings from its ephemeral
        session so the Coordinator does not lose exploratory work.
        """
        branch = child_session.get_branch()
        inspected_files: list[str] = []
        tool_highlights: list[str] = []
        seen_files: set[str] = set()

        for entry in branch:
            if not isinstance(entry, MessageEntry):
                continue
            msg = entry.message
            if isinstance(msg, AssistantMessage):
                for tc in msg.tool_calls:
                    raw_path = tc.arguments.get("path")
                    if isinstance(raw_path, str) and raw_path.strip() and raw_path.strip() not in seen_files:
                        seen_files.add(raw_path.strip())
                        inspected_files.append(raw_path.strip())
            elif isinstance(msg, ToolResultMessage):
                snippet = " ".join(msg.text.strip().split())
                if snippet:
                    tag = "ERR" if msg.is_error else "OK"
                    tool_highlights.append(f"- [{msg.tool_name}:{tag}] {snippet[:180]}")

        lines = [
            f"[PARTIAL FALLBACK: subagent stopped with status={status}"
            + (f" ({error_msg})" if error_msg else "")
            + "; recovered clues for Coordinator]"
        ]
        if inspected_files:
            lines.append("Inspected files: " + ", ".join(inspected_files[:12]))
        if tool_highlights:
            lines.append("Recent tool findings:")
            lines.extend(tool_highlights[-6:])
        if not inspected_files and not tool_highlights:
            lines.append(error_msg or "(no tool findings captured before termination)")
        return "\n".join(lines)

    async def run_task(
        self,
        task_spec: SubagentTaskSpec,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> SubagentRunRecord:
        spec = self.role_registry.get(task_spec.role)
        if spec is None:
            raise ValueError(
                f"Unknown subagent role '{task_spec.role}'. Choose from: {', '.join(self.role_registry.names())}"
            )
        run_id = f"sub_{uuid.uuid4().hex[:8]}"
        t0 = time.monotonic()

        await self._emit(
            {
                "type": "subagent_start",
                "run_id": run_id,
                "role": spec.role,
                "task": task_spec.task,
                "focus_files": list(task_spec.focus_files),
            }
        )

        # Acquire concurrency semaphore; mutating coder tasks additionally serialize writes
        async with self._semaphore:
            if spec.can_mutate_workspace:
                async with self._write_lock:
                    record = await self._execute_isolated(run_id, spec, task_spec, t0, cancel_event)
            else:
                record = await self._execute_isolated(run_id, spec, task_spec, t0, cancel_event)

        self.records.append(record)
        await self._emit({"type": "subagent_end", **record.to_dict()})
        return record

    async def run_parallel(
        self,
        tasks: Sequence[SubagentTaskSpec],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[SubagentRunRecord]:
        if not tasks:
            return []
        if len(tasks) > self.max_parallel_tasks:
            raise ValueError(
                f"Requested {len(tasks)} parallel subagents, exceeding max_parallel_tasks={self.max_parallel_tasks}."
            )
        coros = [self.run_task(t, cancel_event=cancel_event) for t in tasks]
        results = await asyncio.gather(*coros)
        return list(results)

    async def _execute_isolated(
        self,
        run_id: str,
        spec: AgentRoleSpec,
        task_spec: SubagentTaskSpec,
        start_monotonic: float,
        cancel_event: asyncio.Event | None,
    ) -> SubagentRunRecord:
        child_model = self.resolve_model_for_role(spec.role)
        if cancel_event is not None and cancel_event.is_set():
            return SubagentRunRecord(
                run_id=run_id,
                role=spec.role,
                task=task_spec.task,
                focus_files=task_spec.focus_files,
                status="cancelled",
                turns=0,
                tool_calls=0,
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                duration_ms=int((time.monotonic() - start_monotonic) * 1000),
                summary="Cancelled before subagent started.",
                model_key=child_model.key,
            )

        max_turns = max(1, min(task_spec.max_turns or spec.default_max_turns, 20))
        child_session_mgr = SessionManager.in_memory(cwd=str(self._ctx.cwd))
        child_tools = self._select_tools(spec)
        parent_anchor_id = self._ctx.get_leaf_id()

        async def _child_before_tool(
            _assistant_msg: AssistantMessage,
            tool_call: ToolCallContent,
        ) -> BeforeToolCallResult | None:
            # Anchor mutating file writes to the PARENT session leaf so parent /rollback reverts them atomically
            if spec.can_mutate_workspace and tool_call.name in ("write", "edit"):
                raw_path = tool_call.arguments.get("path")
                if isinstance(raw_path, str) and raw_path.strip():
                    self._ctx.capture_checkpoint(raw_path.strip(), parent_anchor_id)
            return None

        trace = self._ctx.trace
        sub_cm = (
            trace.span(
                "subagent",
                "multi_agent",
                spec.role,
                attributes={
                    "run_id": run_id,
                    "role": spec.role,
                    "model": child_model.key,
                    "max_turns": max_turns,
                    "focus_files": list(task_spec.focus_files),
                    "task": task_spec.task[:240],
                },
            )
            if trace is not None
            else nullcontext(None)
        )

        with sub_cm as sub_span:
            child_agent = AgentSession(
                model=child_model,
                session=child_session_mgr,
                tools=child_tools,
                system_prompt=spec.system_prompt,
                registry=self._ctx.registry,
                api_key=self._ctx.api_key,
                cache_retention=self._ctx.cache_retention,
                thinking_level=self._ctx.thinking_level,
                tool_execution_mode="parallel",
                max_turns=max_turns,
                budget_config=BudgetConfig(
                    max_turns=max_turns,
                    max_wall_time_sec=self.default_wall_time_sec,
                    max_consecutive_identical_errors=3,
                ),
                retry_config=self._ctx.retry_config,
                fallback_models=self._ctx.fallback_models,
                policy_guard=self._ctx.policy_guard,
                checkpoint_manager=None,  # Handled via _child_before_tool anchored to parent leaf
                skill_registry=self._ctx.skill_registry,
                masking_policy=MaskingPolicy(enabled=True),
                inject_repo_map=False,
                before_tool_call=_child_before_tool,
                trace=trace,
            )

            turns = 0
            tool_calls = 0
            status: SubagentStatus = "completed"
            error_msg: str | None = None
            last_assistant_text = ""

            try:
                stream = child_agent.prompt(self._build_child_prompt(task_spec), cancel_event=cancel_event)
                async for ev in stream:
                    if isinstance(ev, ToolExecutionStartEvent):
                        tool_calls += 1
                        await self._emit(
                            {
                                "type": "subagent_tool",
                                "run_id": run_id,
                                "role": spec.role,
                                "tool_name": ev.tool_call.name,
                                "status": "running",
                            }
                        )
                    elif isinstance(ev, ToolExecutionEndEvent):
                        await self._emit(
                            {
                                "type": "subagent_tool",
                                "run_id": run_id,
                                "role": spec.role,
                                "tool_name": ev.tool_call.name,
                                "status": "error" if ev.result.is_error else "ok",
                            }
                        )
                    elif isinstance(ev, TurnEndEvent):
                        turns += 1
                        if ev.assistant_message.text.strip():
                            last_assistant_text = ev.assistant_message.text.strip()
                        if ev.assistant_message.stop_reason == "aborted":
                            status = "cancelled"
                        elif ev.assistant_message.stop_reason == "error":
                            status = "error"
                            error_msg = ev.assistant_message.error_message
                    elif isinstance(ev, BudgetExceededEvent):
                        status = "budget_exceeded"
                        error_msg = f"{ev.reason}: {ev.detail}"
                await stream.result()
            except Exception as exc:
                status = "error"
                error_msg = str(exc)

            if cancel_event is not None and cancel_event.is_set() and status == "completed":
                status = "cancelled"

            usage = child_agent.cumulative_usage()
            self._ctx.usage_ledger.record(f"subagent:{spec.role}", usage)
            duration_ms = int((time.monotonic() - start_monotonic) * 1000)
            partial_fallback_used = False
            if status != "completed":
                # Non-completed runs (budget_exceeded/error/cancelled) always recover
                # tool findings so pre-tool chatter never hides actual tool results.
                recovered = self._extract_partial_findings(
                    child_session_mgr,
                    status=status,
                    error_msg=error_msg,
                )
                if last_assistant_text:
                    summary_body = f"{recovered}\nLast assistant note: {last_assistant_text[:400]}"
                else:
                    summary_body = recovered
                partial_fallback_used = True
            elif last_assistant_text:
                summary_body = last_assistant_text
            else:
                summary_body = error_msg or "(subagent produced no text output)"

            if sub_span is not None:
                sub_span.update_attributes(
                    {
                        "status": status,
                        "turns": turns,
                        "tool_calls": tool_calls,
                        "total_tokens": usage.total_tokens,
                        "cost_usd": round(usage.cost.total, 6),
                        "partial_fallback_used": partial_fallback_used,
                    }
                )
                if status == "error":
                    sub_span.mark_error(error_msg or "Subagent failed")
                elif status == "budget_exceeded":
                    sub_span.mark_error(error_msg or "Subagent budget exceeded", status="budget_exceeded")
                elif status == "cancelled":
                    sub_span.status = "cancelled"

        return SubagentRunRecord(
            run_id=run_id,
            role=spec.role,
            task=task_spec.task,
            focus_files=task_spec.focus_files,
            status=status,
            turns=turns,
            tool_calls=tool_calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost.total,
            duration_ms=duration_ms,
            summary=self._truncate_summary(summary_body),
            error=error_msg,
            model_key=child_model.key,
            partial_fallback_used=partial_fallback_used,
        )

    def totals(self) -> dict[str, Any]:
        by_role: dict[str, dict[str, Any]] = {}
        for r in self.records:
            bucket = by_role.setdefault(
                r.role,
                {"runs": 0, "tokens": 0, "cost_usd": 0.0, "models": set()},
            )
            bucket["runs"] += 1
            bucket["tokens"] += r.total_tokens
            bucket["cost_usd"] += r.cost_usd
            if r.model_key:
                bucket["models"].add(r.model_key)
        serialized_roles = {
            role: {
                "runs": b["runs"],
                "tokens": b["tokens"],
                "cost_usd": b["cost_usd"],
                "models": sorted(b["models"]),
            }
            for role, b in by_role.items()
        }
        return {
            "runs": len(self.records),
            "total_tokens": sum(r.total_tokens for r in self.records),
            "total_cost_usd": sum(r.cost_usd for r in self.records),
            "total_tool_calls": sum(r.tool_calls for r in self.records),
            "by_role": serialized_roles,
        }
