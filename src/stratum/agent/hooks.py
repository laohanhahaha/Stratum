"""Ordered Harness Hook pipeline, shared UsageLedger, and decoupled built-in lifecycle hooks."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from stratum.ai.types import (
    AssistantMessage,
    CostBreakdown,
    LLMMessage,
    TextContent,
    ToolCallContent,
    Usage,
)
from stratum.codeintel.diagnostics import (
    compute_changed_lines,
    format_diagnostics,
    run_post_edit_diagnostics,
)
from stratum.context import should_compact

from .types import (
    AfterToolCallHook,
    AfterToolCallResult,
    AgentLoopConfig,
    AgentToolResult,
    BeforeToolCallHook,
    BeforeToolCallResult,
    tool_to_schema,
)

if TYPE_CHECKING:
    from stratum.policy.guard import WorkspacePolicyGuard
    from stratum.recovery.checkpoint import CheckpointManager

    from .runtime import AgentSession


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _sum_usages(items: Sequence[Usage]) -> Usage:
    in_tok = out_tok = cache_r = cache_w = reason = 0
    c_in = c_out = c_cr = c_cw = 0.0
    for u in items:
        in_tok += u.input_tokens
        out_tok += u.output_tokens
        cache_r += u.cache_read_tokens
        cache_w += u.cache_write_tokens
        reason += u.reasoning_tokens
        c_in += u.cost.input
        c_out += u.cost.output
        c_cr += u.cost.cache_read
        c_cw += u.cost.cache_write
    return Usage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cache_r,
        cache_write_tokens=cache_w,
        reasoning_tokens=reason,
        cost=CostBreakdown(input=c_in, output=c_out, cache_read=c_cr, cache_write=c_cw),
    )


@dataclass(slots=True)
class UsageLedger:
    """Shared usage accumulator aggregating external/subagent spend alongside parent session spend."""

    _entries: list[tuple[str, Usage]] = field(default_factory=list)

    def record(self, source: str, usage: Usage) -> None:
        self._entries.append((source, usage))

    def total(self, *, prefix: str | None = None) -> Usage:
        selected = [u for src, u in self._entries if prefix is None or src.startswith(prefix)]
        return _sum_usages(selected)

    def by_source(self) -> dict[str, Usage]:
        grouped: dict[str, list[Usage]] = {}
        for src, usage in self._entries:
            grouped.setdefault(src, []).append(usage)
        return {src: _sum_usages(items) for src, items in grouped.items()}


class HarnessHook(Protocol):
    """Lifecycle extension point attached around the cohesive AgentSession/loop kernel."""

    name: str
    priority: int

    def on_setup(self, session: AgentSession) -> None: ...

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None: ...

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None: ...

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None: ...


class BaseHarnessHook:
    """Convenience base class with no-op lifecycle defaults; lower `priority` runs first."""

    name: str = "unnamed_hook"
    priority: int = 100

    def on_setup(self, session: AgentSession) -> None:
        return None

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        return None

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        return None

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        return None


HookDecisionObserver = Callable[[str, str, str, float, dict[str, Any]], None]


class HookPipeline:
    """Stable priority-ordered chain of HarnessHooks with short-circuiting `before_tool`."""

    def __init__(
        self,
        hooks: Sequence[HarnessHook] = (),
        *,
        on_hook_decision: HookDecisionObserver | None = None,
    ) -> None:
        self._items: list[tuple[int, HarnessHook]] = []
        self._seq = 0
        self.on_hook_decision: HookDecisionObserver | None = on_hook_decision
        for hook in hooks:
            self.add(hook)

    def add(self, hook: HarnessHook) -> None:
        self._items = [(seq, h) for seq, h in self._items if h.name != hook.name]
        self._seq += 1
        self._items.append((self._seq, hook))
        self._items.sort(key=lambda pair: (pair[1].priority, pair[0]))

    def remove(self, name: str) -> bool:
        before = len(self._items)
        self._items = [(seq, h) for seq, h in self._items if h.name != name]
        return len(self._items) != before

    def get(self, name: str) -> HarnessHook | None:
        for _, h in self._items:
            if h.name == name:
                return h
        return None

    def names(self) -> tuple[str, ...]:
        return tuple(h.name for _, h in self._items)

    def all(self) -> tuple[HarnessHook, ...]:
        return tuple(h for _, h in self._items)

    def run_setup(self, session: AgentSession) -> None:
        for _, hook in self._items:
            hook.on_setup(session)

    async def run_before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        current = messages
        changed = False
        for _, hook in self._items:
            t0 = time.perf_counter()
            updated = await hook.before_turn(session, current, config, cancel_event=cancel_event)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if updated is not None:
                prev_len = len(current)
                current = list(updated)
                changed = True
                if self.on_hook_decision is not None:
                    self.on_hook_decision(
                        hook.name,
                        "before_turn",
                        "mutated",
                        elapsed_ms,
                        {"messages_before": prev_len, "messages_after": len(current)},
                    )
        return current if changed else None

    async def run_before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        for _, hook in self._items:
            t0 = time.perf_counter()
            decision = await hook.before_tool(assistant_msg, tool_call)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if decision is not None and decision.should_block:
                if self.on_hook_decision is not None:
                    self.on_hook_decision(
                        hook.name,
                        "before_tool",
                        "blocked",
                        elapsed_ms,
                        {
                            "tool_name": tool_call.name,
                            "decision": decision.effective_decision,
                            "reason": decision.reason,
                        },
                    )
                return decision
        return None

    async def run_after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        current = result
        changed = False
        for _, hook in self._items:
            t0 = time.perf_counter()
            override = await hook.after_tool(assistant_msg, tool_call, current)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if override is not None:
                current = AgentToolResult(
                    content=override.content if override.content is not None else current.content,
                    is_error=override.is_error if override.is_error is not None else current.is_error,
                    details=override.details if override.details is not None else current.details,
                )
                changed = True
                if self.on_hook_decision is not None:
                    self.on_hook_decision(
                        hook.name,
                        "after_tool",
                        "mutated",
                        elapsed_ms,
                        {
                            "tool_name": tool_call.name,
                            "is_error": current.is_error,
                            "diagnostics_checked": bool(current.details.get("diagnostics_checked")),
                        },
                    )
        if not changed:
            return None
        return AfterToolCallResult(
            content=current.content,
            is_error=current.is_error,
            details=current.details,
        )


# --- Built-in decoupled Harness Hooks ---


class PolicyHook(BaseHarnessHook):
    """Runs WorkspacePolicyGuard (path confinement, PlanMode, shell allow/deny/require_approval)."""

    name = "policy"
    priority = 10

    def __init__(self, guard: WorkspacePolicyGuard) -> None:
        self.guard = guard

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        return await self.guard.before_tool_call(assistant_msg, tool_call)


class ContextGovernanceHook(BaseHarnessHook):
    """Runs tiered compaction threshold check followed by Epoch observation masking."""

    name = "context_governance"
    priority = 20

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        tool_schemas = [tool_to_schema(t) for t in session.tools]
        effective_sys = session._effective_system_blocks()
        if should_compact(
            session.session.get_branch(),
            session.model,
            session.compaction_settings,
            system_blocks=effective_sys,
            tools=tool_schemas,
        ):
            comp = await session.compact(cancel_event=cancel_event)
            if comp is not None:
                return session.active_messages
        collapsed = session.maybe_collapse_epoch()
        if collapsed is not None:
            return session.active_messages
        return None


class CheckpointHook(BaseHarnessHook):
    """Captures pre-write file snapshots anchored to the active session tree leaf."""

    name = "checkpoint"
    priority = 30

    def __init__(
        self,
        manager: CheckpointManager,
        get_leaf_id: Callable[[], str | None],
        *,
        mutating_tools: frozenset[str] = frozenset({"write", "edit"}),
    ) -> None:
        self.manager = manager
        self.get_leaf_id = get_leaf_id
        self.mutating_tools = mutating_tools

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        if tool_call.name in self.mutating_tools:
            raw_path = tool_call.arguments.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                self.manager.capture_before_write(
                    raw_path.strip(),
                    anchor_entry_id=self.get_leaf_id(),
                )
        return None


class DiffDiagnosticsHook(BaseHarnessHook):
    """
    Decoupled post-edit verifier: snapshots file contents before `edit`/`write` and appends
    diff-scoped syntax + lint diagnostics in `after_tool` (skips if tool already ran diagnostics).
    """

    name = "diff_diagnostics"
    priority = 50

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._pre_edit_text: dict[str, str | None] = {}

    def _resolve(self, raw_path: str) -> tuple[Path, str]:
        p = Path(raw_path)
        abs_path = p.resolve() if p.is_absolute() else (self.cwd / p).resolve()
        try:
            rel_path = abs_path.relative_to(self.cwd).as_posix()
        except ValueError:
            rel_path = abs_path.as_posix()
        return abs_path, rel_path

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        if tool_call.name not in ("edit", "write"):
            return None
        raw_path = tool_call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        abs_path, _ = self._resolve(raw_path.strip())
        original: str | None = None
        if abs_path.exists():
            try:
                original = abs_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                original = None
        self._pre_edit_text[tool_call.id] = original
        return None

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        original = self._pre_edit_text.pop(tool_call.id, None)
        if result.is_error or tool_call.name not in ("edit", "write"):
            return None
        # Avoid duplicate diagnostics if EditTool/WriteTool already ran inline diagnostics
        if result.details.get("diagnostics_checked"):
            return None
        raw_path = tool_call.arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        abs_path, rel_path = self._resolve(raw_path.strip())
        if not abs_path.exists():
            return None
        try:
            updated = abs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        changed = compute_changed_lines(original, updated) if original is not None else None
        diags = await run_post_edit_diagnostics(
            self.cwd,
            abs_path,
            rel_path,
            changed_lines=changed,
        )
        new_details = dict(result.details)
        new_details["diagnostics_count"] = len(diags)
        new_details["diagnostics_checked"] = True
        if not diags:
            return AfterToolCallResult(details=new_details)
        base_text = "\n".join(c.text for c in result.content)
        sep = "\n\n" if tool_call.name == "write" else "\n"
        return AfterToolCallResult(
            content=(TextContent(text=f"{base_text}{sep}{format_diagnostics(diags)}"),),
            details=new_details,
        )


class CallbackHook(BaseHarnessHook):
    """Wraps legacy single before_tool_call / after_tool_call callbacks into the HookPipeline."""

    def __init__(
        self,
        *,
        name: str = "user_callbacks",
        priority: int = 20,
        before_tool_call: BeforeToolCallHook | None = None,
        after_tool_call: AfterToolCallHook | None = None,
    ) -> None:
        self.name = name
        self.priority = priority
        self._before = before_tool_call
        self._after = after_tool_call

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        if self._before is None:
            return None
        return await _maybe_await(self._before(assistant_msg, tool_call))

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        if self._after is None:
            return None
        return await _maybe_await(self._after(assistant_msg, tool_call, result))
