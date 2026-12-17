"""Ordered Kernel HookPipeline, shared UsageLedger, and domain-agnostic lifecycle hooks."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    ToolCallContent,
    Usage,
)

from .context_policy import ContextPolicy, ContextTurn, compaction_only
from .types import (
    AfterToolCallHook,
    AfterToolCallResult,
    AgentLoopConfig,
    AgentToolResult,
    BeforeToolCallHook,
    BeforeToolCallResult,
)

if TYPE_CHECKING:
    from .runtime import AgentSession


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


@dataclass(slots=True)
class UsageLedger:
    """Shared usage accumulator aggregating external/subagent spend alongside parent session spend."""

    _entries: list[tuple[str, Usage]] = field(default_factory=list)
    _indices: dict[str, int] = field(default_factory=dict)

    def record(self, source: str, usage: Usage, *, key: str | None = None) -> None:
        if key is not None:
            if key in self._indices:
                self._entries[self._indices[key]] = (source, usage)
                return
            self._indices[key] = len(self._entries)
        self._entries.append((source, usage))

    def total(self, *, prefix: str | None = None) -> Usage:
        selected = [u for src, u in self._entries if prefix is None or src.startswith(prefix)]
        return Usage.combine(selected)

    def by_source(self) -> dict[str, Usage]:
        grouped: dict[str, list[Usage]] = {}
        for src, usage in self._entries:
            grouped.setdefault(src, []).append(usage)
        return {src: Usage.combine(items) for src, items in grouped.items()}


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

    def on_teardown(self, session: AgentSession) -> None:
        return None

    def on_state_restored(self, session: AgentSession) -> None:
        """Optional hook called after branch navigation or rollback so plugins can refresh state."""
        del session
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

    async def on_tool_allowed(
        self, assistant_msg: AssistantMessage, tool_call: ToolCallContent
    ) -> Callable[[], None] | None:
        """Optionally return cleanup to run if a later preparation step fails."""
        return None

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        return None


HookDecisionObserver = Callable[[str, str, str, float, dict[str, Any]], None]


def hook_resource_owner(name: str) -> str:
    """Canonical resource owner tag for tools and guidance registered by a HarnessHook."""
    return f"hook:{name}"


class HookExecutionError(RuntimeError):
    def __init__(self, name: str, phase: str) -> None:
        self.name = name
        self.phase = phase
        super().__init__(f"Hook '{name}' failed during {phase}")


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
        self._session: AgentSession | None = None
        self._configuring = False
        self._active_owner: str | None = None
        self.on_hook_decision: HookDecisionObserver | None = on_hook_decision
        for hook in hooks:
            self.add(hook)

    @property
    def active_owner(self) -> str | None:
        """Resource owner tag active during a hook's setup/teardown lifecycle, if any."""
        return self._active_owner

    def _check_idle(self) -> None:
        if self._configuring:
            raise RuntimeError("Cannot change hooks inside setup or teardown")
        if self._session is not None and self._session.is_running:
            raise RuntimeError("Change hooks between prompts, after the active run finishes")

    def add(self, hook: HarnessHook) -> None:
        self._check_idle()
        if not hook.name.strip():
            raise ValueError("Hook name cannot be empty")
        if self.get(hook.name) is not None:
            raise ValueError(f"Hook '{hook.name}' already registered. Use replace() explicitly.")
        if self._session is not None:
            self._setup(hook, self._session)
        self._seq += 1
        self._items.append((self._seq, hook))
        self._items.sort(key=lambda pair: (pair[1].priority, pair[0]))

    def replace(self, hook: HarnessHook) -> None:
        """Reconfigure an existing hook without changing its tie-break order."""
        self._check_idle()
        for index, (order, previous) in enumerate(self._items):
            if previous.name != hook.name:
                continue
            if previous is hook:
                return
            if self._session is not None:
                self._teardown(previous, self._session)
                try:
                    self._setup(hook, self._session)
                except Exception:
                    self._setup(previous, self._session)
                    raise
            self._items[index] = (order, hook)
            self._items.sort(key=lambda pair: (pair[1].priority, pair[0]))
            return
        raise KeyError(f"Unknown hook '{hook.name}'")

    def remove(self, name: str) -> bool:
        self._check_idle()
        hook = self.get(name)
        if hook is None:
            return False
        if self._session is not None:
            self._teardown(hook, self._session)
        self._items = [(order, item) for order, item in self._items if item is not hook]
        return True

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
        self._check_idle()
        if self._session is session:
            return
        if self._session is not None:
            raise RuntimeError("Hook pipeline already bound to a different session")
        with ExitStack() as rollback:
            for hook in self.all():
                self._setup(hook, session)
                rollback.callback(self._teardown, hook, session)
            self._session = session
            rollback.pop_all()

    def run_state_restored(self, session: AgentSession) -> None:
        """Notify all hooks after branch navigation or state rollback."""
        for _, hook in self._items:
            restore = getattr(hook, "on_state_restored", None)
            if restore is not None:
                restore(session)

    def run_policy_changed(self, session: AgentSession) -> None:
        for _, hook in self._items:
            changed = getattr(hook, "on_policy_changed", None)
            if changed is not None:
                changed(session)

    def run_request_accepted(self, session: AgentSession) -> None:
        """Commit optional request projections only after the window guard succeeds."""
        for _, hook in self._items:
            accepted = getattr(hook, "on_request_accepted", None)
            if accepted is not None:
                accepted(session)

    def _setup(self, hook: HarnessHook, session: AgentSession) -> None:
        try:
            with self._phase(hook, "on_setup"):
                hook.on_setup(session)
        except Exception:
            self._teardown(hook, session)
            raise

    def _teardown(self, hook: HarnessHook, session: AgentSession) -> None:
        teardown = getattr(hook, "on_teardown", None)
        try:
            if teardown is not None:
                with self._phase(hook, "on_teardown"):
                    teardown(session)
        finally:
            session._release_owner_resources(hook_resource_owner(hook.name))

    @contextmanager
    def _phase(self, hook: HarnessHook, phase: str) -> Iterator[float]:
        started = time.perf_counter()
        lifecycle = phase in ("on_setup", "on_teardown")
        prev_owner = self._active_owner
        if lifecycle:
            self._configuring = True
            self._active_owner = hook_resource_owner(hook.name)
        try:
            yield started
        except Exception as exc:
            if self.on_hook_decision is not None:
                attributes = {"reason": f"{type(exc).__name__}: {exc}"}
                if phase in ("before_tool", "on_tool_allowed"):
                    attributes["decision"] = "deny"
                self.on_hook_decision(
                    hook.name,
                    phase,
                    "error",
                    (time.perf_counter() - started) * 1000.0,
                    attributes,
                )
            raise HookExecutionError(hook.name, phase) from exc
        finally:
            if lifecycle:
                self._configuring = False
                self._active_owner = prev_owner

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
            with self._phase(hook, "before_turn") as t0:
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
            try:
                with self._phase(hook, "before_tool") as t0:
                    decision = await hook.before_tool(assistant_msg, tool_call)
            except HookExecutionError as exc:
                return BeforeToolCallResult.deny(str(exc))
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
        try:
            with ExitStack() as rollback:
                for _, hook in self._items:
                    prepare = getattr(hook, "on_tool_allowed", None)
                    if prepare is None:
                        continue
                    with self._phase(hook, "on_tool_allowed"):
                        undo = await prepare(assistant_msg, tool_call)
                        if undo is not None:
                            rollback.callback(undo)
                rollback.pop_all()
        except HookExecutionError as exc:
            return BeforeToolCallResult.deny(str(exc))
        return None

    async def run_after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        current = result
        changed = False
        failed = False
        for _, hook in self._items:
            try:
                with self._phase(hook, "after_tool") as t0:
                    override = await hook.after_tool(assistant_msg, tool_call, current)
            except HookExecutionError as exc:
                if not failed:
                    current = AgentToolResult.text(
                        f"{exc}. Tool may have already run. Check state before retrying.",
                        is_error=True,
                        details={"hook_error": exc.name, "phase": exc.phase, "tool_is_error": result.is_error},
                    )
                    failed = changed = True
                continue
            if failed:
                continue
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


# --- Built-in Kernel Lifecycle Hooks ---


class PolicyHook(BaseHarnessHook):
    """Wraps a domain AccessPolicy in the Kernel pipeline."""

    name = "policy"
    priority = 10

    def __init__(self, guard: Any) -> None:
        self.guard = guard
        self._session: AgentSession | None = None

    def on_setup(self, session: AgentSession) -> None:
        self._session = session

    def on_teardown(self, session: AgentSession) -> None:
        if self._session is session:
            self._session = None

    async def before_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> BeforeToolCallResult | None:
        tool = self._session.get_tool(tool_call.name) if self._session is not None else None
        role_registry = self._session.active_role_registry() if self._session is not None else None
        fn = self.guard.before_tool_call
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        if "tool" in sig.parameters:
            kwargs["tool"] = tool
        if "role_registry" in sig.parameters:
            kwargs["role_registry"] = role_registry
        return await _maybe_await(fn(assistant_msg, tool_call, **kwargs))


class ContextGovernanceHook(BaseHarnessHook):
    """Run one selected ContextPolicy against the current turn's context view."""

    name = "context_governance"
    priority = 20

    def __init__(self, policy: ContextPolicy = compaction_only) -> None:
        self.policy = policy

    def on_teardown(self, session: AgentSession) -> None:
        session.background_compaction.invalidate()

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        async def compact() -> list[LLMMessage] | None:
            entry = await session.compact(cancel_event=cancel_event)
            return session.active_messages if entry is not None else None

        async def prefetch(resident: bool) -> list[LLMMessage] | None:
            leaf = session.session.leaf_id
            entry = await session.background_compaction.before_turn(session, config, cancel_event, resident=resident)
            return session.active_messages if entry is not None or session.session.leaf_id != leaf else None

        turn = ContextTurn(tuple(messages), config.model, session.should_compact, compact, prefetch)
        selected = await _maybe_await(self.policy(turn))
        return list(selected) if selected is not None else None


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
