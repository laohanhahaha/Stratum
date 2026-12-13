"""Session-local summary prefetch. Only the foreground turn may commit a draft."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from stratum.ai.registry import ProviderRegistry
from stratum.ai.types import ModelSpec, SystemBlock, ToolSchema, Usage
from stratum.context.compaction import (
    CompactionResult,
    CompactionSettings,
    compute_compaction_threshold,
    input_safety_limit,
    prefetch_threshold,
)
from stratum.context.token_counter import estimate_branch_context_tokens
from stratum.session.entries import CompactionEntry, MessageEntry

from .types import AgentLoopConfig

if TYPE_CHECKING:
    from stratum.session.store import SessionManager

    from .runtime import AgentSession
    from .trace import TraceRecorder


@dataclass(slots=True)
class _Draft:
    model: ModelSpec
    registry: ProviderRegistry
    system_blocks: list[SystemBlock]
    tools: list[ToolSchema]
    trace: TraceRecorder | None
    anchor: str
    depth: int
    summary_model: ModelSpec | None
    summary_policy: object
    contributor_names: tuple[str, ...]
    settings: CompactionSettings
    version: int
    resident: bool
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    usage: list[Usage] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    elapsed_ms: float = 0
    task: asyncio.Task[CompactionResult | None] = field(init=False)

    def valid(self, agent: AgentSession) -> bool:
        branch = agent.session.get_branch()
        return (
            agent.model == self.model and agent.summary_model == self.summary_model
            and agent.context_engine.summary_policy == self.summary_policy
            and tuple(c.name for c in agent.context_engine.contributors) == self.contributor_names
            and self.settings == agent.compaction_settings and self.version == agent.session.navigation_version
            and not self.cancel.is_set() and agent.registry is self.registry
            and agent.system_blocks == self.system_blocks and self.tools == agent.tool_schemas()
            and len(branch) >= self.depth and branch[self.depth - 1].id == self.anchor
            and all(isinstance(entry, MessageEntry) for entry in branch[self.depth:])
        )


class BackgroundCompaction:
    def __init__(self, session: SessionManager) -> None:
        self._session = session
        self._draft: _Draft | None = None
        self.waiting = False
        self._resident = False
        self._committing = False

    @property
    def state(self) -> Literal["idle", "running", "ready", "committing", "failed"]:
        if self._committing:
            return "committing"
        draft = self._draft
        if draft is None:
            return "idle"
        if not draft.task.done():
            return "running"
        if draft.task.cancelled() or draft.task.exception() or draft.task.result() is None:
            return "failed"
        return "ready"

    @property
    def pending_usage(self) -> list[Usage]:
        return list(self._draft.usage) if self._draft is not None else []

    @property
    def discarded_usage(self) -> list[Usage]:
        return self._session.detached_usage

    def invalidate(self) -> None:
        draft = self._draft
        if draft is None:
            return
        draft.cancel.set()
        if draft.task.done():
            self._discard(draft, "invalidated")
        else:
            draft.task.cancel()

    def _finished(self, task: asyncio.Task[CompactionResult | None]) -> None:
        if not task.cancelled():
            task.exception()
        draft = self._draft
        if draft is not None and draft.task is task and draft.cancel.is_set():
            self._discard(draft, "invalidated")

    async def close(self, reason: str = "finished") -> None:
        draft = self._draft
        if draft is None:
            return
        draft.cancel.set()
        draft.task.cancel()
        self._draft = None
        try:
            await asyncio.gather(draft.task, return_exceptions=True)
        finally:
            self._discard(draft, reason)

    def _discard(self, draft: _Draft, reason: str) -> None:
        if self._draft is draft:
            self._draft = None
        self._session.record_detached_usage(draft.usage)
        if draft.trace is not None:
            draft.trace.record_event(
                "context_prefetch", "harness", "discarded", duration_ms=draft.elapsed_ms,
                attributes={
                    "reason": reason, "usage": Usage.combine(draft.usage).to_dict(),
                    "summary_prompt_tokens": [usage.prompt_tokens for usage in draft.usage],
                    "summary_output_tokens": [usage.output_tokens for usage in draft.usage],
                },
            )

    async def finish_prompt(self, agent: AgentSession, config: AgentLoopConfig, completed: bool) -> None:
        resident, self._resident = self._resident, False
        if not completed or not resident:
            await self.close("finished" if completed else "interrupted")
            return
        if self._draft is not None:
            if not self._draft.valid(agent):
                await self.close("stale")
            elif self.state == "failed":
                await self.close("failed")
            return
        await self.before_turn(agent, config, None, resident=True, idle=True)

    async def before_turn(
        self, agent: AgentSession, config: AgentLoopConfig, cancel_event: asyncio.Event | None, *,
        resident: bool = False, idle: bool = False,
    ) -> CompactionEntry | None:
        settings = agent.compaction_settings
        hard = compute_compaction_threshold(config.model.context_window, settings)
        if not settings.enabled or hard <= 0 or (cancel_event and cancel_event.is_set()):
            await self.close("disabled")
            return None
        budget = config.budget
        if budget and (budget.max_cost_usd is not None or budget.max_total_tokens is not None):
            await self.close("budget")
            return await agent.compact(cancel_event=cancel_event) if not idle and agent.should_compact() else None
        if not idle:
            self._resident = resident
        engine = agent.context_engine
        branch = agent.session.get_branch()
        system = engine.effective_system_blocks(agent.session, config.system_blocks)
        tools = config.tool_schemas()
        tokens = estimate_branch_context_tokens(branch, model=config.model, system_blocks=system, tools=tools, guard=settings.guard_window)
        draft = self._draft
        if draft is not None and (draft.resident != resident or not draft.valid(agent)):
            await self.close("stale")
            draft = None
        if not idle and tokens > hard:
            if draft is None:
                return await agent.compact(cancel_event=cancel_event)
            limit = input_safety_limit(config.model.context_window, settings)
            if (settings.guard_window or resident) and tokens < limit and not draft.task.done():
                return None
            self._committing = True
            try:
                return await self._commit(agent, draft, tokens, cancel_event)
            finally:
                self._committing = False
                self.waiting = False
        if draft is not None or len(branch) < 2 or tokens < prefetch_threshold(config.model.context_window, settings):
            return None
        draft = _Draft(
            model=config.model, registry=config.registry, system_blocks=list(config.system_blocks),
            tools=tools, trace=config.trace, anchor=branch[-1].id, depth=len(branch),
            summary_model=agent.summary_model, summary_policy=engine.summary_policy,
            contributor_names=tuple(c.name for c in engine.contributors),
            settings=settings, version=agent.session.navigation_version,
            resident=resident,
        )
        cwd = Path(agent.session.header.cwd)
        api_key = config.api_key

        async def generate() -> CompactionResult | None:
            try:
                return await engine.generate_summary(
                    branch, cwd, draft.model, registry=draft.registry, api_key=api_key,
                    system_blocks=system, tools=tools, cancel_event=draft.cancel, on_usage=draft.usage.append,
                )
            finally:
                draft.elapsed_ms = (time.perf_counter() - draft.started) * 1000

        draft.task = asyncio.create_task(generate(), name="stratum-summary")
        draft.task.add_done_callback(self._finished)
        self._draft = draft
        if config.trace is not None:
            config.trace.record_event("context_prefetch", "harness", "started", attributes={"tokens": tokens, "idle": idle})
        return None

    async def _commit(
        self, agent: AgentSession, draft: _Draft, tokens: int, cancel_event: asyncio.Event | None,
    ) -> CompactionEntry | None:
        started = time.perf_counter()
        ready = draft.task.done()
        self.waiting = not ready
        cancelled = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        try:
            if cancelled is not None:
                await asyncio.wait((draft.task, cancelled), return_when=asyncio.FIRST_COMPLETED)
            if cancel_event is not None and cancel_event.is_set():
                await self.close("cancelled")
                return None
            if self._draft is not draft or draft.task.cancelled():
                if self._draft is draft:
                    await self.close("stale")
                return None
            result = await draft.task
        except Exception:
            result = None
        finally:
            if cancelled is not None:
                cancelled.cancel()
                await asyncio.gather(cancelled, return_exceptions=True)
        if self._draft is not draft:
            return None
        if not draft.valid(agent) or (cancel_event and cancel_event.is_set()):
            await self.close("stale")
            return None
        if result is None:
            await self.close("failed")
            return await agent.compact(cancel_event=cancel_event)
        details = {
            **result.details, "prefetch_tokens": result.tokens_before, "background_ms": draft.elapsed_ms,
            "foreground_wait_ms": 0.0 if ready else (time.perf_counter() - started) * 1000,
            "ready_at_commit": ready,
        }
        entry = agent.context_engine.commit_summary(
            agent.session, replace(result, details=details, tokens_before=tokens), model=draft.model,
        )
        self._draft = None
        agent.record_compaction(entry)
        return entry
