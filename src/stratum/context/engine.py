"""Domain-agnostic ContextEngine: history projection, pluggable Zone B contributors,
cache-aware LLM requests, and persisted compaction."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from stratum.ai.registry import ProviderRegistry
from stratum.ai.types import (
    CacheRetention,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    ThinkingLevel,
    ToolSchema,
    Usage,
    UserMessage,
)
from stratum.session.entries import CompactionEntry, EpochCollapseEntry, SessionEntry
from stratum.session.store import SessionManager

from .cache_stats import CacheSessionReport, analyze_session_cache
from .compaction import (
    CompactionResult,
    CompactionSettings,
    compute_compaction_threshold,
    prepare_compaction,
    recent_budget,
    resolve_effective_context_window,
    run_compaction,
    should_compact,
)
from .policies import DEFAULT_SUMMARY_POLICY, ContextContributor, HistoryContributor, SummaryPolicy
from .prefix_builder import (
    PrefixLayoutConfig,
    build_cache_aware_request,
    compute_prefix_fingerprint,
)
from .token_counter import estimate_branch_context_tokens, estimate_context_tokens


@dataclass(frozen=True, slots=True)
class ContextDiagnosticsSnapshot:
    estimated_tokens: int
    context_window: int
    epoch_collapses: int
    compactions: int
    prefix_fingerprint: str
    compaction_threshold: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def tracked_files(self) -> int:
        return int(self.metrics.get("tracked_files", 0))

    @property
    def modified_files(self) -> tuple[str, ...]:
        raw = self.metrics.get("modified_files", ())
        return tuple(raw) if isinstance(raw, (list, tuple)) else ()

    @property
    def stale_read_count(self) -> int:
        return int(self.metrics.get("stale_read_count", 0))

    @property
    def repo_map_injected(self) -> bool:
        return bool(self.metrics.get("repo_map_injected", False))

    @property
    def skills_discovered(self) -> int:
        return int(self.metrics.get("skills_discovered", 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_tokens": self.estimated_tokens,
            "context_window": self.context_window,
            "tracked_files": self.tracked_files,
            "modified_files": list(self.modified_files),
            "stale_read_count": self.stale_read_count,
            "epoch_collapses": self.epoch_collapses,
            "compactions": self.compactions,
            "repo_map_injected": self.repo_map_injected,
            "skills_discovered": self.skills_discovered,
            "prefix_fingerprint": self.prefix_fingerprint,
            "compaction_threshold": self.compaction_threshold,
            "metrics": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in self.metrics.items()
            },
        }


class ContextEngine:
    """
    Domain-agnostic context projection and compaction engine.

    Separation of responsibilities:
    - `SessionManager` stores raw append-only session facts and branch structure.
    - `ContextEngine` projects facts into capability-aware LLM messages, collects frozen Zone B
      prefix blocks from installed `ContextContributor`s, constructs cache-aware requests, and
      orchestrates compaction with the active `SummaryPolicy`.
    - `ContextPolicy` decides per-turn governance (sync vs async prefetch).
    """

    def __init__(
        self,
        *,
        compaction_settings: CompactionSettings | None = None,
        prefix_config: PrefixLayoutConfig | None = None,
        cache_retention: CacheRetention = "short",
        summary_model: ModelSpec | None = None,
        summary_policy: SummaryPolicy | None = None,
        contributors: Sequence[ContextContributor] = (),
    ) -> None:
        self.compaction_settings = compaction_settings or CompactionSettings()
        self.prefix_config = prefix_config or PrefixLayoutConfig(cache_retention=cache_retention)
        self.summary_model = summary_model
        self.summary_policy: SummaryPolicy = summary_policy or DEFAULT_SUMMARY_POLICY
        self._contributors: list[ContextContributor] = []
        for contributor in contributors:
            self.add_contributor(contributor)

    @property
    def contributors(self) -> tuple[ContextContributor, ...]:
        return tuple(self._contributors)

    def add_contributor(self, contributor: ContextContributor) -> None:
        if any(existing.name == contributor.name for existing in self._contributors):
            raise ValueError(f"ContextContributor '{contributor.name}' already registered.")
        self._contributors.append(contributor)

    def replace_contributor(self, contributor: ContextContributor) -> None:
        for idx, existing in enumerate(self._contributors):
            if existing.name == contributor.name:
                self._contributors[idx] = contributor
                return
        self._contributors.append(contributor)

    def remove_contributor(self, name: str) -> bool:
        before = len(self._contributors)
        self._contributors = [c for c in self._contributors if c.name != name]
        return len(self._contributors) < before

    def get_contributor(self, name: str) -> ContextContributor | None:
        for contributor in self._contributors:
            if contributor.name == name:
                return contributor
        return None

    def build_active_messages(
        self,
        session: SessionManager,
        *,
        available_tools: Collection[str] = (),
        leaf_id: str | None = None,
    ) -> list[LLMMessage]:
        """Project active branch history into LLM messages conditioned on installed capabilities."""
        tool_set = set(available_tools)
        include_recall_hint = "session_recall" in tool_set
        view = session.active_view(leaf_id)
        addenda: list[str] = []
        if view.compaction is not None:
            for contributor in self._contributors:
                for block in contributor.render_post_compaction_blocks(
                    view.compaction.details,
                    available_tools=tool_set,
                ):
                    if block.strip():
                        addenda.append(block)
        messages = session.build_active_messages(
            leaf_id=leaf_id,
            include_recall_hint=include_recall_hint,
            compaction_addenda=addenda,
        )
        if view.compaction is not None:
            retained = view.compaction.details.get("retained_messages", {})
            for contributor in self._contributors:
                if contributor.name in retained and isinstance(contributor, HistoryContributor):
                    messages[1:1] = contributor.restore_messages(retained[contributor.name], tool_set)
        return messages

    def warm_contributors(
        self,
        session: SessionManager,
        *,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        """Ensure lazy frozen Zone B blocks are computed before prefix-sensitive checks."""
        return self.zone_b_blocks(session, force_refresh=False, query_hints=query_hints)

    def refresh_contributors(self, session: SessionManager) -> None:
        """Refresh all installed Zone B contributors (e.g. after branch switch or rollback)."""
        for contributor in self._contributors:
            contributor.refresh(session)

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        blocks: list[str] = []
        for contributor in self._contributors:
            for text in contributor.zone_b_blocks(
                session,
                force_refresh=force_refresh,
                query_hints=query_hints,
            ):
                if text.strip():
                    blocks.append(text)
        return blocks

    def effective_system_blocks(
        self,
        session: SessionManager,
        base_system_blocks: Sequence[SystemBlock],
    ) -> list[SystemBlock]:
        blocks = list(base_system_blocks)
        for text in self.zone_b_blocks(session, force_refresh=False):
            if text.strip():
                blocks.append(SystemBlock(text=text))
        return blocks

    def build_request(
        self,
        session: SessionManager,
        *,
        model: ModelSpec,
        static_system_prompt: str,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolSchema],
        cache_key: str | None = None,
        thinking_level: ThinkingLevel = "off",
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMRequest:
        hints = [m.text for m in messages[:2] if isinstance(m, UserMessage) and m.text.strip()]
        semi_static = self.zone_b_blocks(session, force_refresh=False, query_hints=hints)
        return build_cache_aware_request(
            model=model,
            static_system_prompt=static_system_prompt,
            semi_static_blocks=semi_static,
            messages=messages,
            tools=tools,
            cache_key=cache_key,
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            config=self.prefix_config,
        )

    def should_compact(
        self,
        session: SessionManager,
        model: ModelSpec,
        *,
        base_system_blocks: Sequence[SystemBlock],
        tools: Sequence[ToolSchema],
    ) -> bool:
        return should_compact(
            session.get_branch(),
            model,
            self.compaction_settings,
            system_blocks=self.effective_system_blocks(session, base_system_blocks),
            tools=tools,
        )

    async def compact(
        self,
        session: SessionManager,
        model: ModelSpec,
        *,
        registry: ProviderRegistry,
        api_key: str | None,
        base_system_blocks: Sequence[SystemBlock],
        tools: Sequence[ToolSchema],
        custom_instructions: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> CompactionEntry | None:
        """Compact active branch history into a CompactionEntry using active policy & contributors."""
        anchor = session.leaf_id, session.navigation_version
        started = time.perf_counter()
        calls: list[Usage] = []
        try:
            result = await self.generate_summary(
                session.get_branch(),
                Path(session.header.cwd),
                model,
                registry=registry,
                api_key=api_key,
                system_blocks=self.effective_system_blocks(session, base_system_blocks),
                tools=tools,
                custom_instructions=custom_instructions,
                cancel_event=cancel_event,
                on_usage=calls.append,
            )
            if result is None or (cancel_event and cancel_event.is_set()):
                return None
            if anchor != (session.leaf_id, session.navigation_version):
                return None
            result.details["foreground_wait_ms"] = (time.perf_counter() - started) * 1000
            entry = self.commit_summary(session, result, model=model)
            calls.clear()
            return entry
        finally:
            session.record_detached_usage(calls)

    async def generate_summary(
        self,
        branch: Sequence[SessionEntry],
        cwd: Path,
        model: ModelSpec,
        *,
        registry: ProviderRegistry,
        api_key: str | None,
        system_blocks: Sequence[SystemBlock],
        tools: Sequence[ToolSchema],
        custom_instructions: str | None = None,
        cancel_event: asyncio.Event | None = None,
        on_usage: Callable[[Usage], None] | None = None,
    ) -> CompactionResult | None:
        """Generate a draft from a fixed branch without reading or writing the active leaf."""
        settings = self.compaction_settings
        post_tokens = sum(max(0, c.post_compaction_token_budget()) for c in self._contributors)
        keep = recent_budget(
            model.context_window,
            settings,
            fixed_tokens=estimate_context_tokens([], system_blocks=system_blocks, tools=tools),
            post_compaction_tokens=post_tokens,
        )
        prep = await asyncio.to_thread(
            prepare_compaction,
            branch,
            replace(settings, keep_recent_tokens=keep),
            model=model,
            system_blocks=system_blocks,
            tools=tools,
            policy=self.summary_policy,
        )
        if prep is None:
            return None
        result = await run_compaction(
            prep,
            model=self.summary_model or model,
            registry=registry,
            api_key=api_key,
            settings=settings,
            custom_instructions=custom_instructions,
            cancel_event=cancel_event,
            on_usage=on_usage,
            policy=self.summary_policy,
        )

        details: dict[str, Any] = {**result.details, "recent_budget": keep}
        for contributor in self._contributors:
            extra_details = await contributor.build_post_compaction_details(branch, cwd, details)
            if extra_details:
                details.update(extra_details)
        return replace(result, details=details)

    def commit_summary(self, session: SessionManager, result: CompactionResult, *, model: ModelSpec | None = None) -> CompactionEntry:
        retained: dict[str, Any] = {}
        retained_tokens = 0
        for contributor in self._contributors:
            if isinstance(contributor, HistoryContributor):
                data = contributor.retain_messages(session, result.first_kept_entry_id)
                if data:
                    retained[contributor.name] = data
                    retained_tokens += estimate_context_tokens(contributor.restore_messages(data, None), model=model)
        if retained:
            result.details["retained_messages"] = retained
            result.details["retained_tokens"] = retained_tokens
        return session.append_compaction(
            summary=result.summary,
            first_kept_entry_id=result.first_kept_entry_id,
            tokens_before=result.tokens_before,
            details=result.details,
            usage=result.usage,
        )

    def cache_report(self, session: SessionManager) -> CacheSessionReport:
        """Compute prompt-cache hit rate, waste, and miss reasons for the active branch."""
        return analyze_session_cache(session.get_branch())

    def snapshot(
        self,
        session: SessionManager,
        model: ModelSpec,
        *,
        static_system_prompt: str,
        base_system_blocks: Sequence[SystemBlock],
        tools: Sequence[ToolSchema],
    ) -> ContextDiagnosticsSnapshot:
        """Inspect live context health: token budget, epoch count, prefix fingerprint, and contributor metrics."""
        branch = session.get_branch()
        effective_sys = self.effective_system_blocks(session, base_system_blocks)
        est = estimate_branch_context_tokens(
            branch,
            model=model,
            system_blocks=effective_sys,
            tools=tools,
            guard=self.compaction_settings.guard_window,
        )
        effective_window = resolve_effective_context_window(
            model.context_window,
            self.compaction_settings,
        )
        compaction_threshold = compute_compaction_threshold(
            model.context_window,
            self.compaction_settings,
        )
        active_msgs = self.build_active_messages(session, available_tools=[t.name for t in tools])
        req = build_cache_aware_request(
            model=model,
            static_system_prompt=static_system_prompt,
            semi_static_blocks=self.zone_b_blocks(session, force_refresh=False),
            messages=active_msgs,
            tools=tools,
            cache_key=session.header.id,
            config=self.prefix_config,
        )
        metrics: dict[str, Any] = {}
        for contributor in self._contributors:
            metrics.update(contributor.collect_diagnostics(session))
        return ContextDiagnosticsSnapshot(
            estimated_tokens=est,
            context_window=effective_window,
            epoch_collapses=sum(1 for e in branch if isinstance(e, EpochCollapseEntry)),
            compactions=sum(1 for e in branch if isinstance(e, CompactionEntry)),
            prefix_fingerprint=compute_prefix_fingerprint(req)[:12],
            compaction_threshold=compaction_threshold,
            metrics=metrics,
        )
