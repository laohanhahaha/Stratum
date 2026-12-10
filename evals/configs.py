"""Ablation experiment configurations comparing baseline, naive per-turn masking,
semantic, epoch-gated masking, full cache-aware, and single vs. multi-agent routing."""

from __future__ import annotations

from dataclasses import dataclass

from stratum.context import CompactionSettings, MaskingPolicy, PrefixLayoutConfig


@dataclass(frozen=True, slots=True)
class AblationConfig:
    name: str
    description: str
    include_semantic_tools: bool
    enable_diagnostics: bool
    inject_repo_map: bool
    masking_policy: MaskingPolicy
    prefix_config: PrefixLayoutConfig
    compaction_settings: CompactionSettings
    enable_multi_agent: bool = False
    heterogeneous_routing: bool = False


ABLATION_CONFIGS: dict[str, AblationConfig] = {
    "baseline": AblationConfig(
        name="baseline",
        description="Minimal text-only baseline: text primitives only, threshold compaction, no masking or cache breakpoints.",
        include_semantic_tools=False,
        enable_diagnostics=False,
        inject_repo_map=False,
        masking_policy=MaskingPolicy(enabled=False),
        prefix_config=PrefixLayoutConfig(cache_aware=False, cache_retention="none"),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
    ),
    "semantic": AblationConfig(
        name="semantic",
        description="Baseline + Tree-sitter semantic tools (repo_map, symbol_outline, find_references) + post-edit diagnostics.",
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=False,
        masking_policy=MaskingPolicy(enabled=False),
        prefix_config=PrefixLayoutConfig(cache_aware=False, cache_retention="none"),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
    ),
    "naive_per_turn_masking": AblationConfig(
        name="naive_per_turn_masking",
        description=(
            "Control group: aggressive per-turn observation pruning with caching enabled. "
            "Shrinks per-turn prompt size but repeatedly mutates historical prefixes, busting KV-Cache."
        ),
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=True,
        masking_policy=MaskingPolicy(
            enabled=True,
            protect_recent_turns=1,
            verbose_log_token_threshold=80,
            epoch_reclaim_threshold_tokens=1,
            ttl_expired_reclaim_threshold_tokens=1,
            cost_aware_breakeven=False,
            collapse_non_stale_reads=True,
        ),
        prefix_config=PrefixLayoutConfig(
            cache_aware=True,
            cache_retention="short",
            pin_semi_static_breakpoint=True,
            pin_history_tail_breakpoint=True,
        ),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
    ),
    "masking": AblationConfig(
        name="masking",
        description="Semantic + Epoch-gated observation masking (stale-read dedup and verbose log collapsing).",
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=False,
        masking_policy=MaskingPolicy(
            enabled=True,
            protect_recent_turns=2,
            verbose_log_token_threshold=600,
            epoch_reclaim_threshold_tokens=1_500,
        ),
        prefix_config=PrefixLayoutConfig(cache_aware=False, cache_retention="none"),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
    ),
    "cache_aware_full": AblationConfig(
        name="cache_aware_full",
        description="Full engine: Semantic + Epoch masking + three-zone cache-aware prefix + frozen Semi-Static RepoMap.",
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=True,
        masking_policy=MaskingPolicy(
            enabled=True,
            protect_recent_turns=2,
            verbose_log_token_threshold=600,
            epoch_reclaim_threshold_tokens=1_500,
        ),
        prefix_config=PrefixLayoutConfig(
            cache_aware=True,
            cache_retention="short",
            pin_semi_static_breakpoint=True,
            pin_history_tail_breakpoint=True,
        ),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
    ),
    "multi_agent_same": AblationConfig(
        name="multi_agent_same",
        description="cache_aware_full + context-isolated multi-agent delegation using the same model for all roles.",
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=True,
        masking_policy=MaskingPolicy(
            enabled=True,
            protect_recent_turns=2,
            verbose_log_token_threshold=600,
            epoch_reclaim_threshold_tokens=1_500,
        ),
        prefix_config=PrefixLayoutConfig(
            cache_aware=True,
            cache_retention="short",
            pin_semi_static_breakpoint=True,
            pin_history_tail_breakpoint=True,
        ),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
        enable_multi_agent=True,
        heterogeneous_routing=False,
    ),
    "multi_agent_hetero": AblationConfig(
        name="multi_agent_hetero",
        description=(
            "cache_aware_full + context-isolated multi-agent delegation with heterogeneous routing "
            "(fast/cheap scout model for explorer/reviewer, strong model for Coordinator/coder)."
        ),
        include_semantic_tools=True,
        enable_diagnostics=True,
        inject_repo_map=True,
        masking_policy=MaskingPolicy(
            enabled=True,
            protect_recent_turns=2,
            verbose_log_token_threshold=600,
            epoch_reclaim_threshold_tokens=1_500,
        ),
        prefix_config=PrefixLayoutConfig(
            cache_aware=True,
            cache_retention="short",
            pin_semi_static_breakpoint=True,
            pin_history_tail_breakpoint=True,
        ),
        compaction_settings=CompactionSettings(enabled=True, reserve_tokens=16_384, keep_recent_tokens=20_000),
        enable_multi_agent=True,
        heterogeneous_routing=True,
    ),
}

DEFAULT_CONTEXT_ABLATION: tuple[str, ...] = (
    "baseline",
    "semantic",
    "naive_per_turn_masking",
    "masking",
    "cache_aware_full",
)
