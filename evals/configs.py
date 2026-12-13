"""Ablation experiment configurations comparing baseline, naive per-turn masking,
semantic, epoch-gated masking, full cache-aware, and single vs. multi-agent routing."""

from __future__ import annotations

from dataclasses import dataclass, replace

from stratum.agent import ContextPolicy, async_compaction, compaction_only, session_async_compaction
from stratum.context import CompactionSettings, PrefixLayoutConfig

from .legacy_masking import LegacyMaskingHook, MaskingPolicy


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
    context_policy: ContextPolicy | None = compaction_only
    enable_session_recall: bool | None = None

    def legacy_hooks(self) -> list[LegacyMaskingHook]:
        if self.context_policy is None or not self.masking_policy.enabled:
            return []
        return [LegacyMaskingHook(self.masking_policy)]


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

ABLATION_CONFIGS["compaction_only"] = replace(
    ABLATION_CONFIGS["cache_aware_full"],
    name="compaction_only",
    description="Same tools, diagnostics and cache layout as cache_aware_full, with only threshold compaction.",
    masking_policy=MaskingPolicy(enabled=False),
    context_policy=compaction_only,
)
ABLATION_CONFIGS["no_diagnostics"] = replace(
    ABLATION_CONFIGS["cache_aware_full"],
    name="no_diagnostics",
    description="Single-variable ablation: cache_aware_full with DiffDiagnosticsHook disabled.",
    enable_diagnostics=False,
)
ABLATION_CONFIGS["no_repo_map"] = replace(
    ABLATION_CONFIGS["cache_aware_full"],
    name="no_repo_map",
    description="Single-variable ablation: cache_aware_full with Zone B frozen RepoMap disabled.",
    inject_repo_map=False,
)
ABLATION_CONFIGS["no_context_policy"] = replace(
    ABLATION_CONFIGS["cache_aware_full"],
    name="no_context_policy",
    description="Single-variable ablation: cache_aware_full with ContextGovernanceHook disabled.",
    context_policy=None,
)

DEFAULT_CONTEXT_ABLATION: tuple[str, ...] = (
    "baseline",
    "semantic",
    "naive_per_turn_masking",
    "masking",
    "cache_aware_full",
)


def restricted_context_configs(window_k: int) -> dict[str, AblationConfig]:
    window = window_k * (1000 if window_k in (200, 272) else 1024)
    settings = CompactionSettings(
        max_context_tokens=window,
        reserve_tokens=window // 8,
        keep_recent_tokens=window // 4,
        summary_max_tokens=768,
        trigger_ratio=0.8,
    )
    common = replace(ABLATION_CONFIGS["cache_aware_full"], enable_session_recall=False, context_policy=None)
    restricted = replace(common, compaction_settings=settings)
    layered = replace(restricted, context_policy=compaction_only)
    configs = (
        replace(common, name="window_reference", description="Model window, no history projection or recall."),
        replace(restricted, name=f"truncate_{window_k}k", description="Keep the task and most recent tool groups."),
        replace(restricted, name=f"summary_{window_k}k", description="Structured summary.", context_policy=compaction_only, masking_policy=MaskingPolicy(enabled=False)),
        replace(layered, name=f"layered_{window_k}k", description="Structured summary and Epoch collapse."),
        replace(layered, name=f"recall_{window_k}k", description="Layered with session recall.", enable_session_recall=True),
    )
    return {config.name: config for config in configs}


RESIDENT_WINDOWS_K = (128, 200, 272)
RESTRICTED_WINDOWS_K = (8, 16, 32, 64, 96, *RESIDENT_WINDOWS_K)

for window_k in RESTRICTED_WINDOWS_K:
    ABLATION_CONFIGS.update(restricted_context_configs(window_k))

for window_k in RESIDENT_WINDOWS_K:
    base = ABLATION_CONFIGS[f"summary_{window_k}k"]
    for strategy, policy in (("sync", compaction_only), ("async", async_compaction), ("session_async", session_async_compaction)):
        name = f"{strategy}_{window_k}k"
        ABLATION_CONFIGS[name] = replace(
            base, name=name, context_policy=policy, description=f"{strategy} compaction at {window_k}K",
            compaction_settings=replace(base.compaction_settings, target_ratio=0.35, guard_window=True),
        )

PLUGGABLE_HARNESS_ABLATION: tuple[str, ...] = (
    "baseline",
    "no_diagnostics",
    "no_repo_map",
    "compaction_only",
    "naive_per_turn_masking",
    "cache_aware_full",
    "multi_agent_same",
)
