"""Unified capability classification, pinning, and single-registry discovery resolution."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from stratum.agent.types import AgentTool
from stratum.mcp import MCPOrigin
from stratum.plugins.base import CapabilityPlugin
from stratum.plugins.capabilities import CapabilityDiscoveryPlugin
from stratum.text_search import CapabilityMetadata

from .options import BUILTIN_RAG_CAPABILITY_METADATA, MCPLoadingMode


@dataclass(frozen=True, slots=True)
class ResolvedCapabilities:
    """Result of classifying MCP tools into static vs deferred discovery slots."""

    static_mcp_tools: tuple[AgentTool, ...]
    deferred_mcp_tools: tuple[AgentTool, ...]
    metadata: dict[str, CapabilityMetadata]
    missing_pins: tuple[str, ...]
    plugins: tuple[CapabilityPlugin, ...]
    conflicts: tuple[str, ...] = ()


def resolve_capabilities(
    mcp_tools: Sequence[AgentTool],
    *,
    loading: MCPLoadingMode = "static",
    pinned: Collection[str] = (),
    metadata: Mapping[str, CapabilityMetadata] | None = None,
    allowed: Callable[[str], bool] | None = None,
    extra_plugins: Sequence[CapabilityPlugin] = (),
    conflicts: Sequence[str] = (),
) -> ResolvedCapabilities:
    """
    Partition MCP tools according to `loading` and explicit `pinned` overrides.

    - Core coding tools stay resident in CodingProfile; external and built-in RAG MCP tools
      are deferred by default when `loading == 'deferred'`, unless pinned in `mcp_pin`.
    - Read-only permissions are orthogonal to loading strategy and are never modified here.
    - At most one `CapabilityDiscoveryPlugin` may be installed per session.
    """
    pinned_set = set(pinned)
    if pinned_set and loading != "deferred":
        raise ValueError("Use mcp_loading='deferred' with mcp_pin.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for tool in mcp_tools:
        if tool.name in seen:
            duplicates.append(tool.name)
        seen.add(tool.name)
    if duplicates:
        raise ValueError(f"Duplicate MCP tool names detected: {', '.join(sorted(set(duplicates)))}")

    resolved_plugins: list[CapabilityPlugin] = list(extra_plugins)
    has_existing_discovery = any(
        isinstance(plugin, CapabilityDiscoveryPlugin) for plugin in resolved_plugins
    )

    if loading != "deferred":
        return ResolvedCapabilities(
            static_mcp_tools=tuple(mcp_tools),
            deferred_mcp_tools=(),
            metadata={},
            missing_pins=(),
            plugins=tuple(resolved_plugins),
            conflicts=tuple(conflicts),
        )

    if has_existing_discovery:
        raise ValueError("Only one capability registry may be installed per session")

    missing = tuple(sorted(pinned_set.difference(seen)))
    static_tools = tuple(tool for tool in mcp_tools if tool.name in pinned_set)
    deferred_tools = tuple(tool for tool in mcp_tools if tool.name not in pinned_set)

    merged_meta: dict[str, CapabilityMetadata] = {}
    extra_meta = metadata or {}
    for tool in deferred_tools:
        if tool.name in extra_meta:
            merged_meta[tool.name] = extra_meta[tool.name]
        elif (
            getattr(tool, "origin", None) is MCPOrigin.BUILTIN
            and tool.name in BUILTIN_RAG_CAPABILITY_METADATA
        ):
            merged_meta[tool.name] = BUILTIN_RAG_CAPABILITY_METADATA[tool.name]

    resolved_plugins.append(
        CapabilityDiscoveryPlugin(
            deferred_tools,
            allowed=allowed,
            metadata=merged_meta,
        )
    )
    return ResolvedCapabilities(
        static_mcp_tools=static_tools,
        deferred_mcp_tools=deferred_tools,
        metadata=merged_meta,
        missing_pins=missing,
        plugins=tuple(resolved_plugins),
        conflicts=tuple(conflicts),
    )
