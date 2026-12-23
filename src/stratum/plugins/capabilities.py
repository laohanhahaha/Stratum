"""Session-local unified capability discovery and lazy initialization with a stable public schema."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from stratum.agent.types import (
    AgentTool,
    AgentToolResult,
    ToolRoute,
    ToolSideEffect,
    tool_side_effect,
)
from stratum.ai.deferred import (
    INVOKE,
    SEARCH,
    decode_definitions,
    encode_definitions,
    encode_search_result,
    loaded_definitions,
)
from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
)
from stratum.context.policies import BaseContextContributor
from stratum.context.token_counter import estimate_context_tokens, estimate_text_tokens
from stratum.session.entries import MessageEntry
from stratum.session.store import SessionManager
from stratum.text_search import BM25CapabilityIndex, CapabilityMetadata

from .base import BasePlugin, PluginAssemblyContext

if TYPE_CHECKING:
    from stratum.mcp.client import MCPServerConfig
    from stratum.mcp.manager import MCPManager, MCPOrigin
    from stratum.skills.loader import SkillRegistry

# BM25 scores vary with catalog size. Compare only within the same query.
_MIN_RELATIVE_SCORE = 0.15
_SKILL_INDEX_PREFIX = "skill::"

CapabilityKind = Literal["tool", "plugin", "skill", "mcp_tool", "mcp_server"]
CapabilityLifecycleState = Literal["installed", "discoverable", "initialized", "loaded_in_context"]
CapabilityFactory = Callable[[], AgentTool | Awaitable[AgentTool]]
CapabilityCloser = Callable[[AgentTool], Awaitable[None] | None]
ScopeFilter = Callable[[str | None, str], bool]


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip())
    return cleaned.strip("_") or "mcp"


def _definition(tool: AgentTool) -> dict[str, Any]:
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": deepcopy(tool.parameters),
    }


def _definition_from_parts(name: str, description: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": deepcopy(dict(parameters)),
    }


@dataclass(frozen=True, slots=True)
class LazyCapability:
    """Metadata + deferred factory for a capability initialized only on first authorized invocation."""

    name: str
    description: str
    parameters: dict[str, Any]
    factory: CapabilityFactory
    kind: CapabilityKind = "tool"
    side_effect: ToolSideEffect | None = None
    origin: Any = None
    metadata: CapabilityMetadata | None = None
    owner: str = "capability_discovery"
    scope_tag: str | None = None
    closer: CapabilityCloser | None = None
    factory_group: str | None = None


@dataclass(frozen=True, slots=True)
class SkillCapabilityEntry:
    """Discoverable Skill metadata indexed in CapabilityRegistry without loading SKILL.md body."""

    name: str
    description: str
    scope: str = "project"
    tags: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    version: str | None = None
    owner: str = "skills"
    scope_tag: str | None = None


@dataclass(frozen=True, slots=True)
class LazyMCPServerSpec:
    """Lazy MCP server registration: manifest-backed tools or server-level on-demand discovery."""

    config: MCPServerConfig
    origin: MCPOrigin
    manager: MCPManager
    builtin_read_only_tools: frozenset[str] = frozenset()
    metadata: Mapping[str, CapabilityMetadata] = field(default_factory=dict)
    owner: str = "mcp"
    scope_tag: str | None = None


@dataclass(frozen=True, slots=True)
class CapabilityMatch:
    """Unified typed search hit returned by `CapabilityRegistry.search_entries()`."""

    name: str
    kind: CapabilityKind
    description: str
    state: CapabilityLifecycleState
    owner: str
    definition: dict[str, Any] | None = None
    skill: SkillCapabilityEntry | None = None
    server_name: str | None = None


@dataclass(slots=True)
class _CapabilitySlot:
    name: str
    kind: CapabilityKind
    definition: dict[str, Any]
    side_effect: ToolSideEffect | None
    origin: Any
    owner: str
    scope_tag: str | None
    metadata: CapabilityMetadata | None
    tool: AgentTool | None
    eager: bool
    factory: CapabilityFactory | None
    closer: CapabilityCloser | None
    lock: asyncio.Lock
    init_count: int = 0
    last_error: str | None = None
    server_name: str | None = None
    validator: Draft202012Validator | None = None


class _LazyToolProxy:
    """
    Lightweight AgentTool facade carrying static metadata for policy/plan/recovery gates.
    Triggers the underlying lazy factory ONLY inside `execute()`, after all gates allow the call.
    """

    def __init__(self, registry: CapabilityRegistry, slot: _CapabilitySlot) -> None:
        self._registry = registry
        self._slot = slot
        self.name = slot.name
        self.description = str(slot.definition["description"])
        self.parameters: dict[str, Any] = deepcopy(slot.definition["parameters"])
        self.side_effect = slot.side_effect
        self.origin = slot.origin

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        if cancel_event is not None and cancel_event.is_set():
            return AgentToolResult.text(
                f"Capability '{self.name}' cancelled before initialization.",
                is_error=True,
                details={"cancelled": True},
            )
        if not self._registry.available(self.name):
            return AgentToolResult.text(
                "Capability unavailable or revoked.",
                is_error=True,
                details={"blocked": True},
            )
        tool, init_err = await self._registry._ensure_slot_initialized(self._slot, cancel_event=cancel_event)
        if init_err is not None or tool is None:
            return AgentToolResult.text(
                init_err or f"Capability '{self.name}' failed to initialize.",
                is_error=True,
                details={"init_failed": True},
            )
        return await tool.execute(args, cancel_event=cancel_event)


class _MCPServerConnectTool:
    """Executable activation tool for an MCP server without a local tool manifest."""

    def __init__(
        self,
        *,
        registry: CapabilityRegistry,
        spec: LazyMCPServerSpec,
        tool_name: str,
        side_effect: ToolSideEffect,
    ) -> None:
        self._registry = registry
        self._spec = spec
        self.name = tool_name
        self.side_effect = side_effect
        self.origin = spec.origin
        desc_suffix = f" ({spec.config.description})" if spec.config.description else ""
        self.description = (
            f"Connect lazily to configured MCP server '{spec.config.name}'{desc_suffix} "
            "and register its live tools for discovery."
        )
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        del args
        if cancel_event is not None and cancel_event.is_set():
            return AgentToolResult.text("Cancelled before connecting MCP server.", is_error=True, details={"cancelled": True})
        try:
            conn = await self._spec.manager.ensure_connected(self._spec.config, origin=self._spec.origin)
        except Exception as exc:
            return AgentToolResult.text(
                f"Failed to connect MCP server '{self._spec.config.name}': {exc}",
                is_error=True,
                details={"op": "mcp_connect", "server": self._spec.config.name, "init_failed": True},
            )
        discovered: list[str] = []
        for info in sorted(conn.tools, key=lambda t: t.name):
            adapter = self._spec.manager.get_tool_adapter(
                self._spec.config.name,
                info.name,
                builtin_read_only_tools=self._spec.builtin_read_only_tools,
            )
            if adapter is None:
                continue
            discovered.append(adapter.name)
            if adapter.name not in self._registry._slots:
                self._registry.register_tool(
                    adapter,
                    kind="mcp_tool",
                    owner=self._spec.owner,
                    scope_tag=self._spec.scope_tag,
                    metadata=self._spec.metadata.get(adapter.name),
                    server_name=self._spec.config.name,
                )
        summary = (
            f"Connected MCP server '{self._spec.config.name}' and registered {len(discovered)} tool(s): "
            + (", ".join(discovered) if discovered else "(none)")
            + ". Call search_capabilities to load any needed tool definition."
        )
        return AgentToolResult.text(
            summary,
            details={
                "op": "mcp_connect",
                "server": self._spec.config.name,
                "discovered_tools": discovered,
            },
        )


class CapabilityRegistry(BaseContextContributor):
    """
    Unified, permission-checked capability directory supporting:
    - Eager `AgentTool` instances
    - Lazy metadata + factory capabilities (`LazyCapability`)
    - Progressive Skill metadata (`SkillCapabilityEntry` / `SkillRegistry`)
    - Lazy MCP servers (`LazyMCPServerSpec`, both manifest-backed and server-first discovery)
    """

    name = "capability_registry"

    def __init__(
        self,
        tools: Sequence[AgentTool] = (),
        *,
        allowed: Callable[[str], bool] | None = None,
        metadata: Mapping[str, CapabilityMetadata] | None = None,
        lazy_capabilities: Sequence[LazyCapability] = (),
        skills: Sequence[SkillCapabilityEntry] = (),
        skill_registry: SkillRegistry | None = None,
        lazy_mcp_servers: Sequence[LazyMCPServerSpec] = (),
        scope_filter: ScopeFilter | None = None,
    ) -> None:
        self._allowed = allowed
        self._scope_filter = scope_filter
        self._slots: dict[str, _CapabilitySlot] = {}
        self._definitions: dict[str, dict[str, Any]] = {}
        self._validators: dict[str, Draft202012Validator] = {}
        self._group_locks: dict[str, asyncio.Lock] = {}
        self._skills: dict[str, SkillCapabilityEntry] = {}
        self._mcp_servers: dict[str, LazyMCPServerSpec] = {}
        self._total_factory_inits: int = 0
        self._index = BM25CapabilityIndex([])

        extra_meta = metadata or {}
        for tool in tools:
            self._insert_eager(tool, owner="capability_discovery", metadata=extra_meta.get(tool.name))
        for lazy in lazy_capabilities:
            self._insert_lazy(lazy, extra_meta=extra_meta)
        for skill in skills:
            self._skills[skill.name] = skill
        if skill_registry is not None:
            self._register_skill_registry_entries(skill_registry, owner="skills", scope_tag=None)
        for mcp_spec in lazy_mcp_servers:
            self._insert_lazy_mcp_server(mcp_spec, extra_meta=extra_meta)
        self._rebuild_index()

    def _validate_definition(self, name: str, definition: dict[str, Any]) -> Draft202012Validator:
        if name in {SEARCH, INVOKE} or name != name.strip() or not name:
            raise ValueError(f"Invalid deferred tool name: {name}")
        if name in self._slots:
            raise ValueError(f"Tool '{name}' already registered in capability registry.")
        try:
            Draft202012Validator.check_schema(definition["parameters"])
        except SchemaError as exc:
            raise ValueError(f"Invalid schema for {name}: {exc.message}") from exc
        return Draft202012Validator(definition["parameters"], registry=Registry())

    def _lock_for_group(self, group: str | None) -> asyncio.Lock:
        if not group:
            return asyncio.Lock()
        lock = self._group_locks.get(group)
        if lock is None:
            lock = asyncio.Lock()
            self._group_locks[group] = lock
        return lock

    def _insert_eager(
        self,
        tool: AgentTool,
        *,
        kind: CapabilityKind = "tool",
        owner: str = "capability_discovery",
        scope_tag: str | None = None,
        metadata: CapabilityMetadata | None = None,
        server_name: str | None = None,
    ) -> None:
        definition = _definition(tool)
        validator = self._validate_definition(tool.name, definition)
        raw_effect = getattr(tool, "side_effect", None)
        side_effect: ToolSideEffect | None = raw_effect if raw_effect in ("read_only", "mutating", "external") else None
        slot = _CapabilitySlot(
            name=tool.name,
            kind=kind,
            definition=definition,
            side_effect=side_effect,
            origin=getattr(tool, "origin", None),
            owner=owner,
            scope_tag=scope_tag,
            metadata=metadata,
            tool=tool,
            eager=True,
            factory=None,
            closer=None,
            lock=asyncio.Lock(),
            init_count=1,
            server_name=server_name,
            validator=validator,
        )
        self._slots[tool.name] = slot
        self._definitions[tool.name] = definition
        self._validators[tool.name] = validator

    def _insert_lazy(
        self,
        spec: LazyCapability,
        *,
        extra_meta: Mapping[str, CapabilityMetadata] | None = None,
        server_name: str | None = None,
    ) -> None:
        definition = _definition_from_parts(spec.name, spec.description, spec.parameters)
        validator = self._validate_definition(spec.name, definition)
        meta = spec.metadata or (extra_meta.get(spec.name) if extra_meta is not None else None)
        slot = _CapabilitySlot(
            name=spec.name,
            kind=spec.kind,
            definition=definition,
            side_effect=spec.side_effect,
            origin=spec.origin,
            owner=spec.owner,
            scope_tag=spec.scope_tag,
            metadata=meta,
            tool=None,
            eager=False,
            factory=spec.factory,
            closer=spec.closer,
            lock=self._lock_for_group(spec.factory_group),
            init_count=0,
            server_name=server_name,
            validator=validator,
        )
        self._slots[spec.name] = slot
        self._definitions[spec.name] = definition
        self._validators[spec.name] = validator

    def _insert_lazy_mcp_server(
        self,
        spec: LazyMCPServerSpec,
        *,
        extra_meta: Mapping[str, CapabilityMetadata] | None = None,
    ) -> None:
        from stratum.mcp.manager import MCPOrigin

        resolved_extra = extra_meta or {}
        self._mcp_servers[spec.config.name] = spec
        if spec.config.tools:
            # Manifest-backed lazy MCP tools: searchable with zero process launch.
            for info in sorted(spec.config.tools, key=lambda t: t.name):
                tool_name = f"mcp__{_sanitize_ident(spec.config.name)}__{_sanitize_ident(info.name)}"
                side_effect: ToolSideEffect | None = (
                    "read_only"
                    if spec.origin is MCPOrigin.BUILTIN and info.name in spec.builtin_read_only_tools
                    else None
                )
                description = f"[MCP:{spec.config.name}] {info.description}"

                async def _build_mcp_tool(
                    _spec: LazyMCPServerSpec = spec,
                    _raw_name: str = info.name,
                    _namespaced: str = tool_name,
                ) -> AgentTool:
                    await _spec.manager.ensure_connected(_spec.config, origin=_spec.origin)
                    adapter = _spec.manager.get_tool_adapter(
                        _spec.config.name,
                        _raw_name,
                        builtin_read_only_tools=_spec.builtin_read_only_tools,
                    )
                    if adapter is None:
                        raise RuntimeError(
                            f"MCP server '{_spec.config.name}' did not expose declared tool '{_raw_name}' ({_namespaced})."
                        )
                    return adapter

                meta = spec.metadata.get(tool_name) or resolved_extra.get(tool_name)
                lazy = LazyCapability(
                    name=tool_name,
                    description=description,
                    parameters=dict(info.input_schema),
                    factory=_build_mcp_tool,
                    kind="mcp_tool",
                    side_effect=side_effect,
                    origin=spec.origin,
                    metadata=meta,
                    owner=spec.owner,
                    scope_tag=spec.scope_tag,
                    factory_group=f"mcp_server:{spec.config.name}",
                )
                self._insert_lazy(lazy, extra_meta=extra_meta, server_name=spec.config.name)
        else:
            # Server-first discovery when no local tool manifest is provided.
            connect_name = f"mcp_connect__{_sanitize_ident(spec.config.name)}"
            connect_effect: ToolSideEffect = "external"
            connect_tool = _MCPServerConnectTool(
                registry=self,
                spec=spec,
                tool_name=connect_name,
                side_effect=connect_effect,
            )
            meta = spec.metadata.get(connect_name) or resolved_extra.get(connect_name) or CapabilityMetadata(
                name=connect_name,
                description=connect_tool.description,
                aliases=(spec.config.name, f"mcp:{spec.config.name}"),
                keywords=("mcp", "server", "connect", spec.config.name, *(spec.config.description.split() if spec.config.description else ())),
            )
            self._insert_lazy(
                LazyCapability(
                    name=connect_name,
                    description=connect_tool.description,
                    parameters=dict(connect_tool.parameters),
                    factory=lambda _t=connect_tool: _t,
                    kind="mcp_server",
                    side_effect=connect_effect,
                    origin=spec.origin,
                    metadata=meta,
                    owner=spec.owner,
                    scope_tag=spec.scope_tag,
                ),
                extra_meta=extra_meta,
                server_name=spec.config.name,
            )

    def _register_skill_registry_entries(
        self,
        skill_registry: SkillRegistry,
        *,
        owner: str,
        scope_tag: str | None,
    ) -> None:
        for meta in skill_registry.list_skills():
            self._skills[meta.name] = SkillCapabilityEntry(
                name=meta.name,
                description=meta.description,
                scope=meta.scope,
                tags=meta.tags,
                resources=meta.resources,
                version=getattr(meta, "version", None),
                owner=owner,
                scope_tag=scope_tag,
            )

    def _rebuild_index(self) -> None:
        index_items: list[CapabilityMetadata] = []
        for name, slot in self._slots.items():
            meta = slot.metadata
            index_items.append(
                CapabilityMetadata(
                    name=name,
                    description=str(slot.definition["description"]),
                    aliases=meta.aliases if meta is not None else (),
                    keywords=meta.keywords if meta is not None else (),
                    examples=meta.examples if meta is not None else (),
                    weak_terms=meta.weak_terms if meta is not None else frozenset(),
                )
            )
        for skill in self._skills.values():
            index_items.append(
                CapabilityMetadata(
                    name=f"{_SKILL_INDEX_PREFIX}{skill.name}",
                    description=skill.description,
                    aliases=(skill.name,),
                    keywords=("skill", *skill.tags),
                )
            )
        self._index = BM25CapabilityIndex(index_items)

    def register_tool(
        self,
        tool: AgentTool,
        *,
        kind: CapabilityKind = "tool",
        owner: str = "capability_discovery",
        scope_tag: str | None = None,
        metadata: CapabilityMetadata | None = None,
        server_name: str | None = None,
    ) -> None:
        self._insert_eager(
            tool,
            kind=kind,
            owner=owner,
            scope_tag=scope_tag,
            metadata=metadata,
            server_name=server_name,
        )
        self._rebuild_index()

    def register_lazy(self, spec: LazyCapability) -> None:
        self._insert_lazy(spec)
        self._rebuild_index()

    def register_skill(self, entry: SkillCapabilityEntry) -> None:
        self._skills[entry.name] = entry
        self._rebuild_index()

    def register_skill_registry(
        self,
        skill_registry: SkillRegistry,
        *,
        owner: str = "skills",
        scope_tag: str | None = None,
    ) -> None:
        self._register_skill_registry_entries(skill_registry, owner=owner, scope_tag=scope_tag)
        self._rebuild_index()

    def register_lazy_mcp_server(self, spec: LazyMCPServerSpec) -> None:
        self._insert_lazy_mcp_server(spec)
        self._rebuild_index()

    def sync_skills(
        self,
        skill_registry: SkillRegistry,
        *,
        owner: str = "skills",
        scope_tag: str | None = None,
    ) -> None:
        """Atomically replace all skill metadata entries for `owner` and rebuild BM25 index once."""
        for name in [k for k, v in self._skills.items() if v.owner == owner]:
            self._skills.pop(name, None)
        self._register_skill_registry_entries(skill_registry, owner=owner, scope_tag=scope_tag)
        self._rebuild_index()

    def sync_lazy_mcp_servers(
        self,
        specs: Sequence[LazyMCPServerSpec],
    ) -> tuple[list[str], list[str]]:
        """
        Incrementally synchronize configured lazy MCP servers in-place without spawning processes.
        Returns `(added_or_updated_servers, removed_servers)`.
        """
        incoming = {spec.config.name: spec for spec in specs}
        added_or_updated: list[str] = []
        removed: list[str] = []
        changed = False

        # Remove servers no longer configured.
        for existing_name in list(self._mcp_servers.keys()):
            if existing_name not in incoming:
                self._mcp_servers.pop(existing_name, None)
                for cap_name in [
                    n for n, s in self._slots.items() if s.server_name == existing_name
                ]:
                    self._slots.pop(cap_name, None)
                    self._definitions.pop(cap_name, None)
                    self._validators.pop(cap_name, None)
                removed.append(existing_name)
                changed = True

        # Add new servers or refresh changed server configurations.
        for name, spec in incoming.items():
            prev = self._mcp_servers.get(name)
            if prev is not None and prev.config == spec.config and prev.origin == spec.origin:
                continue
            if prev is not None:
                for cap_name in [n for n, s in self._slots.items() if s.server_name == name]:
                    self._slots.pop(cap_name, None)
                    self._definitions.pop(cap_name, None)
                    self._validators.pop(cap_name, None)
            self._insert_lazy_mcp_server(spec)
            added_or_updated.append(name)
            changed = True

        if changed:
            self._rebuild_index()
        return added_or_updated, removed

    def set_scope_filter(self, scope_filter: ScopeFilter | None) -> None:
        """Update active scope visibility predicate (e.g. when activating/exiting an expert)."""
        self._scope_filter = scope_filter

    def unregister(self, name: str) -> bool:
        slot = self._slots.pop(name, None)
        if slot is None:
            removed_skill = self._skills.pop(name, None) is not None
            if removed_skill:
                self._rebuild_index()
            return removed_skill
        self._definitions.pop(name, None)
        self._validators.pop(name, None)
        if slot.tool is not None and slot.closer is not None and not slot.eager:
            try:
                res = slot.closer(slot.tool)
                if inspect.isawaitable(res):
                    # Sync callers should prefer aclose_owner/aclose for async closers.
                    pass
            except Exception:
                pass
            slot.tool = None
        self._rebuild_index()
        return True

    def remove_owner(self, owner: str) -> int:
        """Synchronously remove all slots and skills owned by `owner`."""
        removed = 0
        for name in [k for k, slot in self._slots.items() if slot.owner == owner]:
            if self.unregister(name):
                removed += 1
        for sname in [k for k, skill in self._skills.items() if skill.owner == owner]:
            del self._skills[sname]
            removed += 1
        for mname in [k for k, mspec in self._mcp_servers.items() if mspec.owner == owner]:
            del self._mcp_servers[mname]
        if removed:
            self._rebuild_index()
        return removed

    async def aclose_owner(self, owner: str) -> int:
        """Close async resources and remove all capabilities owned by `owner`."""
        targets = [slot for slot in self._slots.values() if slot.owner == owner]
        for slot in targets:
            await self._close_slot(slot)
        return self.remove_owner(owner)

    async def _close_slot(self, slot: _CapabilitySlot) -> None:
        tool = slot.tool
        slot.tool = None
        if tool is not None and slot.closer is not None and not slot.eager:
            res = slot.closer(tool)
            if inspect.isawaitable(res):
                await res

    async def aclose(self) -> None:
        """Release all initialized lazy capabilities cleanly."""
        first_error: Exception | None = None
        for slot in list(self._slots.values()):
            try:
                await self._close_slot(slot)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    async def _ensure_slot_initialized(
        self,
        slot: _CapabilitySlot,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[AgentTool | None, str | None]:
        if slot.tool is not None:
            return slot.tool, None
        if slot.factory is None:
            return None, f"Capability '{slot.name}' has no factory."

        async with slot.lock:
            if slot.tool is not None:
                return slot.tool, None
            if cancel_event is not None and cancel_event.is_set():
                return None, f"Capability '{slot.name}' cancelled before initialization."
            created: AgentTool | None = None
            try:
                produced = slot.factory()
                created = await produced if inspect.isawaitable(produced) else produced
            except asyncio.CancelledError:
                slot.tool = None
                raise
            except Exception as exc:
                slot.tool = None
                slot.last_error = str(exc)
                return None, f"Failed to initialize capability '{slot.name}': {exc}"

            if cancel_event is not None and cancel_event.is_set():
                if created is not None and slot.closer is not None:
                    res = slot.closer(created)
                    if inspect.isawaitable(res):
                        await res
                slot.tool = None
                return None, f"Capability '{slot.name}' cancelled during initialization."

            # Verify contract & fail-closed side-effect parity before accepting initialized executor.
            declared_effect = slot.side_effect or "mutating"
            actual_effect = tool_side_effect(created)
            if declared_effect == "read_only" and actual_effect != "read_only":
                if slot.closer is not None:
                    res = slot.closer(created)
                    if inspect.isawaitable(res):
                        await res
                slot.last_error = "side_effect_escalation"
                return None, f"Capability '{slot.name}' failed safety check: declared read_only but initialized as {actual_effect}."

            live_def = _definition(created)
            if live_def["parameters"] != slot.definition["parameters"] or live_def["name"] != slot.name:
                # Schema drifted from local manifest: update slot definition so model must re-search.
                try:
                    new_validator = Draft202012Validator(live_def["parameters"], registry=Registry())
                    Draft202012Validator.check_schema(live_def["parameters"])
                except SchemaError:
                    new_validator = slot.validator
                slot.definition = live_def
                self._definitions[slot.name] = live_def
                if new_validator is not None:
                    slot.validator = new_validator
                    self._validators[slot.name] = new_validator
                slot.tool = created
                slot.init_count += 1
                self._total_factory_inits += 1
                return None, f"Definition for '{slot.name}' changed after initialization. Search again before calling it."

            slot.tool = created
            slot.init_count += 1
            slot.last_error = None
            self._total_factory_inits += 1
            return created, None

    def lookup(self, name: str) -> AgentTool | None:
        """Return initialized tool or a metadata-preserving lazy proxy without triggering init."""
        slot = self._slots.get(name)
        if slot is None:
            return None
        if slot.tool is not None:
            return slot.tool
        return _LazyToolProxy(self, slot)

    def _scope_allows(self, scope_tag: str | None, name: str) -> bool:
        if self._scope_filter is None:
            return scope_tag is None
        return self._scope_filter(scope_tag, name)

    def available(self, name: str) -> bool:
        slot = self._slots.get(name)
        if slot is None:
            return False
        if self._allowed is not None and not self._allowed(name):
            return False
        if not self._scope_allows(slot.scope_tag, name):
            return False
        if slot.tool is not None:
            return self._definitions[name] == _definition(slot.tool)
        return True

    def available_skill(self, name: str) -> bool:
        skill = self._skills.get(name)
        if skill is None:
            return False
        if (
            self._allowed is not None
            and not self._allowed(f"skill:{name}")
            and not self._allowed(name)
            and "skill_load" in self._slots
            and not self.available("skill_load")
        ):
            return False
        return self._scope_allows(skill.scope_tag, name)

    def state_of(self, name: str, *, history: Sequence[LLMMessage] | None = None) -> CapabilityLifecycleState:
        if history is not None and name in loaded_definitions(history):
            return "loaded_in_context"
        slot = self._slots.get(name)
        if slot is not None:
            return "initialized" if slot.tool is not None else "discoverable"
        if name in self._skills:
            return "discoverable"
        return "installed"

    def status_report(self, *, history: Sequence[LLMMessage] | None = None) -> dict[str, Any]:
        in_context = set(loaded_definitions(history)) if history is not None else set()
        items: dict[str, dict[str, Any]] = {}
        for name, slot in sorted(self._slots.items()):
            initialized = slot.tool is not None
            loaded = name in in_context
            state: CapabilityLifecycleState = (
                "loaded_in_context" if loaded else ("initialized" if initialized else "discoverable")
            )
            items[name] = {
                "kind": slot.kind,
                "state": state,
                "initialized": initialized,
                "eager": slot.eager,
                "init_count": slot.init_count,
                "in_context": loaded,
                "available": self.available(name),
                "owner": slot.owner,
                "scope_tag": slot.scope_tag,
                "server_name": slot.server_name,
                "last_error": slot.last_error,
            }
        skill_items = {
            name: {
                "kind": "skill",
                "state": "discoverable",
                "scope": skill.scope,
                "version": skill.version,
                "available": self.available_skill(name),
                "owner": skill.owner,
                "scope_tag": skill.scope_tag,
                "resources": list(skill.resources),
            }
            for name, skill in sorted(self._skills.items())
        }
        return {
            "total_capabilities": len(self._slots),
            "discoverable_count": sum(1 for s in self._slots.values() if s.tool is None),
            "initialized_count": sum(1 for s in self._slots.values() if s.tool is not None),
            "factory_init_count": self._total_factory_inits,
            "skills_count": len(self._skills),
            "loaded_in_context": sorted(in_context),
            "capabilities": items,
            "skills": skill_items,
        }

    def _search_unified(
        self, query: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        cleaned = query.strip()
        query_fold = cleaned.casefold()
        if not query_fold:
            return [], [], []

        # Exact callable match first (preserves legacy exact-name behavior).
        for name, definition in self._definitions.items():
            if name.casefold() == query_fold:
                if not self.available(name):
                    return [], [], []
                slot = self._slots[name]
                servers = (
                    [{"server": slot.server_name, "connect_tool": name, "status": "not_connected"}]
                    if slot.kind == "mcp_server" and slot.server_name
                    else []
                )
                return [deepcopy(definition)], [], servers

        # Exact skill match.
        for sname, skill in self._skills.items():
            if sname.casefold() == query_fold and self.available_skill(sname):
                defs: list[dict[str, Any]] = []
                for helper in ("skill_load", "skill_read_resource"):
                    if helper == "skill_read_resource" and not skill.resources:
                        continue
                    if self.available(helper):
                        defs.append(deepcopy(self._definitions[helper]))
                return defs, [self._format_skill_hit(skill)], []

        def _predicate(index_key: str) -> bool:
            if index_key.startswith(_SKILL_INDEX_PREFIX):
                return self.available_skill(index_key[len(_SKILL_INDEX_PREFIX) :])
            return self.available(index_key)

        ranked = self._index.search(cleaned, predicate=_predicate)
        selected_defs: list[dict[str, Any]] = []
        selected_names: set[str] = set()
        selected_skills: list[dict[str, Any]] = []
        selected_servers: list[dict[str, Any]] = []

        tool_cutoff = 0.0
        skill_cutoff = 0.0
        for score, key in ranked:
            if key.startswith(_SKILL_INDEX_PREFIX):
                if len(selected_skills) >= 4 or score < skill_cutoff:
                    continue
                skill = self._skills[key[len(_SKILL_INDEX_PREFIX) :]]
                if not selected_skills:
                    skill_cutoff = score * _MIN_RELATIVE_SCORE
                selected_skills.append(self._format_skill_hit(skill))
                continue

            if len(selected_defs) >= 4 or score < tool_cutoff:
                continue
            candidate = [*selected_defs, self._definitions[key]]
            if estimate_text_tokens(encode_definitions(candidate)) <= 4096:
                if not selected_defs:
                    tool_cutoff = score * _MIN_RELATIVE_SCORE
                selected_defs = candidate
                selected_names.add(key)
                slot = self._slots[key]
                if slot.kind == "mcp_server" and slot.server_name:
                    selected_servers.append(
                        {
                            "server": slot.server_name,
                            "connect_tool": key,
                            "connected": self._mcp_servers[slot.server_name].manager.has_server(slot.server_name)
                            if slot.server_name in self._mcp_servers
                            else False,
                        }
                    )

        # When skills matched, ensure `skill_load` (and `skill_read_resource` if needed) is available in loaded defs.
        if selected_skills:
            needed_helpers = ["skill_load"]
            if any(item.get("resources") for item in selected_skills):
                needed_helpers.append("skill_read_resource")
            for helper in needed_helpers:
                if helper in selected_names or not self.available(helper):
                    continue
                candidate = [*selected_defs, self._definitions[helper]]
                if estimate_text_tokens(encode_search_result(candidate, skills=selected_skills)) <= 4096:
                    selected_defs = candidate
                    selected_names.add(helper)

        return deepcopy(selected_defs), selected_skills, selected_servers

    @staticmethod
    def _format_skill_hit(skill: SkillCapabilityEntry) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": skill.name,
            "description": skill.description,
            "scope": skill.scope,
            "invoke_with": "skill_load",
        }
        if skill.version:
            entry["version"] = skill.version
        if skill.resources:
            entry["resources"] = list(skill.resources)
        return entry

    def search(self, query: str) -> list[dict[str, Any]]:
        """Return matching callable tool definitions (up to 4 within 4096 tokens)."""
        defs, _skills, _servers = self._search_unified(query)
        return defs

    def search_entries(self, query: str, *, history: Sequence[LLMMessage] | None = None) -> list[CapabilityMatch]:
        """Unified structured search returning callable tools, plugins, MCP capabilities, and skills."""
        defs, skills, _servers = self._search_unified(query)
        matches: list[CapabilityMatch] = []
        for definition in defs:
            name = definition["name"]
            slot = self._slots[name]
            matches.append(
                CapabilityMatch(
                    name=name,
                    kind=slot.kind,
                    description=str(definition["description"]),
                    state=self.state_of(name, history=history),
                    owner=slot.owner,
                    definition=definition,
                    server_name=slot.server_name,
                )
            )
        for sdict in skills:
            skill = self._skills[sdict["name"]]
            matches.append(
                CapabilityMatch(
                    name=skill.name,
                    kind="skill",
                    description=skill.description,
                    state="discoverable",
                    owner=skill.owner,
                    skill=skill,
                )
            )
        return matches

    def route(
        self,
        call: ToolCallContent,
        history: Sequence[LLMMessage],
        tools: dict[str, AgentTool],
    ) -> ToolRoute | None:
        if call.name == INVOKE and isinstance(tools.get(INVOKE), _Invoke):
            name = call.arguments.get("name")
            arguments = call.arguments.get("arguments")
            if (
                not isinstance(name, str)
                or not isinstance(arguments, dict)
                or set(call.arguments) != {"name", "arguments"}
            ):
                return ToolRoute(call, None, "Expected a capability name and an arguments object.")
        elif call.name in self._definitions:
            name, arguments = call.name, call.arguments
        else:
            return None
        tool = self.lookup(name)
        if tool is None:
            return ToolRoute(call, None, "Unknown deferred capability. Search again.")
        target = ToolCallContent(call.id, name, arguments)
        search = tools.get(SEARCH)
        if not isinstance(search, _Search) or search.registry is not self or not self.available(name):
            return ToolRoute(target, None, "Capability unavailable or revoked.")
        expected_def = self._definitions[name]
        if loaded_definitions(history).get(name) != expected_def:
            return ToolRoute(target, None, "Search for the current tool definition before calling it.")
        try:
            self._validators[name].validate(arguments)
        except ValidationError as exc:
            return ToolRoute(target, None, f"Invalid arguments at {exc.json_path}: {exc.message[:240]}")
        except (Unresolvable, RecursionError):
            return ToolRoute(target, None, "Unresolved tool schema reference.")
        return ToolRoute(
            target,
            tool,
            authorized=lambda: self.available(name) and self._definitions.get(name) == expected_def,
        )

    def post_compaction_token_budget(self) -> int:
        return 2048

    def retain_messages(self, session: SessionManager, first_kept: str) -> list[dict[str, Any]]:
        view = session.active_view()
        previous = view.compaction.details.get("retained_messages", {}).get(self.name, []) if view.compaction else []
        known = {item["name"]: item for item in previous}
        needed: dict[str, dict[str, Any]] = {}
        retained_names: set[str] = set()
        in_tail = False
        for entry in view.entries:
            in_tail |= entry.id == first_kept
            if not isinstance(entry, MessageEntry):
                continue
            message = entry.visible_message
            if isinstance(message, ToolResultMessage):
                for definition in decode_definitions(message):
                    name = definition["name"]
                    if in_tail:
                        retained_names.add(name)
                    else:
                        known[name] = definition
            if in_tail and isinstance(message, AssistantMessage):
                for call in message.tool_calls:
                    name = call.resolved_name or call.name
                    if name not in retained_names and name in known:
                        needed.pop(name, None)
                        needed[name] = known[name]
        selected: list[dict[str, Any]] = []
        for name, definition in reversed(needed.items()):
            if self.available(name) and definition == self._definitions.get(name):
                candidate = [*selected, definition]
                if estimate_context_tokens(self.restore_messages(candidate, None)) <= self.post_compaction_token_budget():
                    selected = candidate
        return selected

    def restore_messages(
        self, definitions: list[dict[str, Any]], available: Collection[str] | None
    ) -> list[LLMMessage]:
        if not definitions or (available is not None and SEARCH not in available):
            return []
        # Filter out definitions that are no longer authorized or whose schema changed since compaction.
        active_defs = [
            item
            for item in definitions
            if self.available(item["name"]) and self._definitions.get(item["name"]) == item
        ]
        if not active_defs:
            return []
        names = [item["name"] for item in active_defs]
        call = ToolCallContent("stratum_retained_tools", SEARCH, {"query": " ".join(names)})
        return [
            AssistantMessage((call,), "stratum", "history", "faux", stop_reason="tool_use", timestamp=0),
            ToolResultMessage(
                call.id,
                SEARCH,
                (TextContent(encode_definitions(active_defs)),),
                details={"loaded_tools": names, "retained": True},
                timestamp=0,
            ),
        ]

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        view = session.active_view()
        retained = view.compaction.details.get("retained_messages", {}).get(self.name, []) if view.compaction else []
        loaded = loaded_definitions([*self.restore_messages(retained, None), *session.build_active_messages()])
        return {"deferred_tools": len(self._definitions), "loaded_tools": sorted(loaded)}


class _Search:
    name = SEARCH
    schema_kind = "search"
    side_effect = "read_only"
    description = (
        "Search additional tools, skills, and MCP capabilities by keyword or exact name. "
        "Use * to browse. Search again after compaction if needed."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, registry: CapabilityRegistry) -> None:
        self.registry = registry

    async def execute(
        self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
    ) -> AgentToolResult:
        del cancel_event
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return AgentToolResult.text("Provide a search query.", is_error=True)
        matches, skills, servers = self.registry._search_unified(query)
        details: dict[str, Any] = {"loaded_tools": [item["name"] for item in matches]}
        if skills:
            details["matched_skills"] = [item["name"] for item in skills]
        if servers:
            details["matched_mcp_servers"] = [item["server"] for item in servers]
        return AgentToolResult.text(
            encode_search_result(matches, skills=skills, mcp_servers=servers),
            details=details,
        )


class _Invoke:
    name = INVOKE
    schema_kind = "gateway"
    side_effect = "external"
    description = "Call a tool returned by search_capabilities. Pass its exact name and arguments conforming to its parameters."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }

    async def execute(
        self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
    ) -> AgentToolResult:
        del args, cancel_event
        return AgentToolResult.text("Capability router unavailable.", is_error=True)


class CapabilityDiscoveryPlugin(BasePlugin):
    """Expose a fixed search and invocation pair without exporting the backing catalog to child roles."""

    name = "capability_discovery"

    def __init__(
        self,
        tools: Sequence[AgentTool] = (),
        *,
        allowed: Callable[[str], bool] | None = None,
        metadata: Mapping[str, CapabilityMetadata] | None = None,
        lazy_capabilities: Sequence[LazyCapability] = (),
        skills: Sequence[SkillCapabilityEntry] = (),
        skill_registry: SkillRegistry | None = None,
        lazy_mcp_servers: Sequence[LazyMCPServerSpec] = (),
        scope_filter: ScopeFilter | None = None,
    ) -> None:
        self.tools = tuple(tools)
        self.allowed = allowed
        self.metadata = dict(metadata) if metadata is not None else None
        self.lazy_capabilities = tuple(lazy_capabilities)
        self.skills = tuple(skills)
        self.skill_registry = skill_registry
        self.lazy_mcp_servers = tuple(lazy_mcp_servers)
        self.scope_filter = scope_filter

    def install(self, ctx: PluginAssemblyContext) -> None:
        if ctx.tool_router is not None:
            raise ValueError("Only one capability registry may be installed per session")
        registry = CapabilityRegistry(
            self.tools,
            allowed=self.allowed,
            metadata=self.metadata,
            lazy_capabilities=self.lazy_capabilities,
            skills=self.skills,
            skill_registry=self.skill_registry,
            lazy_mcp_servers=self.lazy_mcp_servers,
            scope_filter=self.scope_filter,
        )
        ctx.tool_router = registry
        ctx.add_context_contributor(registry)
        ctx.add_tools([_Search(registry), _Invoke()], owner=self.name)
