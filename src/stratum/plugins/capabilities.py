"""Optional, session-local discovery for host-provided tools with a stable public schema."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Collection, Sequence
from copy import deepcopy
from typing import Any, ClassVar

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from stratum.agent.catalog import ToolCatalog
from stratum.agent.types import AgentTool, AgentToolResult, ToolRoute
from stratum.ai.deferred import (
    INVOKE,
    SEARCH,
    decode_definitions,
    encode_definitions,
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

from .base import BasePlugin, PluginAssemblyContext


def _definition(tool: AgentTool) -> dict[str, Any]:
    return {"type": "function", "name": tool.name, "description": tool.description, "parameters": deepcopy(tool.parameters)}


class CapabilityRegistry(BaseContextContributor):
    """Definitions are frozen at assembly. The host can withdraw permission at any time."""

    name = "capability_registry"

    def __init__(self, tools: Sequence[AgentTool], *, allowed: Callable[[str], bool] | None = None) -> None:
        self._catalog = ToolCatalog(tools)
        self._allowed = allowed
        self._definitions = {tool.name: _definition(tool) for tool in tools}
        self._validators: dict[str, Draft202012Validator] = {}
        for name, definition in self._definitions.items():
            if name in {SEARCH, INVOKE} or name != name.strip():
                raise ValueError(f"Invalid deferred tool name: {name}")
            try:
                Draft202012Validator.check_schema(definition["parameters"])
            except SchemaError as exc:
                raise ValueError(f"Invalid schema for {name}: {exc.message}") from exc
            self._validators[name] = Draft202012Validator(definition["parameters"], registry=Registry())

    def lookup(self, name: str) -> AgentTool | None:
        return self._catalog.get(name)

    def available(self, name: str) -> bool:
        tool = self.lookup(name)
        return (tool is not None and (self._allowed is None or self._allowed(name))
                and self._definitions[name] == _definition(tool))

    def search(self, query: str) -> list[dict[str, Any]]:
        query = query.strip().casefold()
        terms = set(re.findall(r"[^\W_]+", query))
        ranked: list[tuple[int, str]] = []
        for name, definition in self._definitions.items():
            label = name.casefold()
            description = definition["description"].casefold()
            score = sum(3 * (term in label) + (term in description) for term in terms)
            if label == query:
                ranked = [(0, name)] if self.available(name) else []
                break
            if (score or query == "*") and self.available(name):
                ranked.append((-score, name))
        selected: list[dict[str, Any]] = []
        for _, name in sorted(ranked):
            candidate = [*selected, self._definitions[name]]
            if estimate_text_tokens(encode_definitions(candidate)) <= 4096:
                selected = candidate
            if len(selected) == 4:
                break
        return deepcopy(selected)

    def route(self, call: ToolCallContent, history: Sequence[LLMMessage], tools: dict[str, AgentTool]) -> ToolRoute | None:
        if call.name == INVOKE and isinstance(tools.get(INVOKE), _Invoke):
            name = call.arguments.get("name")
            arguments = call.arguments.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, dict) or set(call.arguments) != {"name", "arguments"}:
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
        if loaded_definitions(history).get(name) != self._definitions[name]:
            return ToolRoute(target, None, "Search for the current tool definition before calling it.")
        try:
            self._validators[name].validate(arguments)
        except ValidationError as exc:
            return ToolRoute(target, None, f"Invalid arguments at {exc.json_path}: {exc.message[:240]}")
        except (Unresolvable, RecursionError):
            return ToolRoute(target, None, "Unresolved tool schema reference.")
        return ToolRoute(target, tool, authorized=lambda: self.available(name))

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
            if self.available(name) and definition == self._definitions[name]:
                candidate = [*selected, definition]
                if estimate_context_tokens(self.restore_messages(candidate, None)) <= self.post_compaction_token_budget():
                    selected = candidate
        return selected

    def restore_messages(self, definitions: list[dict[str, Any]], available: Collection[str] | None) -> list[LLMMessage]:
        if not definitions or (available is not None and SEARCH not in available):
            return []
        names = [item["name"] for item in definitions]
        call = ToolCallContent("stratum_retained_tools", SEARCH, {"query": " ".join(names)})
        return [
            AssistantMessage((call,), "stratum", "history", "faux", stop_reason="tool_use", timestamp=0),
            ToolResultMessage(call.id, SEARCH, (TextContent(encode_definitions(definitions)),),
                              details={"loaded_tools": names, "retained": True}, timestamp=0),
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
    description = "Search additional tools by keyword or exact name. Use * to browse. Search again after compaction if needed."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False,
    }

    def __init__(self, registry: CapabilityRegistry) -> None:
        self.registry = registry

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return AgentToolResult.text("Provide a search query.", is_error=True)
        matches = self.registry.search(query)
        return AgentToolResult.text(encode_definitions(matches), details={"loaded_tools": [item["name"] for item in matches]})


class _Invoke:
    name = INVOKE
    schema_kind = "gateway"
    side_effect = "external"
    description = "Call a tool returned by search_capabilities. Pass its exact name and arguments conforming to its parameters."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
        "required": ["name", "arguments"], "additionalProperties": False,
    }

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        return AgentToolResult.text("Capability router unavailable.", is_error=True)


class CapabilityDiscoveryPlugin(BasePlugin):
    """Expose a fixed search and invocation pair without exporting the backing catalog to child roles."""

    name = "capability_discovery"

    def __init__(self, tools: Sequence[AgentTool], *, allowed: Callable[[str], bool] | None = None) -> None:
        self.tools = tuple(tools)
        self.allowed = allowed

    def install(self, ctx: PluginAssemblyContext) -> None:
        if ctx.tool_router is not None:
            raise ValueError("Only one capability registry may be installed per session")
        registry = CapabilityRegistry(self.tools, allowed=self.allowed)
        ctx.tool_router = registry
        ctx.add_context_contributor(registry)
        ctx.add_tools([_Search(registry), _Invoke()], owner=self.name)
