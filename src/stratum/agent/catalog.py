"""Owned capability catalogs ensuring declaration/execution parity and atomic plugin teardown."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .types import AgentTool

DEFAULT_RESOURCE_OWNER = "host"


@dataclass(frozen=True, slots=True)
class ToolEntry:
    """Single registered tool bound to an explicit resource owner."""

    tool: AgentTool
    owner: str = DEFAULT_RESOURCE_OWNER


@dataclass(frozen=True, slots=True)
class _ToolCatalogSnapshot:
    order: tuple[str, ...]
    stacks: dict[str, tuple[ToolEntry, ...]]


class ToolCatalog:
    """
    Single source of truth for agent tools.

    Guarantees:
    - Every tool name maps to exactly one active implementation (schema == executor).
    - Duplicate registrations fail loudly with `ValueError` unless `replace()` is called explicitly.
    - Explicit cross-owner replacement preserves the shadowed entry on a stack so unloading the
      replacing plugin restores the host (or previous owner's) tool cleanly.
    - Supports atomic state snapshots for transactional setup/replace rollback.
    """

    def __init__(self, tools: Sequence[AgentTool] = (), *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        self._order: list[str] = []
        self._stacks: dict[str, list[ToolEntry]] = {}
        for tool in tools:
            self.register(tool, owner=owner)

    @staticmethod
    def _validate_name(name: str) -> str:
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("Tool name cannot be empty")
        return cleaned

    @staticmethod
    def _validate_owner(owner: str) -> str:
        cleaned = owner.strip()
        if not cleaned:
            raise ValueError("Tool owner cannot be empty")
        return cleaned

    def register(self, tool: AgentTool, *, owner: str = DEFAULT_RESOURCE_OWNER) -> None:
        name = self._validate_name(tool.name)
        resolved_owner = self._validate_owner(owner)
        existing = self._stacks.get(name)
        if existing:
            raise ValueError(
                f"Tool '{name}' already registered (owner={existing[-1].owner!r}). "
                "Use replace_tool() explicitly."
            )
        self._stacks[name] = [ToolEntry(tool=tool, owner=resolved_owner)]
        self._order.append(name)

    def replace(self, tool: AgentTool, *, owner: str = DEFAULT_RESOURCE_OWNER) -> ToolEntry:
        """Explicitly replace an existing tool, returning the previously active entry."""
        name = self._validate_name(tool.name)
        resolved_owner = self._validate_owner(owner)
        stack = self._stacks.get(name)
        if not stack:
            raise KeyError(f"Unknown tool '{name}'")
        previous = stack[-1]
        entry = ToolEntry(tool=tool, owner=resolved_owner)
        if previous.owner == resolved_owner:
            stack[-1] = entry
        else:
            # Remove any buried entry by the same owner before pushing on top so teardown is clean.
            stack[:] = [item for item in stack if item.owner != resolved_owner]
            stack.append(entry)
        return previous

    def remove(self, name: str, *, owner: str | None = None) -> bool:
        """
        Remove a tool by name.

        When `owner` is given, only entries owned by `owner` are removed; if that owner was
        shadowing an earlier entry, the shadowed tool is automatically restored.
        """
        stack = self._stacks.get(name)
        if not stack:
            return False
        if owner is None:
            del self._stacks[name]
            self._order.remove(name)
            return True
        resolved_owner = self._validate_owner(owner)
        remaining = [item for item in stack if item.owner != resolved_owner]
        if len(remaining) == len(stack):
            return False
        if remaining:
            self._stacks[name] = remaining
        else:
            del self._stacks[name]
            self._order.remove(name)
        return True

    def remove_owner(self, owner: str) -> int:
        """Release all tool registrations owned by `owner`, restoring any shadowed tools."""
        resolved_owner = self._validate_owner(owner)
        removed = 0
        for name in list(self._order):
            stack = self._stacks[name]
            remaining = [item for item in stack if item.owner != resolved_owner]
            diff = len(stack) - len(remaining)
            if diff == 0:
                continue
            removed += diff
            if remaining:
                self._stacks[name] = remaining
            else:
                del self._stacks[name]
                self._order.remove(name)
        return removed

    def replace_owner(self, owner: str, tools: Sequence[AgentTool]) -> None:
        """Atomically replace all tools belonging to `owner` (e.g. dynamic MCP sync)."""
        resolved_owner = self._validate_owner(owner)
        snap = self.clone_state()
        try:
            self.remove_owner(resolved_owner)
            for tool in tools:
                self.register(tool, owner=resolved_owner)
        except Exception:
            self.restore_state(snap)
            raise

    def get(self, name: str) -> AgentTool | None:
        stack = self._stacks.get(name)
        return stack[-1].tool if stack else None

    def owner_of(self, name: str) -> str | None:
        stack = self._stacks.get(name)
        return stack[-1].owner if stack else None

    def entries(self) -> tuple[ToolEntry, ...]:
        return tuple(self._stacks[name][-1] for name in self._order)

    def names(self) -> tuple[str, ...]:
        return tuple(self._order)

    def snapshot(self) -> tuple[AgentTool, ...]:
        """Return an immutable ordered snapshot shared by request schemas and tool execution."""
        return tuple(self._stacks[name][-1].tool for name in self._order)

    def by_name(self) -> dict[str, AgentTool]:
        return {name: self._stacks[name][-1].tool for name in self._order}

    def clone_state(self) -> _ToolCatalogSnapshot:
        return _ToolCatalogSnapshot(
            order=tuple(self._order),
            stacks={name: tuple(stack) for name, stack in self._stacks.items()},
        )

    def restore_state(self, snapshot: _ToolCatalogSnapshot) -> None:
        self._order = list(snapshot.order)
        self._stacks = {name: list(stack) for name, stack in snapshot.stacks.items()}

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._stacks

    def __len__(self) -> int:
        return len(self._order)


@dataclass(frozen=True, slots=True)
class GuidanceEntry:
    """Single static Zone A guidance snippet tagged with its resource owner."""

    owner: str
    text: str


class GuidanceCatalog:
    """Owner-tracked Zone A static prompt guidance blocks with deterministic deduplicated rendering."""

    def __init__(self) -> None:
        self._entries: list[GuidanceEntry] = []

    def add(self, text: str, *, owner: str = DEFAULT_RESOURCE_OWNER, base_prompt: str = "") -> bool:
        snippet = text.strip()
        if not snippet or snippet in base_prompt:
            return False
        resolved_owner = owner.strip() or DEFAULT_RESOURCE_OWNER
        if any(e.owner == resolved_owner and e.text == snippet for e in self._entries):
            return False
        already_present = any(e.text == snippet for e in self._entries)
        self._entries.append(GuidanceEntry(owner=resolved_owner, text=snippet))
        return not already_present

    def remove(self, text: str, *, owner: str | None = None) -> bool:
        snippet = text.strip()
        if not snippet:
            return False
        resolved_owner = owner.strip() if owner is not None else None
        new_entries: list[GuidanceEntry] = []
        removed = False
        for entry in self._entries:
            if entry.text == snippet and (resolved_owner is None or entry.owner == resolved_owner):
                removed = True
                continue
            new_entries.append(entry)
        if removed:
            self._entries = new_entries
        return removed

    def remove_owner(self, owner: str) -> int:
        resolved_owner = owner.strip()
        if not resolved_owner:
            return 0
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.owner != resolved_owner]
        return before - len(self._entries)

    def entries(self) -> tuple[GuidanceEntry, ...]:
        return tuple(self._entries)

    def render(self, base_prompt: str) -> str:
        parts: list[str] = [base_prompt]
        seen: set[str] = set()
        for entry in self._entries:
            if entry.text in seen or entry.text in base_prompt:
                continue
            seen.add(entry.text)
            parts.append(entry.text)
        return "\n\n".join(parts)

    def clone_state(self) -> tuple[GuidanceEntry, ...]:
        return tuple(self._entries)

    def restore_state(self, snapshot: tuple[GuidanceEntry, ...]) -> None:
        self._entries = list(snapshot)
