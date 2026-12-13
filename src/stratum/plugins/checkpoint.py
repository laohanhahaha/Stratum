"""Reusable file checkpoint, conflict-checked rollback, and side-effect verification plugin."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from stratum.agent.hooks import BaseHarnessHook, HarnessHook
from stratum.agent.types import AfterToolCallResult, AgentToolResult
from stratum.ai.types import AssistantMessage, ToolCallContent

from .base import BasePlugin, PluginAssemblyContext

if TYPE_CHECKING:
    from stratum.recovery.checkpoint import CheckpointManager, FileSnapshotRecord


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
        self._pending: dict[str, FileSnapshotRecord] = {}

    async def on_tool_allowed(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
    ) -> Callable[[], None] | None:
        del assistant_msg
        if tool_call.name in self.mutating_tools:
            raw_path = tool_call.arguments.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                record = self.manager.capture_before_write(
                    raw_path.strip(),
                    anchor_entry_id=self.get_leaf_id(),
                )
                self._pending[tool_call.id] = record

                def discard() -> None:
                    self._pending.pop(tool_call.id, None)
                    self.manager.discard(record)

                return discard
        return None

    async def after_tool(
        self,
        assistant_msg: AssistantMessage,
        tool_call: ToolCallContent,
        result: AgentToolResult,
    ) -> AfterToolCallResult | None:
        del assistant_msg, result
        record = self._pending.pop(tool_call.id, None)
        if record is not None:
            self.manager.complete(record)
        return None


class FileCheckpointPlugin(BasePlugin):
    """
    Reusable file versioning and recovery verification plugin.
    Wires CheckpointManager as a RecoveryVerifier, RollbackProvider, parent CheckpointHook,
    and parent-anchored mutating subagent CheckpointHook.
    """

    name = "file_checkpoint"

    def __init__(
        self,
        manager: CheckpointManager | None = None,
        *,
        mutating_tools: frozenset[str] = frozenset({"write", "edit"}),
    ) -> None:
        self.manager = manager
        self.mutating_tools = mutating_tools

    def install(self, ctx: PluginAssemblyContext) -> None:
        from stratum.recovery.checkpoint import CheckpointManager

        mgr = self.manager or CheckpointManager(ctx.cwd)
        ctx.checkpoint_manager = mgr
        ctx.add_recovery_verifier(mgr)
        ctx.set_rollback_provider(mgr)
        ctx.add_hook(
            CheckpointHook(mgr, lambda: ctx.session.leaf_id, mutating_tools=self.mutating_tools),
            skip_if_present=True,
        )

        def _child_builder(spec: Any, parent_anchor_id: str | None) -> list[HarnessHook]:
            if getattr(spec, "can_mutate_workspace", False):
                return [
                    CheckpointHook(mgr, lambda: parent_anchor_id, mutating_tools=self.mutating_tools)
                ]
            return []

        ctx.add_child_hook_builder(_child_builder)
