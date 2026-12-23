"""Controlled parent-child communication channel with strict runtime ownership, deduplication, and persistence."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal

from .types import AgentToolResult

ChildLifecycleState = Literal[
    "queued",
    "waiting_slot",
    "waiting_approval",
    "waiting_parent",
    "running",
    "idle",
    "stalled",
    "completed",
    "failed",
    "timed_out",
    "cancelled",
    "closed",
    "unknown",
]
ChildReportKind = Literal["result", "blocked", "finding"]
ParentDirectiveKind = Literal["assign", "steer", "reply"]

_VALID_CHILD_KINDS: frozenset[str] = frozenset({"result", "blocked", "finding"})
_VALID_PARENT_KINDS: frozenset[str] = frozenset({"assign", "steer", "reply"})
_ACTIVE_STATES: frozenset[str] = frozenset(
    {"queued", "waiting_slot", "waiting_approval", "waiting_parent", "running"}
)


@dataclass(frozen=True, slots=True)
class ChannelMessage:
    """Typed, branch-scoped, deduplicated parent-child message."""

    message_id: str
    session_id: str
    branch_anchor: str | None
    agent_id: str
    task_id: str | None
    job_id: str | None
    direction: Literal["child_to_parent", "parent_to_child"]
    sender: str
    recipient: str
    kind: str
    content: str
    created_at: float
    acknowledged: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChannelMessage:
        return cls(
            message_id=str(data["message_id"]),
            session_id=str(data["session_id"]),
            branch_anchor=data.get("branch_anchor"),
            agent_id=str(data["agent_id"]),
            task_id=data.get("task_id"),
            job_id=data.get("job_id"),
            direction=data["direction"],
            sender=str(data["sender"]),
            recipient=str(data["recipient"]),
            kind=str(data["kind"]),
            content=str(data["content"]),
            created_at=float(data.get("created_at", 0.0)),
            acknowledged=bool(data.get("acknowledged", False)),
            metadata=dict(data.get("metadata", {})) if isinstance(data.get("metadata"), dict) else {},
        )


@dataclass(slots=True)
class ChildBinding:
    """Immutable runtime binding pinning one subagent to its owning parent session and branch."""

    agent_id: str
    parent_session_id: str
    role: str
    branch_anchor: str | None
    state: ChildLifecycleState = "queued"
    current_task_id: str | None = None
    current_job_id: str | None = None
    persistent: bool = False
    last_heartbeat_at: float = 0.0
    last_progress_at: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    last_record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "parent_session_id": self.parent_session_id,
            "role": self.role,
            "branch_anchor": self.branch_anchor,
            "state": self.state,
            "current_task_id": self.current_task_id,
            "current_job_id": self.current_job_id,
            "persistent": self.persistent,
            "last_heartbeat_at": self.last_heartbeat_at,
            "last_progress_at": self.last_progress_at,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "error": self.error,
            "last_record": self.last_record,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChildBinding:
        state: ChildLifecycleState = data.get("state", "unknown")
        if state in _ACTIVE_STATES:
            state = "unknown"
        return cls(
            agent_id=str(data["agent_id"]),
            parent_session_id=str(data["parent_session_id"]),
            role=str(data["role"]),
            branch_anchor=data.get("branch_anchor"),
            state=state,
            current_task_id=data.get("current_task_id"),
            current_job_id=data.get("current_job_id"),
            persistent=bool(data.get("persistent", False)),
            last_heartbeat_at=float(data.get("last_heartbeat_at", 0.0)),
            last_progress_at=float(data.get("last_progress_at", 0.0)),
            turns=int(data.get("turns", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            error="Interrupted before restart" if state == "unknown" and not data.get("error") else data.get("error"),
            last_record=data.get("last_record"),
        )


class ParentChildChannel:
    """
    Runtime-enforced parent-child message hub.

    Invariants:
    - Each child `agent_id` is strictly bound to one `parent_session_id` and `branch_anchor`.
    - Children may ONLY report `result`, `blocked`, or `finding` to their bound parent;
      forged recipients, sibling messages, broadcasts, and cross-session delivery raise PermissionError.
    - Deduplicates by `message_id`, enforces bounded queue size, scopes visibility to the active
      branch, and persists state atomically for file-backed sessions.
    """

    def __init__(
        self,
        parent_session_id: str,
        *,
        path: Path | None = None,
        on_branch: Callable[[str], bool] = lambda _anchor: True,
        max_queue_size: int = 64,
        clock: Callable[[], float] = time.monotonic,
        on_child_message: Callable[[ChannelMessage], None] | None = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1.")
        self.parent_session_id = parent_session_id
        self._path = path
        self._on_branch = on_branch
        self.max_queue_size = max_queue_size
        self._clock = clock
        self._on_child_message = on_child_message
        self._bindings: dict[str, ChildBinding] = {}
        self._messages: list[ChannelMessage] = []
        self._by_id: dict[str, ChannelMessage] = {}
        self._blocked_waiters: dict[str, asyncio.Future[str]] = {}
        self._questions: dict[str, ChannelMessage] = {}
        self._blocked_events: dict[str, asyncio.Event] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        if self._path.is_symlink():
            raise ValueError("Invalid channel store path.")
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if raw.get("session_id") != self.parent_session_id:
            raise ValueError("Channel store belongs to another session.")
        for bdata in raw.get("bindings", []):
            if isinstance(bdata, dict):
                binding = ChildBinding.from_dict(bdata)
                self._bindings[binding.agent_id] = binding
        for mdata in raw.get("messages", []):
            if isinstance(mdata, dict):
                msg = ChannelMessage.from_dict(mdata)
                # There is no live waiter after a process restart.
                if msg.kind == "blocked" and not msg.acknowledged:
                    msg = replace(msg, acknowledged=True)
                self._messages.append(msg)
                self._by_id[msg.message_id] = msg

    def _persist(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.is_symlink():
            raise ValueError("Invalid channel store path.")
        payload = {
            "session_id": self.parent_session_id,
            "bindings": [b.to_dict() for b in self._bindings.values()],
            "messages": [m.to_dict() for m in self._messages],
        }
        tmp = self._path.with_name(f"{self._path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp.open("x", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            tmp.replace(self._path)
        finally:
            tmp.unlink(missing_ok=True)

    def _visible(self, anchor: str | None) -> bool:
        return anchor is None or self._on_branch(anchor)

    def bind_child(
        self,
        agent_id: str,
        *,
        role: str,
        branch_anchor: str | None,
        persistent: bool = False,
        task_id: str | None = None,
        job_id: str | None = None,
    ) -> ChildBinding:
        now = self._clock()
        binding = ChildBinding(
            agent_id=agent_id,
            parent_session_id=self.parent_session_id,
            role=role,
            branch_anchor=branch_anchor,
            state="queued",
            current_task_id=task_id,
            current_job_id=job_id,
            persistent=persistent,
            last_heartbeat_at=now,
            last_progress_at=now,
        )
        self._bindings[agent_id] = binding
        self._persist()
        return binding

    def get_binding(self, agent_id: str, *, require_visible: bool = True) -> ChildBinding | None:
        binding = self._bindings.get(agent_id)
        if binding is None:
            return None
        if require_visible and not self._visible(binding.branch_anchor):
            return None
        return binding

    def list_bindings(self, *, visible_only: bool = True) -> list[ChildBinding]:
        return [
            b
            for b in self._bindings.values()
            if not visible_only or self._visible(b.branch_anchor)
        ]

    def update_binding(
        self,
        agent_id: str,
        *,
        state: ChildLifecycleState | None = None,
        task_id: str | None = None,
        job_id: str | None = None,
        progress: bool = False,
        heartbeat: bool = False,
        turns: int | None = None,
        tool_calls: int | None = None,
        total_tokens: int | None = None,
        cost_usd: float | None = None,
        error: str | None = None,
        clear_error: bool = False,
        last_record: dict[str, Any] | None = None,
    ) -> ChildBinding:
        binding = self._bindings.get(agent_id)
        if binding is None:
            raise KeyError(f"Unknown child agent '{agent_id}'.")
        now = self._clock()
        if state is not None:
            binding.state = state
        if task_id is not None:
            if binding.current_task_id != task_id:
                binding.last_record = None
            binding.current_task_id = task_id
        if last_record is not None:
            binding.last_record = last_record
        if job_id is not None:
            binding.current_job_id = job_id
        if heartbeat or progress:
            binding.last_heartbeat_at = now
        if progress:
            binding.last_progress_at = now
        if turns is not None:
            binding.turns = turns
        if tool_calls is not None:
            binding.tool_calls = tool_calls
        if total_tokens is not None:
            binding.total_tokens = total_tokens
        if cost_usd is not None:
            binding.cost_usd = cost_usd
        if clear_error:
            binding.error = None
        elif error is not None:
            binding.error = error
        self._persist()
        return binding

    def send_from_child(
        self,
        *,
        agent_id: str,
        kind: str,
        content: str,
        recipient: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        job_id: str | None = None,
        message_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChannelMessage:
        """
        Submit a message from a bound child strictly to its owning parent session.
        Rejects forged recipients, sibling addresses, broadcasts, and cross-session attempts.
        """
        binding = self._bindings.get(agent_id)
        if binding is None:
            raise PermissionError(f"Unbound or unknown child agent '{agent_id}'.")
        if session_id is not None and session_id != self.parent_session_id:
            raise PermissionError("Cross-session message delivery is forbidden.")
        if recipient is not None and recipient != self.parent_session_id:
            if recipient in self._bindings:
                raise PermissionError(
                    f"Direct sibling communication ('{agent_id}' -> '{recipient}') is forbidden."
                )
            if recipient in ("*", "all", "broadcast"):
                raise PermissionError("Subagent broadcast communication is forbidden.")
            raise PermissionError(
                f"Forged or unauthorized recipient '{recipient}': child '{agent_id}' may only report to its bound parent."
            )
        if kind not in _VALID_CHILD_KINDS:
            raise ValueError(f"Invalid child report kind {kind!r}; expected result, blocked, or finding.")
        if not self._visible(binding.branch_anchor):
            raise PermissionError(f"Child '{agent_id}' belongs to an inactive branch.")

        mid = (message_id or f"msg_{uuid.uuid4().hex[:10]}").strip()
        if mid in self._by_id:
            return self._by_id[mid]

        unacked = sum(
            1 for m in self._messages if m.direction == "child_to_parent" and not m.acknowledged
        )
        if unacked >= self.max_queue_size:
            raise RuntimeError(f"Parent inbox queue limit ({self.max_queue_size}) exceeded.")

        msg = ChannelMessage(
            message_id=mid,
            session_id=self.parent_session_id,
            branch_anchor=binding.branch_anchor,
            agent_id=agent_id,
            task_id=task_id if task_id is not None else binding.current_task_id,
            job_id=job_id if job_id is not None else binding.current_job_id,
            direction="child_to_parent",
            sender=agent_id,
            recipient=self.parent_session_id,
            kind=kind,
            content=content,
            created_at=self._clock(),
            acknowledged=False,
            metadata=dict(metadata) if metadata else {},
        )
        self._messages.append(msg)
        self._by_id[mid] = msg
        self._persist()
        if self._on_child_message is not None:
            self._on_child_message(msg)
        return msg

    def send_from_parent(
        self,
        *,
        session_id: str,
        agent_id: str,
        kind: ParentDirectiveKind,
        content: str,
        task_id: str | None = None,
        message_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChannelMessage:
        """Deliver a parent directive (`assign`, `steer`, `reply`) to an owned child on the active branch."""
        if session_id != self.parent_session_id:
            raise PermissionError("Cross-session parent directive is forbidden.")
        binding = self._bindings.get(agent_id)
        if binding is None:
            raise PermissionError(f"Parent does not own child agent '{agent_id}'.")
        if not self._visible(binding.branch_anchor):
            raise PermissionError(f"Child '{agent_id}' is not on the active branch.")
        if kind not in _VALID_PARENT_KINDS:
            raise ValueError(f"Invalid parent directive kind {kind!r}.")

        mid = (message_id or f"msg_{uuid.uuid4().hex[:10]}").strip()
        if mid in self._by_id:
            return self._by_id[mid]

        if kind == "reply":
            waiter = self._blocked_waiters.get(agent_id)
            question = self._questions.get(agent_id)
            if waiter is None or waiter.done() or question is None:
                raise RuntimeError(f"Child '{agent_id}' has no pending question.")
            if question.task_id != (task_id or binding.current_task_id):
                raise RuntimeError("The pending question belongs to a different task.")
            metadata = {**(metadata or {}), "in_reply_to": question.message_id}

        child_unacked = sum(
            1
            for m in self._messages
            if m.direction == "parent_to_child" and m.agent_id == agent_id and not m.acknowledged
        )
        if child_unacked >= self.max_queue_size:
            raise RuntimeError(f"Child '{agent_id}' directive queue limit ({self.max_queue_size}) exceeded.")

        msg = ChannelMessage(
            message_id=mid,
            session_id=self.parent_session_id,
            branch_anchor=binding.branch_anchor,
            agent_id=agent_id,
            task_id=task_id if task_id is not None else binding.current_task_id,
            job_id=binding.current_job_id,
            direction="parent_to_child",
            sender=self.parent_session_id,
            recipient=agent_id,
            kind=kind,
            content=content,
            created_at=self._clock(),
            acknowledged=False,
            metadata=dict(metadata) if metadata else {},
        )
        self._messages.append(msg)
        self._by_id[mid] = msg
        self._persist()

        if kind == "reply":
            self._blocked_waiters[agent_id].set_result(content)
            self._blocked_events[agent_id].clear()
            self.acknowledge(self._questions[agent_id].message_id)
            self.acknowledge(mid)
        return msg

    async def wait_for_parent_reply(
        self,
        agent_id: str,
        *,
        question: ChannelMessage | None = None,
        cancel_event: asyncio.Event | None = None,
        timeout: float | None = None,
    ) -> str:
        """Suspend a blocked child until the parent sends a `reply`, cancelled, or timed out (no polling)."""
        if agent_id in self._blocked_waiters:
            raise RuntimeError("Only one blocking question may be outstanding per child.")
        question = question or self.latest_blocked_message(agent_id)
        if question is None:
            raise RuntimeError("No pending question.")
        self._questions[agent_id] = question
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()
        self._blocked_waiters[agent_id] = future
        ev = self._blocked_events.setdefault(agent_id, asyncio.Event())
        ev.set()

        cancel_task: asyncio.Task[bool] | None = None
        try:
            if cancel_event is not None:
                if cancel_event.is_set():
                    raise asyncio.CancelledError("Cancelled while waiting for parent reply.")
                cancel_task = asyncio.create_task(cancel_event.wait())
            async with asyncio.timeout(timeout):
                if cancel_task is None:
                    return await future
                done, _ = await asyncio.wait({future, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
                if future in done:
                    return future.result()
                raise asyncio.CancelledError("Cancelled while waiting for parent reply.")
        finally:
            self._blocked_waiters.pop(agent_id, None)
            self._questions.pop(agent_id, None)
            self.acknowledge(question.message_id)
            ev.clear()
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

    def is_waiting_for_parent(self, agent_id: str) -> bool:
        ev = self._blocked_events.get(agent_id)
        return bool(ev is not None and ev.is_set())

    def get_blocked_event(self, agent_id: str) -> asyncio.Event:
        """Return the asyncio.Event set whenever `agent_id` is suspended waiting for a parent reply."""
        return self._blocked_events.setdefault(agent_id, asyncio.Event())

    def latest_blocked_message(self, agent_id: str) -> ChannelMessage | None:
        """Delivery of a notification does not answer a live question."""
        if (question := self._questions.get(agent_id)) and self._visible(question.branch_anchor):
            return question
        for msg in reversed(self._messages):
            if (
                msg.direction == "child_to_parent"
                and msg.agent_id == agent_id
                and msg.kind == "blocked"
                and not msg.acknowledged
                and self._visible(msg.branch_anchor)
            ):
                return msg
        return None

    def cancel_waiter(self, agent_id: str) -> None:
        waiter = self._blocked_waiters.get(agent_id)
        if waiter is not None and not waiter.done():
            waiter.cancel()
        ev = self._blocked_events.get(agent_id)
        if ev is not None:
            ev.clear()

    def pending_for_parent(
        self,
        *,
        agent_id: str | None = None,
        include_acknowledged: bool = False,
    ) -> list[ChannelMessage]:
        return [
            m
            for m in self._messages
            if m.direction == "child_to_parent"
            and (include_acknowledged or not m.acknowledged)
            and (agent_id is None or m.agent_id == agent_id)
            and self._visible(m.branch_anchor)
        ]

    def task_result(self, agent_id: str, task_id: str) -> ChannelMessage | None:
        msg = self._by_id.get(f"res_{task_id}")
        if msg and msg.kind == "result" and msg.agent_id == agent_id and msg.task_id == task_id:
            return msg
        return None

    def acknowledge_result(self, agent_id: str, task_id: str) -> None:
        if msg := self.task_result(agent_id, task_id):
            self.acknowledge(msg.message_id)

    def acknowledge(self, message_id: str) -> bool:
        existing = self._by_id.get(message_id)
        if existing is None or existing.acknowledged:
            return False
        updated = replace(existing, acknowledged=True)
        self._by_id[message_id] = updated
        for idx, item in enumerate(self._messages):
            if item.message_id == message_id:
                self._messages[idx] = updated
                break
        self._persist()
        return True


class ReportParentTool:
    """
    Runtime-bound tool exposed strictly to a single child subagent so it can send
    `finding`, `blocked`, or `result` reports ONLY to its owning parent session.
    """

    name = "report_parent"
    side_effect = "read_only"
    description = (
        "Report a finding, a blocking question awaiting parent reply, or a final result strictly to your bound parent agent. "
        "Recipient is fixed by the runtime; sibling or broadcast messaging is prohibited."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["finding", "blocked", "result"],
                "description": "Report type: 'finding' (non-blocking note), 'blocked' (pause and wait for parent reply), or 'result'.",
            },
            "content": {
                "type": "string",
                "description": "Concise structured report or blocking question for the parent agent.",
            },
            "message_id": {
                "type": "string",
                "description": "Optional idempotency message ID for deduplication.",
            },
        },
        "required": ["kind", "content"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        channel: ParentChildChannel,
        agent_id: str,
        *,
        blocked_timeout_sec: float | None = None,
        on_state_change: Callable[[Any], None] | None = None,
    ) -> None:
        self._channel = channel
        self._agent_id = agent_id
        self._blocked_timeout_sec = blocked_timeout_sec
        self._on_state_change = on_state_change

    def set_state_callback(self, callback: Callable[[Any], None] | None) -> None:
        self._on_state_change = callback

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        if "recipient" in args or "target" in args or "to" in args:
            return AgentToolResult.text(
                "Permission denied: recipient is bound by the runtime; sibling or custom recipients are forbidden.",
                is_error=True,
                details={"blocked": True, "security_violation": "forged_recipient"},
            )
        kind = str(args.get("kind", "")).strip()
        content = str(args.get("content", "")).strip()
        message_id = str(args["message_id"]).strip() if args.get("message_id") else None
        if kind not in _VALID_CHILD_KINDS or not content:
            return AgentToolResult.text(
                "Expected valid 'kind' (finding|blocked|result) and non-empty 'content'.",
                is_error=True,
            )
        if kind == "blocked" and self._channel.is_waiting_for_parent(self._agent_id):
            return AgentToolResult.text(
                "A blocking question is already pending. Ask the next one after the reply.",
                is_error=True,
                details={"pending_question": True},
            )
        try:
            msg = self._channel.send_from_child(
                agent_id=self._agent_id,
                kind=kind,
                content=content,
                message_id=message_id,
            )
        except (PermissionError, ValueError, RuntimeError) as exc:
            return AgentToolResult.text(str(exc), is_error=True, details={"blocked": True})

        if kind == "blocked":
            if msg.acknowledged:
                return AgentToolResult.text("Question already handled.", details={"message_id": msg.message_id})
            self._channel.update_binding(self._agent_id, state="waiting_parent", progress=True)
            if self._on_state_change is not None:
                self._on_state_change("waiting_parent")
            try:
                reply = await self._channel.wait_for_parent_reply(
                    self._agent_id,
                    question=msg,
                    cancel_event=cancel_event,
                    timeout=self._blocked_timeout_sec,
                )
            except TimeoutError:
                self._channel.update_binding(
                    self._agent_id, state="timed_out", error="Timed out waiting for parent reply."
                )
                return AgentToolResult.text(
                    "Timed out waiting for parent reply.",
                    is_error=True,
                    details={"message_id": msg.message_id, "timed_out": True},
                )
            except asyncio.CancelledError:
                self._channel.update_binding(self._agent_id, state="cancelled")
                raise
            finally:
                if self._on_state_change is not None:
                    self._on_state_change("running")
            self._channel.update_binding(self._agent_id, state="running", progress=True)
            return AgentToolResult.text(
                f"Parent reply: {reply}",
                details={"message_id": msg.message_id, "parent_reply": reply},
            )

        self._channel.update_binding(self._agent_id, progress=True)
        return AgentToolResult.text(
            f"Reported {kind} to parent (message_id={msg.message_id}).",
            details={"message_id": msg.message_id, "kind": kind},
        )
