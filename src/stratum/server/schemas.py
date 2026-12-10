"""Pydantic API schemas and JSON serializers for the stratum Web Workbench."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, Field

from stratum.agent import AgentSession, SubagentOrchestrator
from stratum.ai import AssistantMessage, LLMMessage, ToolResultMessage, UserMessage
from stratum.policy import SandboxBackend, SandboxMode
from stratum.session import (
    BranchSummaryEntry,
    CompactionEntry,
    EpochCollapseEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionTreeNode,
)


class CreateSessionRequest(BaseModel):
    model: str = "faux/demo-coder"
    api: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    inject_repo_map: bool = True
    thinking_level: str = "off"
    sandbox_mode: SandboxMode = "local"
    plan_mode: bool = False


class SetModeRequest(BaseModel):
    mode: str = Field(pattern="^(plan|build)$")


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: str | None = None
    api_key: str | None = None


class ApproveRequest(BaseModel):
    approval_id: str
    approved: bool


class CompactRequest(BaseModel):
    instructions: str | None = None


class SwitchBranchRequest(BaseModel):
    target_id: str
    summarize: bool = True


class RollbackRequest(BaseModel):
    target_id: str | None = None


class IndexDocsRequest(BaseModel):
    path: str = "."


class ConnectMCPRequest(BaseModel):
    name: str = Field(min_length=1)
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    use_demo: bool = False


class CallMCPToolRequest(BaseModel):
    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


def serialize_message(msg: LLMMessage) -> dict[str, Any]:
    if isinstance(msg, UserMessage):
        return {
            "role": "user",
            "text": msg.text,
            "timestamp": msg.timestamp,
        }
    if isinstance(msg, AssistantMessage):
        return {
            "role": "assistant",
            "text": msg.text,
            "thinking": msg.thinking,
            "tool_calls": [tc.to_dict() for tc in msg.tool_calls],
            "provider": msg.provider,
            "model": msg.model,
            "stop_reason": msg.stop_reason,
            "error_message": msg.error_message,
            "usage": msg.usage.to_dict(),
            "timestamp": msg.timestamp,
        }
    if isinstance(msg, ToolResultMessage):
        return {
            "role": "tool_result",
            "tool_call_id": msg.tool_call_id,
            "tool_name": msg.tool_name,
            "text": msg.text,
            "is_error": msg.is_error,
            "details": msg.details,
            "timestamp": msg.timestamp,
        }
    return {}


def _entry_preview(node: SessionTreeNode) -> str:
    e = node.entry
    if isinstance(e, MessageEntry):
        msg = e.message
        if isinstance(msg, UserMessage):
            return f"user: {msg.text[:72]}"
        if isinstance(msg, AssistantMessage):
            if msg.tool_calls:
                names = ", ".join(tc.name for tc in msg.tool_calls)
                return f"assistant -> [{names}]"
            return f"assistant: {msg.text[:72]}"
        if isinstance(msg, ToolResultMessage):
            status = "ERR" if msg.is_error else "OK"
            return f"tool({msg.tool_name}) {status}"
    if isinstance(e, CompactionEntry):
        return f"compaction (-{e.tokens_before} tok)"
    if isinstance(e, EpochCollapseEntry):
        return f"epoch #{e.epoch_id} (-{e.tokens_saved} tok, {len(e.collapsed)} items)"
    if isinstance(e, BranchSummaryEntry):
        return f"branch_summary from {e.from_id}"
    if isinstance(e, ModelChangeEntry):
        return f"model -> {e.provider}/{e.model_id}"
    return e.type


def serialize_tree_node(node: SessionTreeNode, *, leaf_id: str | None) -> dict[str, Any]:
    e = node.entry
    return {
        "id": e.id,
        "parent_id": e.parent_id,
        "type": e.type,
        "timestamp": e.timestamp,
        "preview": _entry_preview(node),
        "is_active_leaf": e.id == leaf_id,
        "children": [serialize_tree_node(child, leaf_id=leaf_id) for child in node.children],
    }


def serialize_session_state(
    session_id: str,
    agent: AgentSession,
    *,
    running: bool,
    orchestrator: SubagentOrchestrator | None = None,
    sandbox: SandboxBackend | None = None,
) -> dict[str, Any]:
    snap = agent.context_snapshot()
    cache_rep = agent.cache_report()
    usage = agent.cumulative_usage()
    checkpoints = (
        [
            {
                "anchor_entry_id": rec.anchor_entry_id,
                "rel_path": rec.rel_path,
                "existed_before": rec.existed_before,
                "before_sha256": rec.before_sha256,
            }
            for rec in agent.checkpoint_manager.records
        ]
        if agent.checkpoint_manager is not None
        else []
    )
    subagents = [rec.to_dict() for rec in orchestrator.records] if orchestrator is not None else []
    subagent_totals = (
        orchestrator.totals()
        if orchestrator is not None
        else {"runs": 0, "total_tokens": 0, "total_cost_usd": 0.0, "total_tool_calls": 0}
    )
    return {
        "id": session_id,
        "cwd": agent.session.header.cwd,
        "model": agent.model.key,
        "api": agent.model.api,
        "inject_repo_map": agent.inject_repo_map,
        "leaf_id": agent.session.leaf_id,
        "running": running,
        "messages": [serialize_message(m) for m in agent.active_messages],
        "tree": [serialize_tree_node(n, leaf_id=agent.session.leaf_id) for n in agent.session.get_tree()],
        "context": asdict(snap),
        "cache": {
            "total_turns": cache_rep.total_turns,
            "total_prompt_tokens": cache_rep.total_prompt_tokens,
            "total_cache_read_tokens": cache_rep.total_cache_read_tokens,
            "total_cache_write_tokens": cache_rep.total_cache_write_tokens,
            "overall_hit_rate": cache_rep.overall_hit_rate,
            "missed_tokens": cache_rep.missed_tokens,
            "missed_cost_usd": cache_rep.missed_cost_usd,
            "miss_count": cache_rep.miss_count,
            "compaction_resets": cache_rep.compaction_resets,
            "epoch_resets": cache_rep.epoch_resets,
            "by_reason": dict(cache_rep.by_reason),
        },
        "usage": usage.to_dict(),
        "checkpoints": checkpoints,
        "subagents": subagents,
        "subagent_totals": subagent_totals,
        "sandbox": {
            "backend": sandbox.name if sandbox is not None else "local",
            "isolated": sandbox.isolated if sandbox is not None else False,
        },
        "plan_mode": agent.plan_mode,
        "plan": (
            agent.plan_tracker.to_dict()
            if agent.plan_tracker is not None
            else {"goal": "", "approved": False, "done_count": 0, "total_count": 0, "steps": []}
        ),
    }
