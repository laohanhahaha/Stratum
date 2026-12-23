"""Loopback-only React host for the coding profile (install the web extra)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import subprocess
import uuid
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn
from anyio import CancelScope
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from stratum.agent.assembly import build_coding_agent
from stratum.agent.runtime import AgentSession
from stratum.agent.types import (
    AgentEndEvent,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from stratum.ai.types import (
    AssistantMessage,
    ErrorEvent,
    TextDeltaEvent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.application import AgentFactory, resolve_capabilities
from stratum.experts import ExpertSessionController, parse_explicit_expert_command
from stratum.policy import ApprovalRequest, WorkspacePolicyGuard
from stratum.resources import ResourcePolicy
from stratum.session.entries import MessageEntry
from stratum.session.store import SessionManager
from stratum.tools import PlanTracker
from stratum.web_projects import Projects, directory, scope_for
from stratum.web_providers import Providers, credential
from stratum.web_workspace import (
    Preferences,
    Workspace,
    WorkspaceError,
    stats,
)

SESSION_ID = re.compile(r"(?:web|cli)-[a-f0-9]{12}")


def workspace_info(root: Path) -> dict[str, Any]:
    branch = ""
    with suppress(OSError, subprocess.SubprocessError):
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=root,
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    return dict(
        workspace=root.name or str(root),
        branch=branch,
        models=Providers().catalog(),
        defaults=Preferences().model_dump(),
        scope=scope_for(root),
        path=str(root),
    )


def files(root: Path, folder: str) -> list[dict[str, Any]]:
    path = directory(root, folder)
    guard = WorkspacePolicyGuard(root)
    rows = []
    for child in path.iterdir():
        if child.name.startswith(".") or child.name in {"node_modules", "__pycache__", "dist"}:
            continue
        if (
            child.is_symlink()
            or child.is_junction()
            or guard.evaluate(ToolCallContent("list", "read", {"path": str(child)})).decision
            != "allow"
        ):
            continue
        rows.append(
            dict(name=child.name, folder=child.is_dir(), path=child.relative_to(root).as_posix())
        )
    return sorted(rows, key=lambda row: (not row["folder"], row["name"].casefold()))


def session_path(root: Path, sid: str) -> Path:
    if not isinstance(sid, str) or not SESSION_ID.fullmatch(sid):
        raise ValueError("Invalid session")
    path = root / ".stratum" / "sessions" / f"{sid}.jsonl"
    if path.resolve() != path:
        raise ValueError("Invalid session path")
    return path


def load(root: Path, sid: str) -> SessionManager:
    session = SessionManager.open(session_path(root, sid))
    if Path(session.header.cwd).resolve() != root:
        raise ValueError("Session workspace mismatch")
    return session


def recent(root: Path) -> list[dict[str, str]]:
    rows = []
    paths = (root / ".stratum" / "sessions").glob("*.jsonl")
    for path in sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        with suppress(ValueError, OSError, KeyError):
            # The first prompt is enough for a title. Avoid replaying all tool
            # results from every session on each sidebar refresh.
            title = ""
            with session_path(root, path.stem).open(encoding="utf8") as stream:
                header = json.loads(stream.readline())
                if Path(header["cwd"]).resolve() != root:
                    continue
                for line in stream:
                    msg = json.loads(line).get("message", {})
                    if msg.get("role") == "user":
                        content = msg.get("content")
                        title = content if isinstance(content, str) else "多媒体会话"
                        break
            if title:
                rows.append(dict(id=path.stem, title=title.strip().split("\n")[0][:100]))
    return rows


def history(session: SessionManager) -> list[dict[str, Any]]:
    rows = []
    for entry in session.get_branch():
        if not isinstance(entry, MessageEntry):
            continue
        msg = entry.visible_message
        if isinstance(msg, UserMessage):
            rows.append(dict(role="user", text=msg.text))
        elif isinstance(msg, AssistantMessage):
            if msg.text:
                rows.append(dict(role="assistant", text=msg.text))
            if msg.error_message:
                rows.append(dict(role="error", text=msg.error_message))
        elif isinstance(msg, ToolResultMessage):
            rows.append(
                dict(role="tool", name=msg.tool_name, failed=msg.is_error, text=msg.text[:8000])
            )
    return rows


class Client:
    def __init__(
        self,
        ws: WebSocket,
        root: Path,
        lock: asyncio.Lock,
        projects: Projects,
        *,
        expert_dirs: tuple[Path, ...] = (),
        resource_sources: tuple[Path, ...] = (),
        resource_policy: ResourcePolicy | None = None,
        user_home: Path | None = None,
        allow_external_mcp: bool = False,
    ):
        self.projects = projects
        self.ws, self.root, self.lock = ws, root, lock
        self.agent: AgentSession | None = None
        self.sid = ""
        self.active_expert_id: str | None = None
        self.expert_controller: ExpertSessionController | None = None
        self.workspace = Workspace(
            root,
            user_home=user_home,
            expert_dirs=expert_dirs,
            resource_sources=resource_sources,
            resource_policy=resource_policy,
            allow_external_mcp=allow_external_mcp,
        )
        self.allow_external_mcp = self.workspace.allow_external_mcp
        self._deferred_mcp_names: set[str] = set()
        self.preferences = Preferences()
        self.providers = Providers()
        self.tracker = PlanTracker()
        self.cancel = asyncio.Event()
        self.approvals: dict[str, asyncio.Future[bool]] = {}
        self.task: asyncio.Task[None] | None = None

    def _active_expert_summary(self) -> dict[str, Any] | None:
        if not self.active_expert_id:
            return None
        payload = self.workspace.list_experts_payload(self.active_expert_id)
        return payload.get("active_expert")

    async def approve(self, req: ApprovalRequest) -> bool:
        if self.cancel.is_set():
            return False
        key = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.approvals[key] = future
        try:
            await self.ws.send_json(
                dict(
                    type="approval",
                    id=key,
                    name=req.tool_name,
                    args=req.arguments,
                    reason=req.reason,
                )
            )
            return await future
        finally:
            self.approvals.pop(key, None)

    def stop(self) -> None:
        self.cancel.set()
        for future in self.approvals.values():
            if not future.done():
                future.set_result(False)

    async def _refresh_mcp_bindings(self) -> None:
        # Coding sessions resolve both static and deferred MCP tools from the eager pool.
        if not self.allow_external_mcp or self.agent is None or self.expert_controller is None:
            return
        resources = self.workspace.resources
        await resources.refresh_external_mcp()
        tools, conflicts = resources.get_mcp_tools(
            include_builtin_rag=self.preferences.rag, rag_read_only_only=True,
        )
        caps = resolve_capabilities(
            tools, loading=self.preferences.mcp_loading, pinned=self.preferences.mcp_pin, conflicts=conflicts,
        )
        registry = self.expert_controller.capability_registry
        if registry is not None:
            for name in self._deferred_mcp_names:
                registry.unregister(name)
            for tool in caps.deferred_mcp_tools:
                registry.register_tool(tool, owner="mcp", metadata=caps.metadata.get(tool.name))
        self._deferred_mcp_names = {tool.name for tool in caps.deferred_mcp_tools}
        self.agent.replace_tools_for_owner("mcp", caps.static_mcp_tools)
        self.agent.refresh_context()

    async def workspace_action(self, data: dict[str, Any]) -> None:
        response: dict[str, Any] = {"type": "response", "id": data.get("id")}
        try:
            op = data["op"]
            if op == "projects":
                response["value"] = self.projects.items()
            elif op == "directories":
                entries = await asyncio.to_thread(files, self.root, data["folder"])
                response["value"] = [item for item in entries if item["folder"]]
            elif op == "project":
                if self.task and not self.task.done():
                    raise WorkspaceError("请先停止任务或等待任务结束。")
                if "scope" in data:
                    scope = scope_for(self.projects.lookup(data["scope"]))
                else:
                    scope = await self.projects.choose(self.root, data.get("folder"))
                response["value"] = {"scope": scope}
            elif (
                op in {"providers", "probe", "discover", "credential"}
                and self.task
                and not self.task.done()
            ):
                raise WorkspaceError("请等待当前任务完成。")
            elif op == "providers":
                old = self.agent.model if self.agent else None
                response["value"] = self.providers.replace(
                    data["profiles"], key_for=data.get("keyFor"), value=data.pop("value", "")
                )
                if (
                    self.agent
                    and old
                    and (
                        self.providers.models.get(old.key) != old
                        or self.providers.key(old) != self.agent.api_key
                    )
                ):
                    await self.agent.aclose()
                    self.agent = None
                    self.expert_controller = None
            elif op == "probe":
                response["value"] = await self.providers.probe(data["model"])
            elif op == "discover":
                response["value"] = await self.providers.discover(
                    data["profile"], data.pop("value", "")
                )
            elif op == "credential":
                provider = self.providers.models[data["model"]].provider
                value = credential(data.pop("value"))
                if (
                    provider in self.providers.profiles
                    and self.providers.profiles[provider].anonymous
                ):
                    raise WorkspaceError("该服务已选择本机免密。")
                if self.agent and self.agent.model.provider == provider:
                    await self.agent.aclose()
                    self.agent = None
                    self.expert_controller = None
                if value:
                    self.providers.credentials[provider] = value
                else:
                    self.providers.credentials.pop(provider, None)
                response["value"] = {"temporary": bool(value)}
            elif op in {"experts_list", "expert_detail", "resources_list"}:
                response["value"] = await asyncio.to_thread(
                    self.workspace.expert_action,
                    op,
                    data,
                    active_id=self.active_expert_id,
                )
            elif op in {"expert_activate", "expert_exit"}:
                if self.task and not self.task.done():
                    raise WorkspaceError("请等待当前任务完成后再切换专家。")
                if self.lock.locked():
                    raise WorkspaceError("请等待当前任务完成。")
                async with self.lock:
                    if op == "expert_exit":
                        if self.expert_controller is not None:
                            res = self.expert_controller.exit_expert()
                            self.active_expert_id = None
                            response["value"] = {
                                **res.to_dict(),
                                **self.workspace.list_experts_payload(None),
                            }
                        else:
                            if self.sid:
                                session = load(self.root, self.sid)
                                session.append_extension("expert", {"action": "exit", "expert_id": None})
                            self.active_expert_id = None
                            response["value"] = {
                                "ok": True,
                                "active_expert": None,
                                "message": "已退出专家模式。回到通用助手。",
                                **self.workspace.list_experts_payload(None),
                            }
                    else:
                        ref = str(data.get("expert_id", "")).strip()
                        if not ref:
                            raise WorkspaceError("请指定要召唤的专家。")
                        if self.expert_controller is not None:
                            res = self.expert_controller.activate(ref)
                            if res.ok and res.active_expert is not None:
                                self.active_expert_id = res.active_expert.id
                            response["value"] = {
                                **res.to_dict(),
                                **self.workspace.list_experts_payload(self.active_expert_id),
                            }
                            if res.plan is not None:
                                manifest = self.workspace.expert_manager.get(res.plan.consumer_id.removeprefix("expert:"))
                                if manifest:
                                    response["value"]["plan_id"] = self.workspace.remember_preview(manifest, res.plan)
                        else:
                            self.workspace.expert_manager.refresh()
                            manifest, ambiguous = self.workspace.expert_manager.resolve_explicit_ref(ref)
                            if ambiguous:
                                response["value"] = {
                                    "ok": False,
                                    "active_expert": self._active_expert_summary(),
                                    "message": "存在同名专家。请通过专家 ID 明确选择。",
                                    "disambiguation_choices": [m.id for m in ambiguous],
                                    **self.workspace.list_experts_payload(self.active_expert_id),
                                }
                            elif manifest is None:
                                raise WorkspaceError(f"未找到专家 '{ref}'。")
                            else:
                                report = self.workspace.resource_manager.check_dependencies(
                                    manifest.dependencies,
                                    consumer_id=manifest.consumer_id,
                                )
                                if not report.can_activate:
                                    plan = self.workspace.resource_manager.plan_install(
                                        manifest.dependencies,
                                        consumer_id=manifest.consumer_id,
                                    )
                                    response["value"] = {
                                        "ok": False,
                                        "active_expert": self._active_expert_summary(),
                                        "report": report.to_dict(),
                                        "plan": plan.to_dict(),
                                        "plan_id": self.workspace.remember_preview(manifest, plan),
                                        "message": f"无法召唤「{manifest.name}」。" + " ".join(
                                            item.detail for item in report.blocking_issues
                                        ),
                                        **self.workspace.list_experts_payload(self.active_expert_id),
                                    }
                                else:
                                    self.active_expert_id = manifest.id
                                    self.workspace.resource_manager.register_consumer(
                                        manifest.consumer_id, manifest.dependencies
                                    )
                                    if self.sid:
                                        session = load(self.root, self.sid)
                                        session.append_extension(
                                            "expert",
                                            {
                                                "action": "activate",
                                                "expert_id": manifest.id,
                                                "name": manifest.name,
                                                "version": manifest.version,
                                            },
                                        )
                                    response["value"] = {
                                        "ok": True,
                                        "active_expert": self._active_expert_summary(),
                                        "report": report.to_dict(),
                                        "warnings": [w.impact for w in report.warnings],
                                        "message": f"已召唤专家「{manifest.name}」。",
                                        **self.workspace.list_experts_payload(self.active_expert_id),
                                    }
            elif op in {
                "expert_install",
                "expert_create",
                "expert_import",
                "expert_export",
                "expert_uninstall",
                "resource_prune",
            }:
                if data.get("plan") is not False:
                    raise WorkspaceError("请先切换到构建模式。")
                if self.lock.locked():
                    raise WorkspaceError("请等待当前任务完成。")
                async with self.lock:
                    val = await asyncio.to_thread(
                        self.workspace.expert_action,
                        op,
                        data,
                        active_id=self.active_expert_id,
                    )
                    if op in {"expert_install", "resource_prune"}:
                        result = val.get("result", {})
                        changed = [*result.get("installed", ()), *result.get("updated", ()), *val.get("removed", ())]
                        if self.allow_external_mcp and any(key.startswith("mcp:") for key in changed):
                            await self._refresh_mcp_bindings()
                        if self.expert_controller is not None and changed:
                            self.expert_controller.refresh_runtime_capabilities()
                    if (
                        op == "expert_uninstall"
                        and self.active_expert_id == str(data.get("expert_id", "")).strip()
                    ):
                        if self.expert_controller is not None:
                            self.expert_controller.exit_expert()
                        self.active_expert_id = None
                    response["value"] = val
            elif op in {"save", "accept", "reject", "forget", "index", "delete"}:
                if data.get("plan") is not False:
                    raise WorkspaceError("请先切换到构建模式。")
                if self.lock.locked():
                    raise WorkspaceError("请等待当前任务完成。")
                async with self.lock:
                    response["value"] = await self.workspace.action(op, data)
            else:
                response["value"] = await self.workspace.action(op, data)
        except WorkspaceError as exc:
            response["error"] = str(exc)
        except Exception:
            logging.exception("Workspace operation failed")
            response["error"] = "操作失败。请刷新后重试或检查服务端日志。"
        await self.ws.send_json(response)

    async def ask(self, data: dict[str, Any]) -> None:
        send = self.ws.send_json
        summary: dict[str, Any] = {}
        try:
            async with self.lock:
                key, text, plan = data["model"], data["text"], data["plan"]
                if (
                    not isinstance(plan, bool)
                    or not isinstance(text, str)
                    or not 0 < len(text.strip()) <= 64000
                ):
                    raise ValueError("Invalid prompt")
                # Explicit leading `@expert` mention at user input boundary (never from model/tool output).
                if text.strip().startswith("@"):
                    self.workspace.expert_manager.refresh()
                    mention = parse_explicit_expert_command(text, self.workspace.expert_manager)
                    if mention is not None:
                        if mention.ambiguous:
                            ids = ", ".join(m.id for m in mention.ambiguous)
                            raise WorkspaceError(f"存在多个同名专家。请改用明确 ID (@{ids})。")
                        if mention.expert is not None:
                            report = self.workspace.resource_manager.check_dependencies(
                                mention.expert.dependencies,
                                consumer_id=mention.expert.consumer_id,
                            )
                            if not report.can_activate:
                                raise WorkspaceError(
                                    f"无法召唤「{mention.expert.name}」。请在专家广场查看必需依赖。"
                                    + " ".join(item.detail for item in report.blocking_issues)
                                )
                            self.active_expert_id = mention.expert.id
                            if mention.remaining_prompt:
                                text = mention.remaining_prompt
                options = Preferences.model_validate(data.get("options", {}))
                spec = self.providers.models.get(key)
                if spec is None:
                    raise WorkspaceError("所选模型不可用。请在模型服务中重新选择。")
                api_key = self.providers.key(spec)
                if options.thinking != "off" and not spec.supports_reasoning:
                    raise WorkspaceError("当前模型不支持推理强度设置。")
                if options.context and options.context > spec.context_window:
                    raise WorkspaceError("上下文上限不能超过模型窗口。")
                sid = data.get("id") or ""
                if (
                    self.agent is None
                    or not sid
                    or self.sid != sid
                    or options != self.preferences
                    or self.agent.model.key != key
                ):
                    if self.agent:
                        await self.agent.aclose()
                        self.agent = None
                        self.expert_controller = None
                    if sid:
                        session = load(self.root, sid)
                        if self.active_expert_id is None:
                            self.active_expert_id = self.workspace.restorable_expert_id(session)
                    else:
                        sid = "web-" + uuid.uuid4().hex[:12]
                        path = session_path(self.root, sid)
                        session = SessionManager.create(str(self.root), path)
                    self.sid = sid
                    self.preferences = options
                    self.tracker = PlanTracker()
                    self.tracker.restore(session)
                    effective_options = options.to_agent_options(
                        plan_mode=plan, load_external_mcp=self.allow_external_mcp
                    )
                    if self.workspace.resource_manager.policy.is_disabled("plugin", "skills"):
                        effective_options = replace(effective_options, skills_enabled=False)
                    try:
                        built = await AgentFactory.build(
                            resources=self.workspace.resources,
                            model=spec,
                            session=session,
                            options=effective_options,
                            api_key=api_key,
                            approval_callback=self.approve,
                            plan_tracker=self.tracker,
                            strict_rag=True,
                            refresh_skills=bool(self.active_expert_id) or options.skills,
                            agent_builder=build_coding_agent,
                        )
                    except RuntimeError as exc:
                        raise WorkspaceError(
                            "Docker 沙箱不可用。请检查 Docker 服务或手动改用本地执行。"
                        ) from exc
                    except ValueError as exc:
                        if "Knowledge database" in str(exc):
                            raise WorkspaceError("知识库必须位于本项目内。") from exc
                        raise
                    self.workspace.semantic = built.semantic
                    self.agent = built.session
                    if isinstance(self.agent, AgentSession):
                        self._deferred_mcp_names = {t.name for t in built.capabilities.deferred_mcp_tools}
                        self.expert_controller = ExpertSessionController(
                            self.agent,
                            self.workspace.expert_manager,
                            self.workspace.resource_manager,
                            allow_runtime_skill_tools=not self.workspace.resource_manager.policy.is_disabled(
                                "plugin", "skills"
                            ),
                        )
                agent = self.agent
                if self.expert_controller is not None:
                    current_exp = self.expert_controller.active_expert
                    if self.active_expert_id and (
                        current_exp is None or current_exp.id != self.active_expert_id
                    ):
                        act = self.expert_controller.activate(self.active_expert_id)
                        if not act.ok:
                            self.active_expert_id = current_exp.id if current_exp else None
                            raise WorkspaceError(act.message)
                    elif self.active_expert_id is None and current_exp is not None:
                        self.expert_controller.exit_expert()
                if agent.plan_mode != plan:
                    agent.set_plan_mode(plan)
                agent.session.save_settings(
                    model=key, plan_mode=plan, web_options=options.model_dump()
                )
                finished = None
                previous = agent.session.active_view().compaction
                start_msg: dict[str, Any] = dict(type="start", id=sid)
                active_summary = self._active_expert_summary()
                if active_summary is not None:
                    start_msg["expert"] = active_summary
                await send(start_msg)
                run = agent.session.run
                prompt = agent.resume if run and run.resumable else agent.prompt
                async for event in prompt(text, cancel_event=self.cancel):
                    if isinstance(event, AssistantStreamForwardEvent):
                        inner = event.event
                        if isinstance(inner, TextDeltaEvent):
                            await send(dict(type="delta", text=inner.delta))
                        elif isinstance(inner, ErrorEvent) and not self.cancel.is_set():
                            await send(
                                dict(
                                    type="error", text=inner.message.error_message or "模型调用失败"
                                )
                            )
                    elif isinstance(event, ToolExecutionStartEvent):
                        await send(
                            dict(
                                type="tool",
                                id=event.tool_call.id,
                                name=event.tool_call.name,
                                args=event.tool_call.arguments,
                            )
                        )
                    elif isinstance(event, ToolExecutionEndEvent):
                        result = "\n".join(block.text for block in event.result.content)
                        await send(
                            dict(
                                type="result",
                                id=event.tool_call.id,
                                failed=event.result.is_error,
                                text=result[:8000],
                                plan=self.tracker.to_dict()
                                if event.tool_call.name == "update_plan"
                                else None,
                            )
                        )
                    elif isinstance(event, BudgetExceededEvent):
                        await send(dict(type="error", text=event.detail))
                    elif isinstance(event, AgentEndEvent):
                        finished = event
                if (
                    options.memory != "off"
                    and finished
                    and not agent.plan_mode
                    and agent.session.run
                    and agent.session.run.status == "completed"
                    and not self.cancel.is_set()
                ):
                    try:
                        memory = self.workspace.notes()
                        memory.suggest(finished.messages)
                        if semantic := self.workspace.semantic:
                            semantic.observe(finished.messages)
                            await semantic.flush(
                                agent, force=agent.session.active_view().compaction is not previous
                            )
                        summary["pending"] = len(memory.pending())
                    except Exception:
                        logging.exception("Suggestion extraction failed")
                        await send(dict(type="warning", text="任务已完成。记忆提取失败。"))
                summary["stats"] = stats(agent.session, self.tracker, agent)
        except ValidationError:
            await send(dict(type="error", text="运行配置无效。请在设置中恢复默认值。"))
        except WorkspaceError as exc:
            await send(dict(type="error", text=str(exc)))
        except WebSocketDisconnect:
            self.stop()
        except OSError:
            if self.cancel.is_set():
                return
            logging.exception("Workspace IO error")
            await send(dict(type="error", text="连接或文件操作失败。请检查服务端日志。"))
        except Exception:
            logging.exception("Agent request failed")
            await send(dict(type="error", text="本轮执行失败。请检查服务端日志或新建会话。"))
        finally:
            with suppress(WebSocketDisconnect, RuntimeError, OSError):
                await send(dict(type="done", stopped=self.cancel.is_set(), **summary))

    async def listen(self) -> None:
        send = self.ws.send_json
        await send(dict(type="hello", **await asyncio.to_thread(workspace_info, self.root)))
        try:
            while True:
                data = await self.ws.receive_json()
                action = data.get("type")
                try:
                    if action == "workspace":
                        await self.workspace_action(data)
                    elif action == "list":
                        await send(
                            dict(type="list", items=await asyncio.to_thread(recent, self.root))
                        )
                    elif action == "files":
                        rows = await asyncio.to_thread(files, self.root, data["folder"])
                        await send(dict(type="files", items=rows, folder=data["folder"]))
                    elif action == "new":
                        if self.task and not self.task.done():
                            await send(dict(type="warning", text="请等待当前任务完成。"))
                            continue
                        if self.agent:
                            await self.agent.aclose()
                            self.agent = None
                            self.expert_controller = None
                        self.sid = ""
                        self.active_expert_id = None
                    elif action == "open":
                        if self.task and not self.task.done():
                            await send(dict(type="warning", text="请等待当前任务完成。"))
                            continue
                        if self.agent:
                            await self.agent.aclose()
                            self.agent = None
                            self.expert_controller = None
                        session = await asyncio.to_thread(load, self.root, data["id"])
                        self.sid = data["id"]
                        self.active_expert_id = self.workspace.restorable_expert_id(session)
                        self.tracker = PlanTracker()
                        self.tracker.restore(session)
                        await send(
                            dict(
                                type="history",
                                id=data["id"],
                                items=history(session),
                                stats=stats(session, self.tracker),
                                model=session.settings.get("model"),
                                expert=self._active_expert_summary(),
                            )
                        )
                    elif action == "ask":
                        if self.lock.locked() or (self.task and not self.task.done()):
                            await send(dict(type="error", text="工作区正在执行任务。请稍后重试。"))
                            await send(dict(type="done", stopped=False))
                        else:
                            self.cancel = asyncio.Event()
                            self.task = asyncio.create_task(self.ask(data))
                    elif action == "stop":
                        self.stop()
                    elif action == "decide":
                        future = self.approvals.get(data["id"])
                        if future and not future.done():
                            future.set_result(data.get("allow") is True)
                except (ValueError, KeyError, OSError):
                    await send(dict(type="warning", text="无法读取此会话或目录。"))
        finally:
            self.stop()
            # ASGI servers can cancel the connection scope as soon as the browser leaves.
            with CancelScope(shield=True):
                self.providers.credentials.clear()
                if self.task:
                    await asyncio.gather(self.task, return_exceptions=True)
                try:
                    if self.agent:
                        await self.agent.aclose()
                finally:
                    await self.workspace.close()


def create_app(
    root: Path,
    port: int,
    dist: Path | None = None,
    *,
    workspaces: tuple[Path, ...] = (),
    expert_dirs: tuple[Path, ...] = (),
    resource_sources: tuple[Path, ...] = (),
    resource_policy: ResourcePolicy | None = None,
    user_home: Path | None = None,
    allow_external_mcp: bool = False,
) -> FastAPI:
    projects = Projects(root, workspaces)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()

    @app.websocket("/ws")
    async def connect(ws: WebSocket) -> None:
        host = ws.headers.get("host")
        if (
            host not in {f"127.0.0.1:{port}", f"localhost:{port}"}
            or ws.headers.get("origin") != f"http://{host}"
        ):
            await ws.close(code=1008)
            return
        await ws.accept()
        with suppress(WebSocketDisconnect):
            try:
                selected = projects.lookup(ws.query_params.get("project", ""))
            except WorkspaceError as exc:
                await ws.send_json(dict(type="unavailable", text=str(exc)))
                await ws.close(code=1008)
                return
            await Client(
                ws,
                selected,
                lock,
                projects,
                expert_dirs=expert_dirs,
                resource_sources=resource_sources,
                resource_policy=resource_policy,
                user_home=user_home,
                allow_external_mcp=allow_external_mcp,
            ).listen()

    if dist:
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Stratum coding workspace")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument(
        "--workspace",
        type=Path,
        action="append",
        default=[],
        help="Allow an additional trusted project folder (repeatable)",
    )
    parser.add_argument(
        "--expert-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional extra directory containing declarative expert packages (repeatable)",
    )
    parser.add_argument(
        "--resource-source",
        type=Path,
        action="append",
        default=[],
        help="Optional trusted local resource catalog directory (repeatable)",
    )
    parser.add_argument(
        "--allow-external-mcp",
        action="store_true",
        default=False,
        help="Explicitly allow connecting configured external MCP servers in Web sessions (default: off)",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--dist", type=Path, default=Path(__file__).resolve().parents[2] / "web" / "dist"
    )
    args = parser.parse_args()
    if any(not p.is_dir() for p in args.workspace):
        parser.error("Each --workspace must be a directory")
    if not args.cwd.is_dir() or not (args.dist / "index.html").is_file():
        parser.error("Check --cwd and build the frontend with npm --prefix web run build")
    uvicorn.run(
        create_app(
            args.cwd,
            args.port,
            args.dist,
            workspaces=tuple(args.workspace),
            expert_dirs=tuple(args.expert_dir),
            resource_sources=tuple(args.resource_source),
            allow_external_mcp=bool(args.allow_external_mcp),
        ),
        host="127.0.0.1",
        port=args.port,
        ws="wsproto",
    )


if __name__ == "__main__":
    main()
