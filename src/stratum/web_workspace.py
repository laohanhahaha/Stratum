"""Typed run preferences and workspace operations shared by WebSocket requests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratum.agent.runtime import AgentSession
from stratum.agent.types import AgentTool, ToolExecutionMode
from stratum.ai.types import AssistantMessage, ThinkingLevel, ToolCallContent, Usage
from stratum.application import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MCP_LOADING,
    AgentOptions,
    MCPLoadingMode,
    RagOptions,
    WorkspaceResources,
)
from stratum.experts import (
    EXPERT_EXTENSION_NAMESPACE,
    ExpertManager,
    ExpertManifest,
    ExpertValidationError,
)
from stratum.memory import ProjectMemory
from stratum.memory_semantic import SemanticBatch
from stratum.policy import WorkspacePolicyGuard
from stratum.resources import (
    ApplyResult,
    DependencySpec,
    InstallPlan,
    LocalDirectorySource,
    ResourceManager,
    ResourcePolicy,
)
from stratum.session.entries import (
    BranchSummaryEntry,
    CompactionEntry,
    ExtensionEntry,
    MessageEntry,
)
from stratum.session.store import SessionManager
from stratum.tools import PlanTracker


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    thinking: ThinkingLevel = "off"
    compaction: Literal["session", "request", "sync"] = "session"
    context: int | None = Field(default=None, ge=16384, le=1048576)
    turns: int | None = Field(default=None, ge=1, le=500)
    execution: ToolExecutionMode = "sequential"
    sandbox: Literal["local", "docker"] = "local"
    repo_map: bool = False
    diagnostics: bool = True
    recall: bool = True
    multi_agent: bool = True
    skills: bool = False
    memory: Literal["off", "rules", "semantic"] = "off"
    rag: bool = False
    mcp_loading: MCPLoadingMode = DEFAULT_MCP_LOADING
    mcp_pin: list[str] = Field(default_factory=list)
    max_retries: int | None = Field(default=DEFAULT_MAX_RETRIES, ge=0, le=10)

    @model_validator(mode="after")
    def _validate_mcp_pin(self) -> Preferences:
        if self.mcp_pin and self.mcp_loading != "deferred":
            raise ValueError("Use mcp_loading='deferred' with mcp_pin.")
        return self

    def to_agent_options(
        self, *, plan_mode: bool, load_external_mcp: bool = True
    ) -> AgentOptions:
        return AgentOptions(
            thinking_level=self.thinking,
            compaction_policy=self.compaction,
            max_context_tokens=self.context,
            max_turns=self.turns,
            tool_execution_mode=self.execution,
            sandbox_mode=self.sandbox,
            plan_mode=plan_mode,
            inject_repo_map=self.repo_map,
            enable_diagnostics=self.diagnostics,
            enable_session_recall=self.recall,
            enable_multi_agent=self.multi_agent,
            skills_enabled=self.skills,
            memory_mode=self.memory,
            rag=RagOptions(enabled=self.rag, read_only_only=True),
            load_external_mcp=load_external_mcp,
            mcp_loading=self.mcp_loading,
            mcp_pin=frozenset(self.mcp_pin),
            max_retries=self.max_retries,
        )


class WorkspaceError(Exception):
    """An actionable error safe for display to the browser."""


def session_active_expert_id(session: SessionManager) -> str | None:
    """Read the active expert ID from the latest branch-local expert ExtensionEntry."""
    for entry in reversed(session.get_branch()):
        if isinstance(entry, ExtensionEntry) and entry.namespace == EXPERT_EXTENSION_NAMESPACE:
            if entry.data.get("action") == "activate" and entry.data.get("expert_id"):
                return str(entry.data["expert_id"])
            return None
    return None


def stats(
    session: SessionManager, tracker: PlanTracker, agent: AgentSession | None = None
) -> dict[str, Any]:
    data: dict[str, Any] = dict(
        plan=tracker.to_dict(), status=session.run.status if session.run else None
    )
    if agent is None:
        items = session.detached_usage
        for entry in session.get_branch():
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                items.append(entry.message.usage)
            elif isinstance(entry, (CompactionEntry, BranchSummaryEntry)) and entry.usage:
                items.append(entry.usage)
        data["usage"] = Usage.combine(items).to_dict()
    else:
        data["usage"] = agent.cumulative_usage(include_subagents=True).to_dict()
        context = agent.context_snapshot()
        cache = agent.cache_report()
        data["context"] = dict(
            estimated=context.estimated_tokens,
            window=context.context_window,
            threshold=context.compaction_threshold,
            compactions=context.compactions,
            tracked=context.tracked_files,
            modified=context.modified_files,
            repo_map=context.repo_map_injected,
            hit_rate=cache.overall_hit_rate if cache.total_prompt_tokens else None,
            turns=cache.total_turns,
        )
    return data


def workspace_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        not name
        or relative.anchor
        or any(p.startswith(".") or ":" in p or p.endswith((" ", ".")) for p in relative.parts)
    ):
        raise WorkspaceError("请选择项目内的普通文件。")
    path = root / relative
    decision = WorkspacePolicyGuard(root).evaluate(
        ToolCallContent("preview", "read", {"path": str(path)})
    )
    if path.resolve() != path or not path.is_file() or decision.decision != "allow":
        raise WorkspaceError("文件不存在或禁止访问。")
    return path


def preview(root: Path, name: str) -> dict[str, Any]:
    path = workspace_file(root, name)
    with path.open("rb") as stream:
        content = stream.read(65537)
    if b"\0" in content:
        raise WorkspaceError("二进制文件无法预览。")
    return dict(
        text=content[:65536].decode("utf-8-sig", errors="replace"), truncated=len(content) > 65536
    )


class Workspace:
    def __init__(
        self,
        root: Path,
        *,
        user_home: Path | None = None,
        expert_dirs: tuple[Path, ...] = (),
        resource_sources: tuple[Path, ...] = (),
        resource_policy: ResourcePolicy | None = None,
        allow_external_mcp: bool = False,
    ):
        self.root = root
        policy = resource_policy or ResourcePolicy()
        self.allow_external_mcp = allow_external_mcp and policy.allow_external_mcp
        self.resources = WorkspaceResources(
            root, user_home=user_home,
            allow_mcp_server=lambda name: self.allow_external_mcp and not policy.is_disabled("mcp", name),
        )
        self.semantic: SemanticBatch | None = None
        self._preview_ids: dict[str, str] = {}
        sources = [
            LocalDirectorySource(f"host-{idx}", path)
            for idx, path in enumerate(resource_sources)
        ]

        def _mcp_runtime_status(name: str) -> tuple[bool, str | None]:
            if not self.allow_external_mcp:
                return (
                    False,
                    f"External MCP server '{name}' is disabled by Web host default policy "
                    "(start stratum-web with --allow-external-mcp or use CLI).",
                )
            if name in self.resources.mcp.errors:
                return False, self.resources.mcp.errors[name]
            return True, None

        self.resource_manager = ResourceManager(
            root,
            user_home=user_home,
            sources=sources,
            policy=policy,
            runtime_mcp_status=_mcp_runtime_status,
        )
        self.expert_manager = ExpertManager(
            root,
            user_home=user_home,
            extra_dirs=expert_dirs,
        )
        self.resource_manager.set_consumer_resolver(self._installed_expert_consumers)

    def _installed_expert_consumers(self) -> dict[str, tuple[DependencySpec, ...]]:
        self.expert_manager.refresh()
        return {
            m.consumer_id: m.dependencies
            for m in self.expert_manager.list_experts()
            if m.source_scope in ("project", "user")
        }

    def notes(self) -> ProjectMemory:
        return self.resources.notes()

    async def close(self) -> None:
        await self.resources.aclose()

    async def ensure_rag(self) -> None:
        try:
            await self.resources.ensure_rag(RagOptions(enabled=True, read_only_only=True))
        except ValueError as exc:
            raise WorkspaceError("知识库必须位于本项目内。") from exc

    async def read_tools(self) -> list[AgentTool]:
        await self.ensure_rag()
        tools, _conflicts = self.resources.get_mcp_tools(
            include_builtin_rag=True,
            rag_read_only_only=True,
            include_external=False,
        )
        return tools

    def memory_action(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        memory = self.notes()
        if op != "notes":
            key = args["key"]
            if not isinstance(key, str) or not re.fullmatch(r"[\w.-]{1,64}", key):
                raise WorkspaceError("名称限 1-64 个字母、数字、汉字、下划线、点或短横线。")
            old = None
            if op in {"save", "forget"}:
                old = memory.get(key)
                if (old.version if old else None) != args.get("version"):
                    raise WorkspaceError("记忆已发生变化或同名记录已存在。请刷新后再操作。")
            if op == "save":
                text = args["text"]
                days = args.get("days")
                if not isinstance(text, str) or not 0 < len(text.strip()) <= 1000:
                    raise WorkspaceError("记忆内容应为 1-1000 个字符。")
                if days == "keep" and old:
                    memory.update(key, text.strip())
                elif days is None or (type(days) is int and 1 <= days <= 36500):
                    memory.save(key, text.strip(), ttl_seconds=days * 86400 if days else None)
                else:
                    raise WorkspaceError("无效的有效期。")
            elif op == "forget":
                memory.forget(key, sensitive=args.get("sensitive") is True)
            elif op == "accept":
                memory.accept(key)
            elif op == "reject":
                memory.reject(key)
            if self.semantic:
                self.semantic.clear()
        keys = memory.keys()
        return dict(
            notes=[asdict(n) for k in keys if (n := memory.get(k))],
            pending=[asdict(p.suggestion) for p in memory.pending()],
        )

    def restorable_expert_id(self, session: SessionManager) -> str | None:
        eid = session_active_expert_id(session)
        if not eid:
            return None
        self.expert_manager.refresh()
        manifest = self.expert_manager.get(eid)
        if manifest and self.resource_manager.check_dependencies(
            manifest.dependencies, consumer_id=manifest.consumer_id
        ).can_activate:
            return eid
        return None

    def _expert_card(self, manifest: ExpertManifest, active_id: str | None) -> dict[str, Any]:
        report = self.resource_manager.check_dependencies(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
        )
        if report.can_activate:
            dep_status = "partial" if report.warnings else "ready"
        elif any(i.status == "version_conflict" for i in report.blocking_issues):
            dep_status = "conflict"
        elif any(i.status == "disabled_by_policy" for i in report.blocking_issues):
            dep_status = "blocked"
        elif any(i.status in ("unconfigured", "auth_required", "unavailable") for i in report.blocking_issues):
            dep_status = "unconfigured"
        else:
            dep_status = "missing"
        return {
            **manifest.to_summary_dict(),
            "active": manifest.id == active_id and report.can_activate,
            "dependency_status": dep_status,
            "can_activate": report.can_activate,
            "blocking_count": len(report.blocking_issues),
            "warning_count": len(report.warnings),
            "report": report.to_dict(),
        }

    def list_experts_payload(self, active_id: str | None = None) -> dict[str, Any]:
        self.expert_manager.refresh()
        cards = [
            self._expert_card(manifest, active_id)
            for manifest in self.expert_manager.list_experts()
        ]
        active = next((c for c in cards if c["active"]), None)
        return {
            "experts": cards,
            "active_expert": active,
            "diagnostics": [
                {"path": str(d.path), "message": d.message} for d in self.expert_manager.diagnostics
            ],
        }

    @staticmethod
    def _plan_id(
        manifest: ExpertManifest, plan: InstallPlan, include_recommended: bool, include_optional: bool,
    ) -> str:
        preview = [manifest.to_summary_dict(), plan.to_dict(), include_recommended, include_optional]
        encoded = json.dumps(preview, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def remember_preview(
        self, manifest: ExpertManifest, plan: InstallPlan,
        include_recommended: bool = True, include_optional: bool = False,
    ) -> str:
        plan_id = self._plan_id(manifest, plan, include_recommended, include_optional)
        self._preview_ids[manifest.id] = plan_id
        return plan_id

    def expert_detail_payload(
        self,
        expert_id: str,
        active_id: str | None = None,
        *,
        include_recommended: bool = True,
        include_optional: bool = False,
    ) -> dict[str, Any]:
        self.expert_manager.refresh()
        manifest = self.expert_manager.get(expert_id)
        if manifest is None:
            raise WorkspaceError(f"未找到专家 '{expert_id}'。")
        report = self.resource_manager.check_dependencies(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
        )
        plan = self.resource_manager.plan_install(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
            include_recommended=include_recommended,
            include_optional=include_optional,
        )
        planned_keys = {item.key for item in plan.items}
        skipped_optional = [
            {
                "key": item.spec.key,
                "kind": item.spec.kind,
                "id": item.spec.id,
                "level": item.spec.level,
                "status": item.status,
                "feature": item.spec.feature,
                "impact": item.impact,
            }
            for item in report.items
            if item.spec.key not in planned_keys
        ]
        instructions = self.expert_manager.load_instructions(manifest.id)
        plan_id = self.remember_preview(manifest, plan, include_recommended, include_optional)
        return {
            "plan_id": plan_id,
            "expert": self._expert_card(manifest, active_id),
            "instructions": instructions,
            "report": report.to_dict(),
            "plan": plan.to_dict(),
            "include_recommended": include_recommended,
            "include_optional": include_optional,
            "skipped_optional": skipped_optional,
        }

    def resources_payload(self) -> dict[str, Any]:
        records = [rec.to_dict() for rec in self.resource_manager.list_resources()]
        return {
            "resources": records,
            "unreferenced_managed": self.resource_manager.unreferenced_managed_resources(),
        }

    def expert_action(
        self, op: str, args: dict[str, Any], *, active_id: str | None = None
    ) -> dict[str, Any]:
        try:
            if op == "experts_list":
                return self.list_experts_payload(active_id)
            if op == "expert_detail":
                eid = str(args.get("expert_id", "")).strip()
                if not eid:
                    raise WorkspaceError("请指定专家 ID。")
                return self.expert_detail_payload(
                    eid,
                    active_id,
                    include_recommended=bool(args.get("include_recommended", True)),
                    include_optional=bool(args.get("include_optional", False)),
                )
            if op == "resources_list":
                return self.resources_payload()
            if op == "expert_install":
                eid = str(args.get("expert_id", "")).strip()
                if args.get("confirmed") is not True:
                    raise WorkspaceError("请明确确认安装计划后再执行。")
                self.expert_manager.refresh()
                manifest = self.expert_manager.get(eid)
                if manifest is None:
                    raise WorkspaceError(f"未找到专家 '{eid}'。")
                inc_rec = bool(args.get("include_recommended", True))
                inc_opt = bool(args.get("include_optional", False))
                plan = self.resource_manager.plan_install(
                    manifest.dependencies,
                    consumer_id=manifest.consumer_id,
                    include_recommended=inc_rec,
                    include_optional=inc_opt,
                )
                # Older clients only send the selections. Bind those to the latest preview
                # on this connection, while preserving direct, explicitly confirmed installs.
                current = self._plan_id(manifest, plan, inc_rec, inc_opt)
                expected = args.get("plan_id", self._preview_ids.get(eid, current))
                changed = expected != current
                if changed:
                    result = ApplyResult(applied=False, error="安装计划已变化。请核对更新后的清单并重新确认。")
                else:
                    result = self.resource_manager.apply_plan(plan, confirmed=True)
                    self.resources.skills(refresh=True)
                return {
                    "plan_changed": changed,
                    "result": result.to_dict(),
                    "detail": self.expert_detail_payload(
                        eid,
                        active_id,
                        include_recommended=inc_rec,
                        include_optional=inc_opt,
                    ),
                    "experts": self.list_experts_payload(active_id)["experts"],
                    "resources": self.resources_payload(),
                }
            if op == "expert_create":
                raw_deps = args.get("dependencies") or []
                deps: list[DependencySpec] = []
                if isinstance(raw_deps, list):
                    for item in raw_deps:
                        if not isinstance(item, dict):
                            continue
                        deps.append(
                            DependencySpec(
                                kind=item["kind"],
                                id=str(item["id"]).strip(),
                                version=str(item["version"]).strip() if item.get("version") else None,
                                level=item.get("level", "required"),
                                feature=str(item["feature"]).strip() if item.get("feature") else None,
                            )
                        )
                raw_tags = args.get("tags") or []
                tags = tuple(str(t).strip() for t in raw_tags if str(t).strip()) if isinstance(raw_tags, list) else ()
                raw_deliv = args.get("deliverables") or []
                deliv = tuple(str(d).strip() for d in raw_deliv if str(d).strip()) if isinstance(raw_deliv, list) else ()
                created = self.expert_manager.create_expert(
                    expert_id=str(args.get("expert_id", "")).strip(),
                    name=str(args.get("name", "")).strip(),
                    description=str(args.get("description", "")).strip(),
                    instructions_md=str(args.get("instructions", "")).strip(),
                    version=str(args.get("version", "1.0.0")).strip() or "1.0.0",
                    tags=tags,
                    icon=str(args["icon"]).strip() if args.get("icon") else None,
                    deliverables=deliv,
                    dependencies=deps,
                    overwrite=bool(args.get("overwrite", False)),
                )
                return {
                    "created": self._expert_card(created, active_id),
                    **self.list_experts_payload(active_id),
                }
            if op == "expert_import":
                from stratum.web_projects import directory

                rel = str(args.get("path", "")).strip()
                if not rel:
                    raise WorkspaceError("请指定项目内的专家目录路径。")
                src_dir = directory(self.root, rel)
                imported = self.expert_manager.import_expert(
                    src_dir,
                    overwrite=bool(args.get("overwrite", False)),
                )
                return {
                    "imported": self._expert_card(imported, active_id),
                    **self.list_experts_payload(active_id),
                }
            if op == "expert_export":
                eid = str(args.get("expert_id", "")).strip()
                folder = str(args.get("folder", ".stratum/exports")).strip() or ".stratum/exports"
                rel_path = Path(folder)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    raise WorkspaceError("导出路径必须位于当前项目内。")
                dest_root = (self.root / rel_path).resolve()
                dest_root.relative_to(self.root.resolve())
                exported = self.expert_manager.export_expert(eid, dest_root)
                return {
                    "exported_path": exported.relative_to(self.root.resolve()).as_posix(),
                }
            if op == "expert_uninstall":
                eid = str(args.get("expert_id", "")).strip()
                unreferenced = self.expert_manager.uninstall_expert(eid, self.resource_manager)
                return {
                    "uninstalled": eid,
                    "unreferenced_managed": unreferenced,
                    **self.list_experts_payload(None if active_id == eid else active_id),
                    "resources": self.resources_payload(),
                }
            if op == "resource_prune":
                removed = self.resource_manager.prune_unreferenced()
                return {
                    "removed": removed,
                    **self.resources_payload(),
                }
        except WorkspaceError:
            raise
        except (ExpertValidationError, ValueError, KeyError, PermissionError, FileExistsError, FileNotFoundError) as exc:
            raise WorkspaceError(str(exc)) from exc
        raise WorkspaceError("未知专家或资源操作。")

    async def action(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        if op == "skills":
            registry = await asyncio.to_thread(self.resources.skills, refresh=True)
            return dict(
                skills=[
                    dict(name=s.name, description=s.description, scope=s.scope)
                    for s in registry.list_skills()
                ]
            )
        if op == "preview":
            return await asyncio.to_thread(preview, self.root, args["path"])
        if op in {"notes", "save", "accept", "reject", "forget"}:
            return self.memory_action(op, args)
        if op == "index":
            path = workspace_file(self.root, args["path"])
            if (
                path.suffix.lower() not in {".md", ".txt", ".pdf"}
                or path.stat().st_size > 20 * 1024 * 1024
            ):
                raise WorkspaceError("请选择不超过 20 MB 的 Markdown、TXT 或 PDF 文件。")
            params = {"path": path.relative_to(self.root).as_posix()}
        elif op == "delete":
            params = {"doc_path": args["path"]}
        elif op == "search":
            params = {"query": args["query"][:512]}
        elif op == "list":
            params = {}
        else:
            raise WorkspaceError("未知操作。")
        await self.ensure_rag()
        result = await self.resources.call_builtin_rag("docs_" + op, params)
        if result["is_error"]:
            raise WorkspaceError("知识库操作失败。请检查文档格式与本地 RAG 依赖。")
        return result["structured_content"]
