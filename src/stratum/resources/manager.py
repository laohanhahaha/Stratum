"""Centralized ResourceManager: inventory, dependency checks, install plans, transactional apply, and ref tracking."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from stratum.mcp.manager import MCPOrigin, load_mcp_configs_with_origin
from stratum.skills.loader import SkillMetadata, SkillRegistry

from .models import (
    ApplyResult,
    DependencyCheckItem,
    DependencyReport,
    DependencySpec,
    InstallPlan,
    InstallPlanItem,
    ResourceKind,
    ResourcePolicy,
    ResourceRecord,
    ResourceStatus,
)
from .security import (
    assert_no_secrets,
    compute_directory_sha256,
    confine_path,
    validate_package_directory,
)
from .semver import parse_semver, satisfies, satisfies_all, validate_constraint
from .sources import ResourceCandidate, ResourceSource

LOCK_SCHEMA_VERSION = 1

DEFAULT_BUILTIN_PLUGINS: dict[str, str] = {
    "filesystem": "0.1.0",
    "code_search": "0.1.0",
    "shell": "0.1.0",
    "plan": "0.1.0",
    "session_recall": "0.1.0",
    "skills": "0.1.0",
    "mcp": "0.1.0",
    "memory": "0.1.0",
    "multi_agent": "0.1.0",
    "workflow": "0.1.0",
    "repo_map": "0.1.0",
    "diagnostics": "0.1.0",
    "checkpoint": "0.1.0",
    "capability_discovery": "0.1.0",
    "coding_summary": "0.1.0",
}


class ResourceManager:
    """
    Host-level shared resource manager answering:
    - What skills, MCP servers, and plugins are installed and from which scope (project > user > builtin)
    - Whether versions, configuration, credentials, policy, and runtime health satisfy declared dependencies
    - Safe previewable install plans, atomic installation with rollback, consumer reference tracking,
      and explicit cleanup of unreferenced managed resources.

    Never moves user files silently, never stores secrets, and never executes arbitrary install scripts.
    """

    def __init__(
        self,
        cwd: Path,
        *,
        user_home: Path | None = None,
        sources: Sequence[ResourceSource] = (),
        policy: ResourcePolicy | None = None,
        env_checker: Callable[[str], bool] | None = None,
        runtime_mcp_status: Callable[[str], tuple[bool, str | None]] | None = None,
        registered_plugins: Mapping[str, str] | None = None,
        consumer_resolver: Callable[[], Mapping[str, Sequence[DependencySpec]]] | None = None,
    ) -> None:
        self.cwd = Path(cwd).resolve()
        self.user_home = Path(user_home).resolve() if user_home is not None else Path.home()
        self.sources: list[ResourceSource] = list(sources)
        self.policy = policy or ResourcePolicy()
        self._env_checker = env_checker or (lambda name: bool(os.environ.get(name)))
        self._runtime_mcp_status = runtime_mcp_status
        self._consumer_resolver = consumer_resolver
        self._plugins: dict[str, str] = dict(DEFAULT_BUILTIN_PLUGINS)
        if registered_plugins:
            self._plugins.update(registered_plugins)

    def set_consumer_resolver(
        self, resolver: Callable[[], Mapping[str, Sequence[DependencySpec]]] | None
    ) -> None:
        """Bind a live resolver returning `{consumer_id: dependencies}` for installed local consumers."""
        self._consumer_resolver = resolver

    def _live_declared_consumers(
        self, installed_keys: set[str] | None = None
    ) -> dict[str, dict[str, str | None]]:
        """Collect consumer declarations from live installed consumers (e.g. local experts)."""
        if self._consumer_resolver is None:
            return {}
        declared = self._consumer_resolver()
        by_key: dict[str, dict[str, str | None]] = {}
        for consumer_id, deps in declared.items():
            for spec in deps:
                if installed_keys is not None and spec.key not in installed_keys:
                    continue
                by_key.setdefault(spec.key, {})[consumer_id] = spec.version
        return by_key

    @property
    def stratum_dir(self) -> Path:
        return self.cwd / ".stratum"

    @property
    def lock_path(self) -> Path:
        return self.stratum_dir / "resources.lock.json"

    @property
    def project_skills_dir(self) -> Path:
        return self.stratum_dir / "skills"

    @property
    def user_skills_dir(self) -> Path:
        return self.user_home / ".stratum" / "skills"

    @property
    def project_mcp_json(self) -> Path:
        return self.stratum_dir / "mcp.json"

    def add_source(self, source: ResourceSource) -> None:
        self.sources = [s for s in self.sources if s.source_id != source.source_id]
        self.sources.append(source)

    def _read_lock(self) -> dict[str, Any]:
        if not self.lock_path.is_file():
            return {"schema_version": LOCK_SCHEMA_VERSION, "resources": {}}
        if self.lock_path.is_symlink():
            raise PermissionError("Resource lockfile cannot be a symlink.")
        data = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("resources"), dict):
            raise ValueError("Corrupt resources.lock.json format.")
        return data

    def _write_lock(self, data: dict[str, Any]) -> None:
        assert_no_secrets(data, context="resources.lock.json")
        self.stratum_dir.mkdir(parents=True, exist_ok=True)
        if self.lock_path.is_symlink():
            raise PermissionError("Resource lockfile cannot be a symlink.")
        tmp = self.lock_path.with_name(f"resources.lock.{uuid.uuid4().hex}.tmp")
        try:
            with tmp.open("x", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
            tmp.replace(self.lock_path)
        finally:
            tmp.unlink(missing_ok=True)

    def _discover_skills(self) -> dict[str, SkillMetadata]:
        registry = SkillRegistry.discover(self.cwd, user_skills_dir=self.user_skills_dir)
        return {meta.name: meta for meta in registry.list_skills()}

    def _discover_mcp(self) -> dict[str, tuple[Any, MCPOrigin]]:
        return load_mcp_configs_with_origin(self.cwd, user_home=self.user_home)

    def _evaluate_mcp_status(self, server_id: str, cfg: Any) -> tuple[ResourceStatus, str]:
        if self.policy.is_disabled("mcp", server_id):
            return "disabled_by_policy", f"MCP server '{server_id}' is disabled by host policy."
        if cfg.transport == "stdio" and not cfg.command:
            return "unconfigured", f"MCP server '{server_id}' is missing stdio launch command."
        if cfg.transport == "http" and not cfg.url:
            return "unconfigured", f"MCP server '{server_id}' is missing HTTP endpoint URL."
        missing_env = [var for var in getattr(cfg, "auth_env", ()) if not self._env_checker(var)]
        if missing_env:
            return (
                "auth_required",
                f"MCP server '{server_id}' requires host credential env var(s): {', '.join(missing_env)}.",
            )
        if self._runtime_mcp_status is not None:
            ok, err = self._runtime_mcp_status(server_id)
            if not ok:
                return "unavailable", err or f"MCP server '{server_id}' is currently unavailable."
        return "ready", "Configured and ready."

    def list_resources(self) -> list[ResourceRecord]:
        """Enumerate all currently installed skills, MCP servers, and registered plugins."""
        lock = self._read_lock()
        lock_entries: dict[str, dict[str, Any]] = lock.get("resources", {})
        skills_map = self._discover_skills()
        mcp_map = self._discover_mcp()
        installed_keys: set[str] = (
            {f"skill:{n}" for n in skills_map}
            | {f"mcp:{n}" for n in mcp_map}
            | {f"plugin:{n}" for n in self._plugins}
        )
        live_consumers = self._live_declared_consumers(installed_keys)
        records: list[ResourceRecord] = []

        def _merged_consumers(key: str, lentry: Mapping[str, Any]) -> tuple[str, ...]:
            merged: set[str] = set()
            raw = lentry.get("consumers")
            if isinstance(raw, dict):
                merged.update(str(k) for k in raw)
            merged.update(live_consumers.get(key, {}).keys())
            return tuple(sorted(merged))

        # 1. Skills (project > user precedence preserved by SkillRegistry.discover)
        for name, meta in sorted(skills_map.items()):
            key = f"skill:{name}"
            lentry = lock_entries.get(key, {})
            status: ResourceStatus = (
                "disabled_by_policy" if self.policy.is_disabled("skill", name) else "ready"
            )
            detail = (
                f"Skill '{name}' is disabled by host policy."
                if status == "disabled_by_policy"
                else f"Loaded from {meta.scope} scope."
            )
            consumers = _merged_consumers(key, lentry)
            records.append(
                ResourceRecord(
                    kind="skill",
                    id=name,
                    version=meta.version or lentry.get("version"),
                    source_scope=meta.scope,
                    path=str(meta.skill_dir),
                    managed=bool(lentry.get("managed", False)) and meta.scope == "project",
                    status=status,
                    detail=detail,
                    consumers=consumers,
                    source_id=lentry.get("source_id"),
                    sha256=lentry.get("sha256"),
                    metadata={"description": meta.description, "tags": list(meta.tags), "resources": list(meta.resources)},
                )
            )

        # 2. MCP servers (project_config > user_config)
        for name, (cfg, origin) in sorted(mcp_map.items()):
            key = f"mcp:{name}"
            lentry = lock_entries.get(key, {})
            status, detail = self._evaluate_mcp_status(name, cfg)
            consumers = _merged_consumers(key, lentry)
            config_path = (
                self.project_mcp_json
                if origin is MCPOrigin.PROJECT_CONFIG
                else (self.user_home / ".stratum" / "mcp.json")
            )
            records.append(
                ResourceRecord(
                    kind="mcp",
                    id=name,
                    version=cfg.version or lentry.get("version"),
                    source_scope=origin.value,
                    path=str(config_path),
                    managed=bool(lentry.get("managed", False)) and origin is MCPOrigin.PROJECT_CONFIG,
                    status=status,
                    detail=detail,
                    consumers=consumers,
                    source_id=lentry.get("source_id"),
                    sha256=lentry.get("sha256"),
                    auth_env=tuple(cfg.auth_env),
                    metadata={"transport": cfg.transport, "description": cfg.description, "tool_count": len(cfg.tools)},
                )
            )

        # 3. Registered Python plugins
        for name, version in sorted(self._plugins.items()):
            key = f"plugin:{name}"
            lentry = lock_entries.get(key, {})
            status = "disabled_by_policy" if self.policy.is_disabled("plugin", name) else "ready"
            detail = (
                f"Plugin '{name}' is disabled by host policy."
                if status == "disabled_by_policy"
                else "Built-in/host-registered Python plugin."
            )
            consumers = _merged_consumers(key, lentry)
            records.append(
                ResourceRecord(
                    kind="plugin",
                    id=name,
                    version=version,
                    source_scope="builtin",
                    path=None,
                    managed=False,
                    status=status,
                    detail=detail,
                    consumers=consumers,
                    source_id=lentry.get("source_id"),
                )
            )

        return records

    def get_resource(self, kind: ResourceKind, resource_id: str) -> ResourceRecord | None:
        for record in self.list_resources():
            if record.kind == kind and record.id == resource_id:
                return record
        return None

    def _find_candidates(self, spec: DependencySpec) -> list[ResourceCandidate]:
        found: list[ResourceCandidate] = []
        for source in self.sources:
            if not self.policy.is_source_trusted(source.source_id):
                continue
            if spec.source and source.source_id != spec.source:
                continue
            found.extend(source.find(spec.kind, spec.id, version_constraint=spec.version))
        found.sort(key=lambda c: parse_semver(c.version), reverse=True)
        return found

    @staticmethod
    def _impact_text(spec: DependencySpec, status: ResourceStatus) -> str:
        if status == "ready":
            return f"{spec.feature} ready." if spec.feature else f"{spec.key} ready."
        if spec.level == "required":
            return f"Blocks activation: required dependency {spec.key} is {status}."
        if spec.level == "recommended":
            label = f" ({spec.feature})" if spec.feature else ""
            return f"Recommended capability {spec.key}{label} is {status}; can be skipped."
        label = spec.feature or spec.key
        return f"Optional feature '{label}' is unavailable ({status}); core capabilities remain usable."

    def check_dependencies(
        self,
        dependencies: Sequence[DependencySpec],
        *,
        consumer_id: str | None = None,
        skill_load_available: bool = True,
        for_install: bool = False,
    ) -> DependencyReport:
        """Diagnose each dependency into one of the 7 lifecycle/health statuses."""
        inventory = {(r.kind, r.id): r for r in self.list_resources()}
        lock_entries = self._read_lock().get("resources", {})
        items: list[DependencyCheckItem] = []

        for spec in dependencies:
            validate_constraint(spec.version)
            rec = inventory.get((spec.kind, spec.id))
            lentry = lock_entries.get(spec.key, {})
            existing_consumers: dict[str, str | None] = (
                dict(lentry.get("consumers", {})) if isinstance(lentry.get("consumers"), dict) else {}
            )
            for cid, constraint in self._live_declared_consumers({spec.key}).get(spec.key, {}).items():
                existing_consumers.setdefault(cid, constraint)
            # Installation and runtime access are independent host decisions.
            if spec.kind == "skill" and not for_install and (
                not skill_load_available or self.policy.is_disabled("plugin", "skills")
            ):
                items.append(DependencyCheckItem(
                    spec=spec,
                    status="disabled_by_policy",
                    installed_version=rec.version if rec else None,
                    matched_source=rec.source_scope if rec else None,
                    impact=f"Cannot load {spec.key} because the host disabled skill_load.",
                    resolution_steps=("Enable the skills plugin in the host configuration.",),
                    detail="Host policy disabled runtime skill-loading tools (skill_load).",
                ))
                continue
            if self.policy.is_disabled(spec.kind, spec.id):
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="disabled_by_policy",
                        installed_version=rec.version if rec else None,
                        matched_source=rec.source_scope if rec else None,
                        impact=self._impact_text(spec, "disabled_by_policy"),
                        resolution_steps=(f"Enable {spec.key} in host resource policy to use it.",),
                        detail=f"Blocked by host policy for {spec.key}.",
                    )
                )
                continue

            if rec is None:
                cands = self._find_candidates(spec)
                if cands:
                    best = cands[0]
                    steps = (f"Preview and confirm install plan for {spec.key}@{best.version} from source '{best.source_id}'.",)
                else:
                    steps = (
                        f"No trusted source provides {spec.key}"
                        + (f" ({spec.version})" if spec.version else "")
                        + ". Configure a trusted local source or install the resource manually.",
                    )
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="not_installed",
                        impact=self._impact_text(spec, "not_installed"),
                        resolution_steps=steps,
                        detail=f"{spec.key} is not installed in project or user scope.",
                    )
                )
                continue

            # Resource exists; check version constraint first if declared.
            if spec.version and not satisfies(rec.version, spec.version):
                others = tuple(
                    f"{cid} ({constraint or '*'})"
                    for cid, constraint in sorted(existing_consumers.items())
                    if cid != consumer_id
                )
                conflict_hint = (
                    f"Installed {spec.key}@{rec.version or 'unversioned'} does not satisfy '{spec.version}'."
                )
                steps_list = [
                    f"Install or switch to a version of {spec.key} satisfying '{spec.version}'.",
                ]
                if others:
                    steps_list.append(
                        f"Check compatibility with existing consumer(s): {', '.join(others)}."
                    )
                if not rec.managed:
                    steps_list.append(
                        f"Resource is manually installed at '{rec.path}' ({rec.source_scope}); update it manually or align version constraints."
                    )
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="version_conflict",
                        installed_version=rec.version,
                        matched_source=rec.source_scope,
                        impact=self._impact_text(spec, "version_conflict"),
                        resolution_steps=tuple(steps_list),
                        conflict_with=others,
                        detail=conflict_hint,
                    )
                )
                continue

            # Version is compatible; inspect configuration / auth / runtime status.
            if rec.status == "unconfigured":
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="unconfigured",
                        installed_version=rec.version,
                        matched_source=rec.source_scope,
                        impact=self._impact_text(spec, "unconfigured"),
                        resolution_steps=(
                            f"Configure '{spec.id}' connection settings in '{rec.path or '.stratum/mcp.json'}' (no reinstall needed).",
                        ),
                        detail=rec.detail,
                    )
                )
            elif rec.status == "auth_required":
                missing_vars = [v for v in rec.auth_env if not self._env_checker(v)]
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="auth_required",
                        installed_version=rec.version,
                        matched_source=rec.source_scope,
                        impact=self._impact_text(spec, "auth_required"),
                        resolution_steps=(
                            f"Provide credential(s) via host secret channel / environment variable(s): {', '.join(missing_vars)} (do not write secrets to project files).",
                        ),
                        detail=rec.detail,
                    )
                )
            elif rec.status == "unavailable":
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="unavailable",
                        installed_version=rec.version,
                        matched_source=rec.source_scope,
                        impact=self._impact_text(spec, "unavailable"),
                        resolution_steps=(
                            f"Verify the '{spec.id}' service/process is reachable and retry connection (no reinstall needed).",
                        ),
                        detail=rec.detail,
                    )
                )
            else:
                items.append(
                    DependencyCheckItem(
                        spec=spec,
                        status="ready",
                        installed_version=rec.version,
                        matched_source=rec.source_scope,
                        impact=self._impact_text(spec, "ready"),
                        resolution_steps=(),
                        detail=rec.detail,
                    )
                )

        blocking = tuple(i for i in items if i.spec.level == "required" and i.status != "ready")
        warnings = tuple(i for i in items if i.spec.level != "required" and i.status != "ready")
        return DependencyReport(
            items=tuple(items),
            can_activate=len(blocking) == 0,
            blocking_issues=blocking,
            warnings=warnings,
        )

    def plan_install(
        self,
        dependencies: Sequence[DependencySpec],
        *,
        consumer_id: str,
        include_recommended: bool = True,
        include_optional: bool = False,
    ) -> InstallPlan:
        """Build a pure preview install plan without modifying disk or executing external commands."""
        report = self.check_dependencies(dependencies, consumer_id=consumer_id, for_install=True)
        inventory = {(r.kind, r.id): r for r in self.list_resources()}
        lock_entries = self._read_lock().get("resources", {})
        plan_items: list[InstallPlanItem] = []

        for check in report.items:
            spec = check.spec
            if spec.level == "recommended" and not include_recommended and check.status != "ready":
                continue
            if spec.level == "optional" and not include_optional and check.status != "ready":
                continue

            rec = inventory.get((spec.kind, spec.id))
            lentry = lock_entries.get(spec.key, {})
            existing_consumers: dict[str, str | None] = (
                dict(lentry.get("consumers", {})) if isinstance(lentry.get("consumers"), dict) else {}
            )
            for cid, constraint in self._live_declared_consumers({spec.key}).get(spec.key, {}).items():
                existing_consumers.setdefault(cid, constraint)

            if check.status == "ready" and rec is not None:
                plan_items.append(
                    InstallPlanItem(
                        action="reuse",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        current_version=rec.version,
                        target_version=rec.version,
                        source_id=rec.source_id or rec.source_scope,
                        sha256=rec.sha256,
                        reason=f"Reuse compatible installed resource from {rec.source_scope} scope.",
                    )
                )
                continue

            if check.status == "disabled_by_policy":
                plan_items.append(
                    InstallPlanItem(
                        action="blocked",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        current_version=rec.version if rec else None,
                        manual_steps=check.resolution_steps,
                        reason=check.detail,
                    )
                )
                continue

            if check.status in ("unconfigured", "auth_required", "unavailable") and rec is not None:
                plan_items.append(
                    InstallPlanItem(
                        action="manual",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        current_version=rec.version,
                        target_version=rec.version,
                        source_id=rec.source_scope,
                        manual_steps=check.resolution_steps,
                        reason=check.detail,
                    )
                )
                continue

            if check.status == "version_conflict" and rec is not None:
                other_constraints = [
                    constraint for cid, constraint in existing_consumers.items() if cid != consumer_id
                ]
                all_constraints = [spec.version, *other_constraints]
                candidates = [
                    cand
                    for cand in self._find_candidates(spec)
                    if satisfies_all(cand.version, all_constraints)
                ]
                if rec.managed and self.policy.allow_install and candidates and spec.kind in ("skill", "mcp"):
                    chosen = candidates[0]
                    plan_items.append(
                        InstallPlanItem(
                            action="update",
                            kind=spec.kind,
                            id=spec.id,
                            level=spec.level,
                            version_constraint=spec.version,
                            current_version=rec.version,
                            target_version=chosen.version,
                            source_id=chosen.source_id,
                            sha256=chosen.sha256,
                            permissions_required=chosen.permissions_required,
                            manual_steps=chosen.manual_steps,
                            reason=f"Upgrade managed {spec.key} from {rec.version} to {chosen.version} (compatible with all consumers).",
                        )
                    )
                else:
                    sides = [f"{consumer_id} requires '{spec.version or '*'}'"]
                    sides.append(
                        f"installed {spec.key}@{rec.version or 'unversioned'} ({'managed' if rec.managed else 'manual:' + rec.source_scope})"
                    )
                    for cid, constraint in sorted(existing_consumers.items()):
                        if cid != consumer_id:
                            sides.append(f"{cid} requires '{constraint or '*'}'")
                    detail = "Version conflict between " + "; ".join(sides) + "."
                    advice = (
                        "Update or reconcile version constraints manually; Stratum will not silently overwrite conflicting or user-managed resources.",
                    )
                    plan_items.append(
                        InstallPlanItem(
                            action="conflict",
                            kind=spec.kind,
                            id=spec.id,
                            level=spec.level,
                            version_constraint=spec.version,
                            current_version=rec.version,
                            conflict_detail=detail,
                            manual_steps=advice,
                            reason=detail,
                        )
                    )
                continue

            # not_installed
            if not self.policy.allow_install:
                plan_items.append(
                    InstallPlanItem(
                        action="blocked",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        manual_steps=("Enable resource installation in host policy or install manually.",),
                        reason="Resource installation is disabled by host policy.",
                    )
                )
                continue

            candidates = self._find_candidates(spec)
            if not candidates:
                plan_items.append(
                    InstallPlanItem(
                        action="manual",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        manual_steps=check.resolution_steps,
                        reason=f"No trusted source currently offers {spec.key}"
                        + (f" matching '{spec.version}'" if spec.version else "")
                        + ".",
                    )
                )
                continue

            chosen = candidates[0]
            if spec.kind == "plugin":
                plan_items.append(
                    InstallPlanItem(
                        action="manual",
                        kind=spec.kind,
                        id=spec.id,
                        level=spec.level,
                        version_constraint=spec.version,
                        target_version=chosen.version,
                        source_id=chosen.source_id,
                        sha256=chosen.sha256,
                        permissions_required=chosen.permissions_required,
                        manual_steps=chosen.manual_steps,
                        reason=f"Python plugin '{spec.id}' must be registered explicitly in host code.",
                    )
                )
                continue

            plan_items.append(
                InstallPlanItem(
                    action="install",
                    kind=spec.kind,
                    id=spec.id,
                    level=spec.level,
                    version_constraint=spec.version,
                    target_version=chosen.version,
                    source_id=chosen.source_id,
                    sha256=chosen.sha256,
                    permissions_required=chosen.permissions_required,
                    manual_steps=chosen.manual_steps,
                    reason=f"Install {spec.key}@{chosen.version} from trusted source '{chosen.source_id}'.",
                )
            )

        has_conflicts = any(item.action == "conflict" for item in plan_items)
        has_missing_sources = any(item.action == "manual" for item in plan_items)
        has_blocked = any(item.action == "blocked" for item in plan_items)
        required_unresolved = any(
            item.level == "required" and item.action in ("conflict", "manual", "blocked")
            for item in plan_items
        )
        executable = not has_conflicts and not required_unresolved

        counts: dict[str, int] = {}
        for item in plan_items:
            counts[item.action] = counts.get(item.action, 0) + 1
        summary_parts = [f"{act}={cnt}" for act, cnt in sorted(counts.items())]
        summary = f"Plan for {consumer_id}: " + (", ".join(summary_parts) if summary_parts else "no dependencies")
        return InstallPlan(
            consumer_id=consumer_id,
            items=tuple(plan_items),
            has_conflicts=has_conflicts,
            has_missing_sources=has_missing_sources,
            has_blocked=has_blocked,
            executable=executable,
            summary=summary,
        )

    def _resolve_candidate_for_plan(self, item: InstallPlanItem) -> ResourceCandidate:
        spec = DependencySpec(
            kind=item.kind,
            id=item.id,
            version=f"=={item.target_version}" if item.target_version else item.version_constraint,
            level=item.level,
            source=item.source_id,
        )
        cands = self._find_candidates(spec)
        if not cands:
            raise FileNotFoundError(
                f"Candidate {item.key}@{item.target_version} from source '{item.source_id}' is no longer available."
            )
        candidate = cands[0]
        if (candidate.sha256 != item.sha256 or candidate.permissions_required != item.permissions_required
                or candidate.manual_steps != item.manual_steps):
            raise ValueError(f"The source for {item.key} changed. Review and confirm a new installation plan.")
        return candidate

    def apply_plan(
        self,
        plan: InstallPlan,
        *,
        confirmed: bool = False,
        _fail_after_step: int | None = None,
    ) -> ApplyResult:
        """
        Transactionally execute a previewed `InstallPlan` after explicit user confirmation.
        Rolls back every filesystem/config/lockfile mutation on failure so retries stay clean.
        """
        if not confirmed:
            raise PermissionError("InstallPlan requires explicit user confirmation (confirmed=True).")
        if plan.has_conflicts:
            conflicts = [item.conflict_detail or item.reason for item in plan.items if item.action == "conflict"]
            raise ValueError("Cannot apply plan with unresolved version conflicts: " + " | ".join(conflicts))
        if any(item.level == "required" and item.action in ("blocked", "manual") for item in plan.items):
            blockers = [item.reason for item in plan.items if item.level == "required" and item.action in ("blocked", "manual")]
            raise ValueError("Cannot apply plan with unresolved required dependencies: " + " | ".join(blockers))

        self.stratum_dir.mkdir(parents=True, exist_ok=True)
        staging_root = self.stratum_dir / f".staging-{uuid.uuid4().hex[:10]}"
        backup_root = self.stratum_dir / f".backup-{uuid.uuid4().hex[:10]}"
        orig_lock_bytes = self.lock_path.read_bytes() if self.lock_path.is_file() else None
        orig_mcp_bytes = self.project_mcp_json.read_bytes() if self.project_mcp_json.is_file() else None

        created_dirs: list[Path] = []
        replaced_dirs: list[tuple[Path, Path]] = []  # (target_dir, backup_dir)
        installed_keys: list[str] = []
        updated_keys: list[str] = []
        reused_keys: list[str] = []
        skipped_keys: list[str] = []

        lock_data = self._read_lock()
        lock_resources: dict[str, Any] = dict(lock_data.get("resources", {}))

        mcp_doc: dict[str, Any]
        if self.project_mcp_json.is_file():
            mcp_doc = json.loads(self.project_mcp_json.read_text(encoding="utf-8"))
            if not isinstance(mcp_doc, dict):
                mcp_doc = {"mcpServers": {}}
        else:
            mcp_doc = {"mcpServers": {}}
        mcp_servers: dict[str, Any] = dict(mcp_doc.get("mcpServers", {})) if isinstance(mcp_doc.get("mcpServers"), dict) else {}
        mcp_dirty = False

        step_index = 0
        try:
            staging_root.mkdir(parents=True, exist_ok=True)
            backup_root.mkdir(parents=True, exist_ok=True)

            for item in plan.items:
                if item.action in ("manual", "blocked"):
                    skipped_keys.append(item.key)
                    continue

                if item.action == "reuse":
                    existing_entry = dict(lock_resources.get(item.key, {}))
                    consumers = dict(existing_entry.get("consumers", {})) if isinstance(existing_entry.get("consumers"), dict) else {}
                    consumers[plan.consumer_id] = item.version_constraint
                    existing_entry.setdefault("kind", item.kind)
                    existing_entry.setdefault("id", item.id)
                    existing_entry.setdefault("managed", False)
                    if item.current_version:
                        existing_entry["version"] = item.current_version
                    existing_entry["consumers"] = consumers
                    lock_resources[item.key] = existing_entry
                    reused_keys.append(item.key)
                    continue

                # install or update
                cand = self._resolve_candidate_for_plan(item)
                if item.kind == "skill":
                    validate_package_directory(cand.package_path, allow_python_files=False)
                    staged_dir = staging_root / f"skill-{item.id}"
                    shutil.copytree(cand.package_path, staged_dir, symlinks=False)
                    validate_package_directory(staged_dir, allow_python_files=False)
                    staged_sha = compute_directory_sha256(staged_dir)
                    if staged_sha != cand.sha256:
                        raise ValueError(f"Integrity verification failed after staging '{item.key}'.")
                    self.project_skills_dir.mkdir(parents=True, exist_ok=True)
                    target_dir = confine_path(self.project_skills_dir, item.id)
                    if target_dir.exists():
                        if item.action != "update":
                            raise FileExistsError(f"Skill directory already exists: {target_dir}")
                        bkp = backup_root / f"skill-{item.id}"
                        shutil.move(str(target_dir), str(bkp))
                        replaced_dirs.append((target_dir, bkp))
                    else:
                        created_dirs.append(target_dir)
                    shutil.move(str(staged_dir), str(target_dir))
                elif item.kind == "mcp":
                    if cand.mcp_template is None:
                        raise ValueError(f"MCP candidate '{item.id}' has no configuration template.")
                    assert_no_secrets(cand.mcp_template, context=f"mcp:{item.id}")
                    mcp_servers[item.id] = dict(cand.mcp_template)
                    mcp_dirty = True
                else:
                    skipped_keys.append(item.key)
                    continue

                existing_entry = dict(lock_resources.get(item.key, {}))
                consumers = dict(existing_entry.get("consumers", {})) if isinstance(existing_entry.get("consumers"), dict) else {}
                consumers[plan.consumer_id] = item.version_constraint
                lock_resources[item.key] = {
                    "kind": item.kind,
                    "id": item.id,
                    "version": cand.version,
                    "managed": True,
                    "source_id": cand.source_id,
                    "sha256": cand.sha256,
                    "consumers": consumers,
                }
                if item.action == "install":
                    installed_keys.append(item.key)
                else:
                    updated_keys.append(item.key)

                step_index += 1
                if _fail_after_step is not None and step_index >= _fail_after_step:
                    raise RuntimeError(f"Simulated installation failure after step {step_index}.")

            if mcp_dirty:
                new_mcp_doc = {**mcp_doc, "mcpServers": mcp_servers}
                assert_no_secrets(new_mcp_doc, context="mcp.json")
                tmp_mcp = self.project_mcp_json.with_name(f"mcp.{uuid.uuid4().hex}.tmp")
                try:
                    with tmp_mcp.open("x", encoding="utf-8") as fh:
                        json.dump(new_mcp_doc, fh, ensure_ascii=False, indent=2)
                    tmp_mcp.replace(self.project_mcp_json)
                finally:
                    tmp_mcp.unlink(missing_ok=True)

            self._write_lock({"schema_version": LOCK_SCHEMA_VERSION, "resources": lock_resources})
            return ApplyResult(
                applied=True,
                installed=tuple(installed_keys),
                updated=tuple(updated_keys),
                reused=tuple(reused_keys),
                skipped=tuple(skipped_keys),
                rolled_back=False,
            )
        except Exception as exc:
            # Transactional rollback: undo created/replaced dirs, mcp.json, and lockfile.
            for target_dir in reversed(created_dirs):
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
            for target_dir, bkp in reversed(replaced_dirs):
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                if bkp.exists():
                    shutil.move(str(bkp), str(target_dir))
            if orig_mcp_bytes is None:
                self.project_mcp_json.unlink(missing_ok=True)
            else:
                self.project_mcp_json.write_bytes(orig_mcp_bytes)
            if orig_lock_bytes is None:
                self.lock_path.unlink(missing_ok=True)
            else:
                self.lock_path.write_bytes(orig_lock_bytes)
            return ApplyResult(
                applied=False,
                rolled_back=True,
                error=str(exc),
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
            shutil.rmtree(backup_root, ignore_errors=True)

    def register_consumer(
        self,
        consumer_id: str,
        dependencies: Sequence[DependencySpec],
    ) -> list[str]:
        """
        Persist consumer references in `resources.lock.json` for every currently installed,
        compatible resource referenced by `dependencies`.

        Called when a consumer (such as a second expert) directly reuses already-installed
        shared resources without running `apply_plan`, ensuring reference counts survive
        restarts and prevent premature cleanup.
        """
        if not consumer_id.strip() or not dependencies:
            return []
        inventory = {(r.kind, r.id): r for r in self.list_resources()}
        lock_data = self._read_lock()
        lock_resources: dict[str, Any] = dict(lock_data.get("resources", {}))
        recorded: list[str] = []
        changed = False

        for spec in dependencies:
            rec = inventory.get((spec.kind, spec.id))
            if rec is None:
                continue
            if spec.version and (rec.version is None or not satisfies(rec.version, spec.version)):
                continue
            existing_entry = dict(lock_resources.get(spec.key, {}))
            raw_consumers = existing_entry.get("consumers")
            consumers: dict[str, str | None] = (
                dict(raw_consumers) if isinstance(raw_consumers, dict) else {}
            )
            if consumers.get(consumer_id) != spec.version or consumer_id not in consumers:
                consumers[consumer_id] = spec.version
                existing_entry.setdefault("kind", spec.kind)
                existing_entry.setdefault("id", spec.id)
                existing_entry.setdefault("managed", rec.managed)
                if rec.version:
                    existing_entry["version"] = rec.version
                existing_entry["consumers"] = consumers
                lock_resources[spec.key] = existing_entry
                changed = True
            recorded.append(spec.key)

        if changed:
            self._write_lock({"schema_version": LOCK_SCHEMA_VERSION, "resources": lock_resources})
        return sorted(set(recorded))

    def remove_consumer(self, consumer_id: str) -> list[str]:
        """
        Detach a consumer reference (e.g., when uninstalling an expert).
        Never deletes resource files directly; returns newly unreferenced managed resource keys.
        """
        lock_data = self._read_lock()
        resources: dict[str, Any] = dict(lock_data.get("resources", {}))
        live_consumers = self._live_declared_consumers()
        unreferenced_managed: list[str] = []
        changed = False
        for key, raw_entry in list(resources.items()):
            if not isinstance(raw_entry, dict):
                continue
            consumers = raw_entry.get("consumers")
            if isinstance(consumers, dict) and consumer_id in consumers:
                new_consumers = {k: v for k, v in consumers.items() if k != consumer_id}
                updated = dict(raw_entry)
                updated["consumers"] = new_consumers
                resources[key] = updated
                changed = True
                remaining_live = {
                    cid for cid in live_consumers.get(key, {}) if cid != consumer_id
                }
                if not new_consumers and not remaining_live and bool(updated.get("managed", False)):
                    unreferenced_managed.append(key)
        if changed:
            self._write_lock({"schema_version": LOCK_SCHEMA_VERSION, "resources": resources})
        return sorted(unreferenced_managed)

    def unreferenced_managed_resources(self) -> list[str]:
        """List managed resources that currently have zero consumers and are eligible for explicit cleanup."""
        lock_resources = self._read_lock().get("resources", {})
        live_consumers = self._live_declared_consumers()
        eligible: list[str] = []
        for key, entry in sorted(lock_resources.items()):
            if not isinstance(entry, dict):
                continue
            consumers = entry.get("consumers", {})
            has_live = bool(live_consumers.get(key))
            if (
                bool(entry.get("managed", False))
                and isinstance(consumers, dict)
                and len(consumers) == 0
                and not has_live
            ):
                eligible.append(key)
        return eligible

    def prune_unreferenced(self, *, dry_run: bool = False) -> list[str]:
        """
        Explicitly delete ONLY managed resources with zero remaining consumers.
        Never removes manually installed (`managed=False`) or still-referenced resources.
        """
        eligible = self.unreferenced_managed_resources()
        if dry_run or not eligible:
            return eligible

        lock_data = self._read_lock()
        resources: dict[str, Any] = dict(lock_data.get("resources", {}))
        removed: list[str] = []
        mcp_to_remove: list[str] = []

        for key in eligible:
            entry = resources.get(key)
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind")
            rid = str(entry.get("id", ""))
            if kind == "skill" and rid:
                target = confine_path(self.project_skills_dir, rid)
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                resources.pop(key, None)
                removed.append(key)
            elif kind == "mcp" and rid:
                mcp_to_remove.append(rid)
                resources.pop(key, None)
                removed.append(key)

        if mcp_to_remove and self.project_mcp_json.is_file():
            doc = json.loads(self.project_mcp_json.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("mcpServers"), dict):
                servers = dict(doc["mcpServers"])
                for rid in mcp_to_remove:
                    servers.pop(rid, None)
                doc["mcpServers"] = servers
                tmp = self.project_mcp_json.with_name(f"mcp.{uuid.uuid4().hex}.tmp")
                try:
                    with tmp.open("x", encoding="utf-8") as fh:
                        json.dump(doc, fh, ensure_ascii=False, indent=2)
                    tmp.replace(self.project_mcp_json)
                finally:
                    tmp.unlink(missing_ok=True)

        self._write_lock({"schema_version": LOCK_SCHEMA_VERSION, "resources": resources})
        return sorted(removed)

    def uninstall_resource(
        self, kind: ResourceKind, resource_id: str, *, force: bool = False
    ) -> bool:
        """Uninstall a single managed resource if unreferenced (or when forced)."""
        key = f"{kind}:{resource_id}"
        lock_data = self._read_lock()
        resources: dict[str, Any] = dict(lock_data.get("resources", {}))
        entry = resources.get(key)
        if not isinstance(entry, dict) or not entry.get("managed", False):
            if not force:
                raise PermissionError(
                    f"Resource '{key}' is not managed by Stratum. Remove manually or pass force=True."
                )
            return False
        consumers = entry.get("consumers", {})
        if isinstance(consumers, dict) and consumers and not force:
            raise ValueError(
                f"Resource '{key}' is still referenced by: {', '.join(sorted(consumers))}."
            )
        if kind == "skill":
            target = confine_path(self.project_skills_dir, resource_id)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
        elif kind == "mcp" and self.project_mcp_json.is_file():
            doc = json.loads(self.project_mcp_json.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("mcpServers"), dict):
                doc["mcpServers"].pop(resource_id, None)
                self.project_mcp_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        resources.pop(key, None)
        self._write_lock({"schema_version": LOCK_SCHEMA_VERSION, "resources": resources})
        return True
