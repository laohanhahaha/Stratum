"""Typed contracts for centralized resource records, dependency diagnostics, and install plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ResourceKind = Literal["skill", "mcp", "plugin"]
DependencyLevel = Literal["required", "recommended", "optional"]
ResourceStatus = Literal[
    "ready",
    "not_installed",
    "version_conflict",
    "unconfigured",
    "auth_required",
    "disabled_by_policy",
    "unavailable",
]
PlanAction = Literal["reuse", "install", "update", "conflict", "manual", "blocked"]


@dataclass(frozen=True, slots=True)
class DependencySpec:
    """Declarative dependency reference used by experts or host configurations."""

    kind: ResourceKind
    id: str
    version: str | None = None
    level: DependencyLevel = "required"
    feature: str | None = None
    source: str | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "id": self.id,
            "level": self.level,
        }
        if self.version:
            out["version"] = self.version
        if self.feature:
            out["feature"] = self.feature
        if self.source:
            out["source"] = self.source
        return out


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    """Host-enforced resource governance policy."""

    disabled_resources: frozenset[tuple[ResourceKind, str]] = frozenset()
    allow_external_mcp: bool = True
    allow_install: bool = True
    trusted_source_ids: frozenset[str] | None = None

    def is_disabled(self, kind: ResourceKind, resource_id: str) -> bool:
        if (kind, resource_id) in self.disabled_resources:
            return True
        return kind == "mcp" and not self.allow_external_mcp

    def is_source_trusted(self, source_id: str) -> bool:
        if self.trusted_source_ids is None:
            return True
        return source_id in self.trusted_source_ids


@dataclass(frozen=True, slots=True)
class ResourceRecord:
    """Inventory record describing an installed or configured shared resource."""

    kind: ResourceKind
    id: str
    version: str | None
    source_scope: str
    path: str | None
    managed: bool
    status: ResourceStatus
    detail: str = ""
    consumers: tuple[str, ...] = ()
    source_id: str | None = None
    sha256: str | None = None
    auth_env: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "key": self.key,
            "version": self.version,
            "source_scope": self.source_scope,
            "path": self.path,
            "managed": self.managed,
            "status": self.status,
            "detail": self.detail,
            "consumers": list(self.consumers),
            "source_id": self.source_id,
            "sha256": self.sha256,
            "auth_env": list(self.auth_env),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class DependencyCheckItem:
    """Diagnostic status for a single declared dependency."""

    spec: DependencySpec
    status: ResourceStatus
    installed_version: str | None = None
    matched_source: str | None = None
    impact: str = ""
    resolution_steps: tuple[str, ...] = ()
    conflict_with: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "status": self.status,
            "installed_version": self.installed_version,
            "matched_source": self.matched_source,
            "impact": self.impact,
            "resolution_steps": list(self.resolution_steps),
            "conflict_with": list(self.conflict_with),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class DependencyReport:
    """Aggregated dependency readiness report separating blockers from skippable warnings."""

    items: tuple[DependencyCheckItem, ...]
    can_activate: bool
    blocking_issues: tuple[DependencyCheckItem, ...]
    warnings: tuple[DependencyCheckItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_activate": self.can_activate,
            "items": [item.to_dict() for item in self.items],
            "blocking_issues": [item.to_dict() for item in self.blocking_issues],
            "warnings": [item.to_dict() for item in self.warnings],
        }


@dataclass(frozen=True, slots=True)
class InstallPlanItem:
    """Planned operation for a single dependency before user confirmation."""

    action: PlanAction
    kind: ResourceKind
    id: str
    level: DependencyLevel
    version_constraint: str | None = None
    current_version: str | None = None
    target_version: str | None = None
    source_id: str | None = None
    permissions_required: tuple[str, ...] = ()
    manual_steps: tuple[str, ...] = ()
    conflict_detail: str | None = None
    reason: str = ""
    sha256: str | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "kind": self.kind,
            "id": self.id,
            "key": self.key,
            "level": self.level,
            "version_constraint": self.version_constraint,
            "current_version": self.current_version,
            "target_version": self.target_version,
            "source_id": self.source_id,
            "permissions_required": list(self.permissions_required),
            "manual_steps": list(self.manual_steps),
            "conflict_detail": self.conflict_detail,
            "reason": self.reason,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class InstallPlan:
    """Previewable, non-destructive installation and reference plan."""

    consumer_id: str
    items: tuple[InstallPlanItem, ...]
    has_conflicts: bool
    has_missing_sources: bool
    has_blocked: bool
    executable: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "consumer_id": self.consumer_id,
            "items": [item.to_dict() for item in self.items],
            "has_conflicts": self.has_conflicts,
            "has_missing_sources": self.has_missing_sources,
            "has_blocked": self.has_blocked,
            "executable": self.executable,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Outcome of executing a confirmed InstallPlan."""

    applied: bool
    installed: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    reused: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    rolled_back: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "installed": list(self.installed),
            "updated": list(self.updated),
            "reused": list(self.reused),
            "skipped": list(self.skipped),
            "rolled_back": self.rolled_back,
            "error": self.error,
        }
