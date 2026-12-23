"""Declarative, validated, zero-code Expert Profile manifest contract and package validator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from stratum.resources.models import (
    DependencyLevel,
    DependencyReport,
    DependencySpec,
    InstallPlan,
    ResourceKind,
)
from stratum.resources.security import assert_no_secrets, confine_path, validate_package_directory
from stratum.resources.semver import parse_semver, validate_constraint

from .yaml_parser import dump_profile_yaml, parse_profile_yaml

EXPERT_SCHEMA_VERSION = 1
_EXPERT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALID_KINDS: frozenset[str] = frozenset({"skill", "mcp", "plugin"})
_VALID_LEVELS: frozenset[str] = frozenset({"required", "recommended", "optional"})
_FORBIDDEN_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "mcpservers",
        "mcp_servers",
        "command",
        "args",
        "url",
        "headers",
        "env",
        "tools",
        "tool_code",
        "plugin_code",
        "skill_body",
        "skills_bundle",
        "api_key",
        "token",
        "secret",
    }
)
_FORBIDDEN_EXPERT_FILES: frozenset[str] = frozenset({"skill.md", "mcp.json"})
_FORBIDDEN_EXPERT_DIRS: frozenset[str] = frozenset({"skills", "plugins", "tools", "mcp"})

ExpertScope = Literal["project", "user", "builtin", "custom"]


class ExpertValidationError(ValueError):
    """Raised when an expert package violates schema, security, or anti-bundling rules."""


@dataclass(frozen=True, slots=True)
class ExpertManifest:
    """Small, versionable, explicit-only expert identity and dependency declaration."""

    schema_version: int
    id: str
    name: str
    version: str
    description: str
    instructions: str = "PROFILE.md"
    activation: Literal["explicit"] = "explicit"
    tags: tuple[str, ...] = ()
    icon: str | None = None
    deliverables: tuple[str, ...] = ()
    dependencies: tuple[DependencySpec, ...] = ()
    source_scope: ExpertScope = "project"
    directory: Path | None = None

    @property
    def consumer_id(self) -> str:
        return f"expert:{self.id}"

    @property
    def owner_tag(self) -> str:
        return f"expert:{self.id}"

    def to_manifest_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "instructions": self.instructions,
            "activation": self.activation,
        }
        if self.icon:
            out["icon"] = self.icon
        if self.tags:
            out["tags"] = list(self.tags)
        if self.deliverables:
            out["deliverables"] = list(self.deliverables)
        out["dependencies"] = [dep.to_dict() for dep in self.dependencies]
        return out

    def to_yaml(self) -> str:
        return dump_profile_yaml(self.to_manifest_dict())

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            **self.to_manifest_dict(),
            "source_scope": self.source_scope,
            "directory": str(self.directory) if self.directory else None,
        }


@dataclass(frozen=True, slots=True)
class ExpertActivationResult:
    """Structured outcome of an explicit expert activation, switch, or exit request."""

    ok: bool
    active_expert: ExpertManifest | None
    report: DependencyReport | None = None
    plan: InstallPlan | None = None
    message: str = ""
    warnings: tuple[str, ...] = ()
    disambiguation_choices: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "active_expert": self.active_expert.to_summary_dict() if self.active_expert else None,
            "report": self.report.to_dict() if self.report else None,
            "plan": self.plan.to_dict() if self.plan else None,
            "message": self.message,
            "warnings": list(self.warnings),
            "disambiguation_choices": list(self.disambiguation_choices),
        }


def validate_expert_directory(
    directory: Path,
    *,
    scope: ExpertScope = "project",
) -> ExpertManifest:
    """
    Strictly validate an expert directory and parse `profile.yaml`.
    Never executes commands, initiates login, or grants permissions.
    """
    try:
        validate_package_directory(directory, allow_python_files=False)
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        raise ExpertValidationError(str(exc)) from exc

    root = directory.resolve()
    for entry in sorted(root.rglob("*")):
        rel_parts = [p.lower() for p in entry.relative_to(root).parts]
        if entry.is_dir() and rel_parts and rel_parts[0] in _FORBIDDEN_EXPERT_DIRS:
            raise ExpertValidationError(
                f"Expert directory '{root.name}' must not bundle '{rel_parts[0]}/'; "
                "all skills, plugins, and MCP servers must be managed centrally."
            )
        if entry.is_file() and entry.name.lower() in _FORBIDDEN_EXPERT_FILES:
            raise ExpertValidationError(
                f"Expert directory '{root.name}' must not bundle '{entry.name}'; "
                "declare shared dependencies by reference in profile.yaml."
            )

    manifest_path = confine_path(root, "profile.yaml")
    if not manifest_path.is_file():
        raise ExpertValidationError(f"Missing profile.yaml in expert directory '{root}'.")
    raw_yaml = manifest_path.read_text(encoding="utf-8")
    try:
        parsed = parse_profile_yaml(raw_yaml)
        assert_no_secrets(parsed, context=f"expert:{root.name}:profile.yaml")
    except ValueError as exc:
        raise ExpertValidationError(f"Invalid profile.yaml in '{root.name}': {exc}") from exc

    for key in parsed:
        if key.strip().lower() in _FORBIDDEN_MANIFEST_KEYS:
            raise ExpertValidationError(
                f"Forbidden field '{key}' in profile.yaml of '{root.name}': "
                "experts may only declare identity, guidance, and dependency references."
            )

    schema_version = parsed.get("schema_version")
    if schema_version != EXPERT_SCHEMA_VERSION:
        raise ExpertValidationError(
            f"Unsupported schema_version {schema_version!r} in '{root.name}' (expected {EXPERT_SCHEMA_VERSION})."
        )

    expert_id = str(parsed.get("id", "")).strip()
    if not _EXPERT_ID_RE.fullmatch(expert_id):
        raise ExpertValidationError(
            f"Invalid expert id {expert_id!r} (must match [a-z0-9][a-z0-9_-]{{0,63}})."
        )

    name = str(parsed.get("name", "")).strip()
    if not name:
        raise ExpertValidationError(f"Expert '{expert_id}' must declare a non-empty 'name'.")

    version = str(parsed.get("version", "")).strip()
    try:
        parse_semver(version)
    except ValueError as exc:
        raise ExpertValidationError(f"Expert '{expert_id}' has invalid SemVer version: {exc}") from exc

    description = str(parsed.get("description", "")).strip()
    if not description:
        raise ExpertValidationError(f"Expert '{expert_id}' must declare a non-empty 'description'.")

    activation = str(parsed.get("activation", "explicit")).strip().lower()
    if activation != "explicit":
        raise ExpertValidationError(
            f"Expert '{expert_id}' must set activation='explicit' (got {activation!r}); automatic activation is prohibited."
        )

    instructions_rel = str(parsed.get("instructions") or "PROFILE.md").strip()
    try:
        instructions_path = confine_path(root, instructions_rel)
    except PermissionError as exc:
        raise ExpertValidationError(f"Expert '{expert_id}' instructions path invalid: {exc}") from exc
    if not instructions_path.is_file():
        raise ExpertValidationError(
            f"Expert '{expert_id}' instructions file '{instructions_rel}' not found."
        )
    instructions_text = instructions_path.read_text(encoding="utf-8")
    try:
        assert_no_secrets(instructions_text, context=f"expert:{expert_id}:{instructions_rel}")
    except ValueError as exc:
        raise ExpertValidationError(str(exc)) from exc

    icon_raw = parsed.get("icon")
    icon = str(icon_raw).strip() if isinstance(icon_raw, str) and icon_raw.strip() else None
    if icon and ("/" in icon or "\\" in icon or icon.lower().endswith((".svg", ".png", ".webp", ".jpg"))):
        try:
            icon_path = confine_path(root, icon)
        except PermissionError as exc:
            raise ExpertValidationError(f"Expert '{expert_id}' icon path invalid: {exc}") from exc
        if not icon_path.is_file():
            raise ExpertValidationError(f"Expert '{expert_id}' icon file '{icon}' not found.")

    raw_tags = parsed.get("tags", ())
    tags = (
        tuple(str(t).strip() for t in raw_tags if str(t).strip())
        if isinstance(raw_tags, list)
        else ((str(raw_tags).strip(),) if isinstance(raw_tags, str) and raw_tags.strip() else ())
    )

    raw_deliverables = parsed.get("deliverables", ())
    deliverables = (
        tuple(str(d).strip() for d in raw_deliverables if str(d).strip())
        if isinstance(raw_deliverables, list)
        else ()
    )

    raw_deps = parsed.get("dependencies", ())
    if raw_deps is None:
        raw_deps = ()
    if not isinstance(raw_deps, (list, tuple)):
        raise ExpertValidationError(f"Expert '{expert_id}' field 'dependencies' must be a list.")

    deps: list[DependencySpec] = []
    seen_dep_keys: set[tuple[str, str]] = set()
    for item in raw_deps:
        if not isinstance(item, dict):
            raise ExpertValidationError(f"Each dependency in '{expert_id}' must be a mapping.")
        for dkey in item:
            if str(dkey).strip().lower() in _FORBIDDEN_MANIFEST_KEYS:
                raise ExpertValidationError(
                    f"Dependency in '{expert_id}' contains forbidden field '{dkey}'."
                )
        kind_raw = str(item.get("kind", "")).strip().lower()
        dep_id = str(item.get("id", "")).strip()
        level_raw = str(item.get("level", "required")).strip().lower()
        if kind_raw not in _VALID_KINDS:
            raise ExpertValidationError(f"Invalid dependency kind {kind_raw!r} in '{expert_id}'.")
        if not dep_id:
            raise ExpertValidationError(f"Dependency in '{expert_id}' missing 'id'.")
        if level_raw not in _VALID_LEVELS:
            raise ExpertValidationError(f"Invalid dependency level {level_raw!r} in '{expert_id}'.")
        ver_raw = item.get("version")
        dep_ver = str(ver_raw).strip() if isinstance(ver_raw, str) and ver_raw.strip() else None
        try:
            validate_constraint(dep_ver)
        except ValueError as exc:
            raise ExpertValidationError(f"Invalid version constraint in '{expert_id}' for '{dep_id}': {exc}") from exc
        feat_raw = item.get("feature")
        dep_feature = str(feat_raw).strip() if isinstance(feat_raw, str) and feat_raw.strip() else None
        src_raw = item.get("source")
        dep_source = str(src_raw).strip() if isinstance(src_raw, str) and src_raw.strip() else None

        pair = (kind_raw, dep_id)
        if pair in seen_dep_keys:
            raise ExpertValidationError(f"Duplicate dependency {kind_raw}:{dep_id} in '{expert_id}'.")
        seen_dep_keys.add(pair)
        kind_typed: ResourceKind = kind_raw  # type: ignore[assignment]
        level_typed: DependencyLevel = level_raw  # type: ignore[assignment]
        deps.append(
            DependencySpec(
                kind=kind_typed,
                id=dep_id,
                version=dep_ver,
                level=level_typed,
                feature=dep_feature,
                source=dep_source,
            )
        )

    return ExpertManifest(
        schema_version=EXPERT_SCHEMA_VERSION,
        id=expert_id,
        name=name,
        version=version,
        description=description,
        instructions=instructions_rel,
        activation="explicit",
        tags=tags,
        icon=icon,
        deliverables=deliverables,
        dependencies=tuple(deps),
        source_scope=scope,
        directory=root,
    )
