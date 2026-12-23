"""Trusted resource catalog sources (local directory source with structure and digest verification)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from stratum.skills.loader import _parse_frontmatter

from .models import ResourceKind
from .security import (
    assert_no_secrets,
    compute_directory_sha256,
    compute_file_sha256,
    confine_path,
    validate_package_directory,
)
from .semver import parse_semver, satisfies


@dataclass(frozen=True, slots=True)
class ResourceCandidate:
    """Verified installable resource candidate offered by a trusted source."""

    kind: ResourceKind
    id: str
    version: str
    source_id: str
    description: str
    package_path: Path
    sha256: str
    permissions_required: tuple[str, ...] = ()
    manual_steps: tuple[str, ...] = ()
    mcp_template: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ResourceSource(Protocol):
    """Protocol for trusted resource catalogs (local directories or host-supplied registries)."""

    source_id: str

    def find(
        self,
        kind: ResourceKind,
        resource_id: str,
        *,
        version_constraint: str | None = None,
    ) -> list[ResourceCandidate]: ...

    def list_candidates(self) -> list[ResourceCandidate]: ...


class LocalDirectorySource:
    """
    Trusted local directory source supporting both explicit `catalog.json` and convention layout:
    - `<root>/skills/<id>/SKILL.md` or `<root>/skills/<id>/<version>/SKILL.md`
    - `<root>/mcp/<id>.json` or `<root>/mcp/<id>/<version>.json`
    - `<root>/plugins/<id>.json` or `<root>/plugins/<id>/<version>.json`

    Strictly validates directory boundaries, forbids symlinks/secrets/arbitrary install scripts,
    and checks SHA-256 digests when declared.
    """

    def __init__(self, source_id: str, root_dir: Path, *, offline: bool = False) -> None:
        self.source_id = source_id.strip()
        if not self.source_id:
            raise ValueError("source_id must be non-empty.")
        self.root_dir = Path(root_dir).resolve()
        self.offline = offline

    def _scan_skill_dir(
        self,
        skill_id: str,
        skill_dir: Path,
        *,
        expected_version: str | None = None,
        expected_sha256: str | None = None,
    ) -> ResourceCandidate | None:
        validate_package_directory(skill_dir, allow_python_files=False)
        skill_md = confine_path(skill_dir, "SKILL.md")
        if not skill_md.is_file():
            raise ValueError(f"Skill package '{skill_id}' missing SKILL.md.")
        raw = skill_md.read_text(encoding="utf-8")
        assert_no_secrets(raw, context=f"skill:{skill_id}:SKILL.md")
        parsed = _parse_frontmatter(raw)
        fm_name = parsed.fields.get("name")
        fm_desc = parsed.fields.get("description")
        fm_ver = parsed.fields.get("version")
        name = fm_name.strip() if isinstance(fm_name, str) else ""
        desc = fm_desc.strip() if isinstance(fm_desc, str) else ""
        if name != skill_id or not desc:
            raise ValueError(f"Skill package '{skill_id}' has mismatched name or empty description.")
        version = (
            fm_ver.strip()
            if isinstance(fm_ver, str) and fm_ver.strip()
            else (expected_version or "1.0.0")
        )
        # Ensure version is valid SemVer.
        parse_semver(version)
        digest = compute_directory_sha256(skill_dir)
        manifest_file = skill_dir / "manifest.json"
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            assert_no_secrets(manifest, context=f"skill:{skill_id}:manifest.json")
            declared = manifest.get("sha256")
            if isinstance(declared, str) and declared and declared != digest:
                raise ValueError(f"Integrity mismatch for skill '{skill_id}'@{version}.")
        if expected_sha256 and expected_sha256 != digest:
            raise ValueError(f"Catalog integrity mismatch for skill '{skill_id}'@{version}.")
        return ResourceCandidate(
            kind="skill",
            id=skill_id,
            version=version,
            source_id=self.source_id,
            description=desc,
            package_path=skill_dir.resolve(),
            sha256=digest,
            permissions_required=("skill_instructions_read",),
            metadata={"tags": parsed.fields.get("tags", [])},
        )

    def _scan_mcp_file(
        self,
        server_id: str,
        json_path: Path,
        *,
        expected_version: str | None = None,
        expected_sha256: str | None = None,
    ) -> ResourceCandidate:
        if json_path.is_symlink():
            raise PermissionError(f"MCP template cannot be a symlink: {json_path}")
        raw_text = json_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"MCP template '{server_id}' must be a JSON object.")
        assert_no_secrets(data, context=f"mcp:{server_id}")
        version = str(data.get("version") or expected_version or "1.0.0").strip()
        parse_semver(version)
        digest = compute_file_sha256(json_path)
        if expected_sha256 and expected_sha256 != digest:
            raise ValueError(f"Catalog integrity mismatch for MCP '{server_id}'@{version}.")
        transport = str(data.get("transport") or ("http" if data.get("url") else "stdio")).lower()
        auth_env_raw = data.get("auth_env")
        auth_env = (
            tuple(str(v).strip() for v in auth_env_raw if str(v).strip())
            if isinstance(auth_env_raw, list)
            else ()
        )
        manual_raw = data.get("manual_steps")
        manual_steps = (
            tuple(str(s).strip() for s in manual_raw if str(s).strip())
            if isinstance(manual_raw, list)
            else ()
        )
        perms: list[str] = [f"mcp_transport:{transport}"]
        for env_var in auth_env:
            perms.append(f"host_credential_env:{env_var}")
        template = {k: v for k, v in data.items() if k not in {"manual_steps", "sha256"}}
        template.setdefault("transport", transport)
        template["version"] = version
        return ResourceCandidate(
            kind="mcp",
            id=server_id,
            version=version,
            source_id=self.source_id,
            description=str(data.get("description", "")).strip() or f"MCP server '{server_id}'",
            package_path=json_path.resolve(),
            sha256=digest,
            permissions_required=tuple(perms),
            manual_steps=manual_steps,
            mcp_template=template,
            metadata={"auth_env": list(auth_env), "transport": transport},
        )

    def _scan_plugin_file(
        self,
        plugin_id: str,
        json_path: Path,
        *,
        expected_version: str | None = None,
        expected_sha256: str | None = None,
    ) -> ResourceCandidate:
        if json_path.is_symlink():
            raise PermissionError(f"Plugin descriptor cannot be a symlink: {json_path}")
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Plugin descriptor '{plugin_id}' must be a JSON object.")
        assert_no_secrets(data, context=f"plugin:{plugin_id}")
        version = str(data.get("version") or expected_version or "1.0.0").strip()
        parse_semver(version)
        digest = compute_file_sha256(json_path)
        if expected_sha256 and expected_sha256 != digest:
            raise ValueError(f"Catalog integrity mismatch for plugin '{plugin_id}'@{version}.")
        manual_raw = data.get("manual_steps")
        manual_steps = (
            tuple(str(s).strip() for s in manual_raw if str(s).strip())
            if isinstance(manual_raw, list)
            else (f"Register Python plugin '{plugin_id}' explicitly in host assembly.",)
        )
        return ResourceCandidate(
            kind="plugin",
            id=plugin_id,
            version=version,
            source_id=self.source_id,
            description=str(data.get("description", "")).strip() or f"Plugin '{plugin_id}'",
            package_path=json_path.resolve(),
            sha256=digest,
            permissions_required=("host_python_plugin_registration",),
            manual_steps=manual_steps,
            metadata={"module": data.get("module")},
        )

    def list_candidates(self) -> list[ResourceCandidate]:
        if self.offline or not self.root_dir.is_dir():
            return []
        candidates: list[ResourceCandidate] = []
        seen: set[tuple[str, str, str]] = set()

        catalog_file = self.root_dir / "catalog.json"
        if catalog_file.is_file() and not catalog_file.is_symlink():
            catalog = json.loads(catalog_file.read_text(encoding="utf-8"))
            assert_no_secrets(catalog, context=f"catalog:{self.source_id}")
            raw_entries = catalog.get("resources") if isinstance(catalog, dict) else None
            if isinstance(raw_entries, list):
                for item in raw_entries:
                    if not isinstance(item, dict):
                        continue
                    kind = item.get("kind")
                    rid = str(item.get("id", "")).strip()
                    rel_path = str(item.get("path", "")).strip()
                    if kind not in ("skill", "mcp", "plugin") or not rid or not rel_path:
                        continue
                    target = confine_path(self.root_dir, rel_path)
                    exp_ver = str(item["version"]).strip() if item.get("version") else None
                    exp_sha = str(item["sha256"]).strip() if item.get("sha256") else None
                    cand: ResourceCandidate | None = None
                    if kind == "skill":
                        cand = self._scan_skill_dir(rid, target, expected_version=exp_ver, expected_sha256=exp_sha)
                    elif kind == "mcp":
                        cand = self._scan_mcp_file(rid, target, expected_version=exp_ver, expected_sha256=exp_sha)
                    elif kind == "plugin":
                        cand = self._scan_plugin_file(rid, target, expected_version=exp_ver, expected_sha256=exp_sha)
                    if cand is not None:
                        key = (cand.kind, cand.id, cand.version)
                        if key not in seen:
                            seen.add(key)
                            candidates.append(cand)

        # Convention scan: skills/<id>/SKILL.md or skills/<id>/<version>/SKILL.md
        skills_root = self.root_dir / "skills"
        if skills_root.is_dir() and not skills_root.is_symlink():
            for child in sorted(skills_root.iterdir()):
                if not child.is_dir() or child.is_symlink():
                    continue
                if (child / "SKILL.md").is_file():
                    cand = self._scan_skill_dir(child.name, child)
                    if cand is not None and (cand.kind, cand.id, cand.version) not in seen:
                        seen.add((cand.kind, cand.id, cand.version))
                        candidates.append(cand)
                else:
                    for ver_dir in sorted(child.iterdir()):
                        if ver_dir.is_dir() and not ver_dir.is_symlink() and (ver_dir / "SKILL.md").is_file():
                            cand = self._scan_skill_dir(child.name, ver_dir, expected_version=ver_dir.name)
                            if cand is not None and (cand.kind, cand.id, cand.version) not in seen:
                                seen.add((cand.kind, cand.id, cand.version))
                                candidates.append(cand)

        # Convention scan: mcp/<id>.json or mcp/<id>/<version>.json
        mcp_root = self.root_dir / "mcp"
        if mcp_root.is_dir() and not mcp_root.is_symlink():
            for child in sorted(mcp_root.iterdir()):
                if child.is_symlink():
                    continue
                if child.is_file() and child.suffix.lower() == ".json":
                    cand = self._scan_mcp_file(child.stem, child)
                    if (cand.kind, cand.id, cand.version) not in seen:
                        seen.add((cand.kind, cand.id, cand.version))
                        candidates.append(cand)
                elif child.is_dir():
                    for ver_file in sorted(child.glob("*.json")):
                        if ver_file.is_file() and not ver_file.is_symlink():
                            cand = self._scan_mcp_file(child.name, ver_file, expected_version=ver_file.stem)
                            if (cand.kind, cand.id, cand.version) not in seen:
                                seen.add((cand.kind, cand.id, cand.version))
                                candidates.append(cand)

        # Convention scan: plugins/<id>.json
        plugins_root = self.root_dir / "plugins"
        if plugins_root.is_dir() and not plugins_root.is_symlink():
            for child in sorted(plugins_root.glob("*.json")):
                if child.is_file() and not child.is_symlink():
                    cand = self._scan_plugin_file(child.stem, child)
                    if (cand.kind, cand.id, cand.version) not in seen:
                        seen.add((cand.kind, cand.id, cand.version))
                        candidates.append(cand)

        return candidates

    def find(
        self,
        kind: ResourceKind,
        resource_id: str,
        *,
        version_constraint: str | None = None,
    ) -> list[ResourceCandidate]:
        matches = [
            cand
            for cand in self.list_candidates()
            if cand.kind == kind
            and cand.id == resource_id
            and satisfies(cand.version, version_constraint)
        ]
        matches.sort(key=lambda c: parse_semver(c.version), reverse=True)
        return matches
