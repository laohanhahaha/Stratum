"""Progressive-disclosure Skill discovery, YAML frontmatter parsing, and L1/L2/L3 loading."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from stratum.text_search import BM25CapabilityIndex, CapabilityMetadata

SkillSourceScope = Literal["project", "user", "custom"]

BUNDLED_RESOURCE_DIRS = ("references", "templates", "scripts", "assets")


@dataclass(frozen=True, slots=True)
class SkillMetadata:
    """Level 1 metadata loaded at session startup (~25 tokens per skill in Zone B)."""

    name: str
    description: str
    skill_dir: Path
    skill_file: Path
    scope: SkillSourceScope
    tags: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    version: str | None = None


@dataclass(frozen=True, slots=True)
class SkillLoadDiagnostic:
    path: Path
    message: str


@dataclass(frozen=True, slots=True)
class LoadedSkill:
    """Level 2 full skill instructions loaded on demand into Zone C."""

    metadata: SkillMetadata
    instructions: str


@dataclass(slots=True)
class _ParsedFrontmatter:
    fields: dict[str, str | list[str]] = field(default_factory=dict)
    body: str = ""


def _parse_frontmatter(raw_text: str) -> _ParsedFrontmatter:
    """
    Zero-dependency YAML frontmatter parser supporting scalar key: value pairs,
    quoted strings, inline lists (`[a, b]`), and simple `- item` list blocks.
    """
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return _ParsedFrontmatter(fields={}, body=raw_text.strip())

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx < 0:
        return _ParsedFrontmatter(fields={}, body=raw_text.strip())

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()
    fields: dict[str, str | list[str]] = {}

    current_list_key: str | None = None
    for raw_line in fm_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            item = stripped[2:].strip().strip("'\"")
            existing = fields.setdefault(current_list_key, [])
            if isinstance(existing, list) and item:
                existing.append(item)
            continue

        current_list_key = None
        if ":" not in stripped:
            continue
        key, _, val = stripped.partition(":")
        key = key.strip().lower()
        val = val.strip()
        if not val:
            fields[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [p.strip().strip("'\"") for p in inner.split(",") if p.strip()] if inner else []
            fields[key] = items
        else:
            fields[key] = val.strip("'\"")

    return _ParsedFrontmatter(fields=fields, body=body)


def _discover_bundled_resources(skill_dir: Path) -> tuple[str, ...]:
    found: list[str] = []
    for sub in BUNDLED_RESOURCE_DIRS:
        sub_dir = skill_dir / sub
        if not sub_dir.is_dir():
            continue
        for file_path in sorted(sub_dir.rglob("*")):
            if file_path.is_file():
                found.append(file_path.relative_to(skill_dir).as_posix())
    return tuple(found)


class SkillRegistry:
    """
    Discovers SKILL.md manifests across roots with deterministic priority (project > user).
    - Level 1 (`render_catalog`): compact name+description list frozen into Zone B (Semi-Static).
    - Level 2 (`load_skill`): reads full SKILL.md markdown body on demand into Zone C.
    - Level 3 (`read_resource`): reads bundled reference/template files with strict path confinement.
    """

    def __init__(
        self,
        skills: dict[str, SkillMetadata] | None = None,
        diagnostics: Sequence[SkillLoadDiagnostic] = (),
    ) -> None:
        self._skills: dict[str, SkillMetadata] = dict(skills) if skills else {}
        self.diagnostics: tuple[SkillLoadDiagnostic, ...] = tuple(diagnostics)

    @classmethod
    def discover(
        cls,
        cwd: Path,
        *,
        user_skills_dir: Path | None = None,
        extra_dirs: Sequence[Path] = (),
    ) -> SkillRegistry:
        """
        Scan roots in lowest-to-highest precedence so project skills override user skills
        when sharing the same `name`.
        """
        roots: list[tuple[Path, SkillSourceScope]] = []
        default_user_dir = user_skills_dir if user_skills_dir is not None else (Path.home() / ".stratum" / "skills")
        roots.append((default_user_dir, "user"))
        for extra in extra_dirs:
            roots.append((extra, "custom"))
        roots.append((cwd.resolve() / ".stratum" / "skills", "project"))

        discovered: dict[str, SkillMetadata] = {}
        diagnostics: list[SkillLoadDiagnostic] = []

        for root_dir, scope in roots:
            if not root_dir.is_dir():
                continue
            for skill_file in sorted(root_dir.glob("*/SKILL.md")):
                if not skill_file.is_file():
                    continue
                try:
                    raw = skill_file.read_text(encoding="utf-8")
                except OSError as exc:
                    diagnostics.append(SkillLoadDiagnostic(skill_file, f"Failed to read: {exc}"))
                    continue

                parsed = _parse_frontmatter(raw)
                name_val = parsed.fields.get("name")
                desc_val = parsed.fields.get("description")
                name = name_val.strip() if isinstance(name_val, str) else ""
                desc = desc_val.strip() if isinstance(desc_val, str) else ""
                if not name or not desc:
                    diagnostics.append(
                        SkillLoadDiagnostic(skill_file, "Frontmatter must define non-empty 'name' and 'description'.")
                    )
                    continue

                raw_tags = parsed.fields.get("tags")
                tags = tuple(raw_tags) if isinstance(raw_tags, list) else ((raw_tags,) if isinstance(raw_tags, str) and raw_tags else ())
                raw_version = parsed.fields.get("version")
                version = raw_version.strip() if isinstance(raw_version, str) and raw_version.strip() else None
                skill_dir = skill_file.parent.resolve()
                discovered[name] = SkillMetadata(
                    name=name,
                    description=desc,
                    skill_dir=skill_dir,
                    skill_file=skill_file.resolve(),
                    scope=scope,
                    tags=tags,
                    resources=_discover_bundled_resources(skill_dir),
                    version=version,
                )

        return cls(skills=discovered, diagnostics=diagnostics)

    def __len__(self) -> int:
        return len(self._skills)

    def list_skills(self) -> list[SkillMetadata]:
        return [self._skills[name] for name in sorted(self._skills)]

    def get(self, name: str) -> SkillMetadata | None:
        return self._skills.get(name)

    def refresh_from(self, other: SkillRegistry) -> None:
        """Replace discovered metadata in-place so existing skill tools see newly installed skills."""
        self._skills = dict(other._skills)
        self.diagnostics = other.diagnostics

    def search(self, query: str, *, limit: int | None = None) -> list[SkillMetadata]:
        """Rank matching skills locally using the shared weighted BM25 capability index."""
        items = [
            CapabilityMetadata(
                name=meta.name,
                description=meta.description,
                keywords=meta.tags,
            )
            for meta in self.list_skills()
        ]
        index = BM25CapabilityIndex(items)
        return [self._skills[name] for _score, name in index.search(query, limit=limit)]

    def render_catalog(self) -> str:
        """
        Render deterministic, compact Level 1 skill catalog for Zone B (Semi-Static).
        Sorted by name so prompt prefix remains byte-identical across turns.
        """
        skills = self.list_skills()
        if not skills:
            return ""
        lines = [
            "# Available Skills (Progressive Disclosure)",
            "Only metadata is preloaded below. When a task matches a skill, call `skill_load(name)` "
            "to load its full instructions, and `skill_read_resource(name, path)` only if bundled references are needed.",
        ]
        for s in skills:
            res_hint = f" [{len(s.resources)} bundled files]" if s.resources else ""
            lines.append(f"- `{s.name}`: {s.description}{res_hint}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> LoadedSkill:
        """Level 2: read full SKILL.md instructions on demand."""
        meta = self._skills.get(name)
        if meta is None:
            available = ", ".join(sorted(self._skills)) or "(none)"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}")
        raw = meta.skill_file.read_text(encoding="utf-8")
        parsed = _parse_frontmatter(raw)
        return LoadedSkill(metadata=meta, instructions=parsed.body)

    def read_resource(self, name: str, resource_path: str) -> tuple[str, str]:
        """Level 3: read a bundled file inside the skill directory with strict path confinement."""
        meta = self._skills.get(name)
        if meta is None:
            raise KeyError(f"Unknown skill '{name}'.")
        rel = resource_path.strip().lstrip("/\\")
        if not rel:
            raise ValueError("resource_path must be non-empty.")

        abs_target = (meta.skill_dir / rel).resolve()
        try:
            normalized_rel = abs_target.relative_to(meta.skill_dir).as_posix()
        except ValueError as exc:
            raise PermissionError(
                f"Resource path '{resource_path}' escapes skill directory for '{name}'."
            ) from exc

        if not abs_target.exists() or not abs_target.is_file():
            raise FileNotFoundError(f"Resource '{normalized_rel}' not found in skill '{name}'.")
        return normalized_rel, abs_target.read_text(encoding="utf-8")
