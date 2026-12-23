"""Expert catalog discovery, validation, import/export, creation, uninstall, and explicit @mention parsing."""

from __future__ import annotations

import re
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from stratum.resources.manager import ResourceManager
from stratum.resources.models import DependencyReport, DependencySpec, InstallPlan
from stratum.resources.security import confine_path

from .models import (
    EXPERT_SCHEMA_VERSION,
    ExpertManifest,
    ExpertScope,
    ExpertValidationError,
    validate_expert_directory,
)

# Only match an explicit leading `@<token>` at the very start of direct user input.
# Quoted lines (`> @name`), prose mentions (`找建筑设计师` / `参考 @建筑设计师`), and code blocks never match.
_LEADING_EXPERT_RE = re.compile(r"^@(?P<ref>[^\s@,;:\"'\(\)\[\]<>`]+)(?:\s+(?P<rest>.*))?$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ExpertLoadDiagnostic:
    path: Path
    message: str


@dataclass(frozen=True, slots=True)
class ExplicitExpertMention:
    """Result of parsing a host-level explicit leading `@expert` user directive."""

    raw_ref: str
    expert: ExpertManifest | None
    remaining_prompt: str
    ambiguous: tuple[ExpertManifest, ...] = ()


class ExpertManager:
    """
    Manages declarative Expert Profile packages across project, user, and optional extra roots.
    Project experts override user experts when sharing an `id`; duplicate display names require
    explicit disambiguation by `id`.
    """

    def __init__(
        self,
        cwd: Path,
        *,
        user_home: Path | None = None,
        extra_dirs: Sequence[Path] = (),
    ) -> None:
        self.cwd = Path(cwd).resolve()
        self.user_home = Path(user_home).resolve() if user_home is not None else Path.home()
        self.extra_dirs: tuple[Path, ...] = tuple(Path(p).resolve() for p in extra_dirs)
        self._experts: dict[str, ExpertManifest] = {}
        self.diagnostics: tuple[ExpertLoadDiagnostic, ...] = ()
        self.refresh()

    @property
    def project_experts_dir(self) -> Path:
        return self.cwd / ".stratum" / "experts"

    @property
    def user_experts_dir(self) -> Path:
        return self.user_home / ".stratum" / "experts"

    def refresh(self) -> list[ExpertManifest]:
        roots: list[tuple[Path, ExpertScope]] = []
        for extra in self.extra_dirs:
            roots.append((extra, "builtin"))
        roots.append((self.user_experts_dir, "user"))
        roots.append((self.project_experts_dir, "project"))

        discovered: dict[str, ExpertManifest] = {}
        diagnostics: list[ExpertLoadDiagnostic] = []

        for root_dir, scope in roots:
            if not root_dir.is_dir() or root_dir.is_symlink():
                continue
            for child in sorted(root_dir.iterdir()):
                if not child.is_dir() or child.is_symlink():
                    continue
                if not (child / "profile.yaml").is_file():
                    continue
                try:
                    manifest = validate_expert_directory(child, scope=scope)
                except ExpertValidationError as exc:
                    diagnostics.append(ExpertLoadDiagnostic(child, str(exc)))
                    continue
                discovered[manifest.id] = manifest

        self._experts = discovered
        self.diagnostics = tuple(diagnostics)
        return self.list_experts()

    def list_experts(self) -> list[ExpertManifest]:
        return [self._experts[eid] for eid in sorted(self._experts)]

    def get(self, expert_id: str) -> ExpertManifest | None:
        return self._experts.get(expert_id.strip())

    def resolve_explicit_ref(
        self, ref: str
    ) -> tuple[ExpertManifest | None, tuple[ExpertManifest, ...]]:
        """
        Resolve an explicit user reference (exact `id` first, then exact display `name`).
        Returns `(manifest, ())` on unique match, `(None, matches)` on ambiguous name collision,
        or `(None, ())` if not found.
        """
        cleaned = ref.strip()
        if not cleaned:
            return None, ()
        by_id = self._experts.get(cleaned)
        if by_id is not None:
            return by_id, ()
        folded = cleaned.casefold()
        by_name = [m for m in self.list_experts() if m.name.casefold() == folded]
        if len(by_name) == 1:
            return by_name[0], ()
        if len(by_name) > 1:
            return None, tuple(by_name)
        return None, ()

    def load_instructions(self, expert_id: str) -> str:
        manifest = self.get(expert_id)
        if manifest is None or manifest.directory is None:
            raise KeyError(f"Unknown expert '{expert_id}'.")
        path = confine_path(manifest.directory, manifest.instructions)
        return path.read_text(encoding="utf-8").strip()

    def check_dependencies(
        self, expert_id: str, resource_manager: ResourceManager
    ) -> DependencyReport:
        manifest = self.get(expert_id)
        if manifest is None:
            raise KeyError(f"Unknown expert '{expert_id}'.")
        return resource_manager.check_dependencies(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
        )

    def plan_dependencies(
        self,
        expert_id: str,
        resource_manager: ResourceManager,
        *,
        include_recommended: bool = True,
        include_optional: bool = False,
    ) -> InstallPlan:
        manifest = self.get(expert_id)
        if manifest is None:
            raise KeyError(f"Unknown expert '{expert_id}'.")
        return resource_manager.plan_install(
            manifest.dependencies,
            consumer_id=manifest.consumer_id,
            include_recommended=include_recommended,
            include_optional=include_optional,
        )

    def _target_root(self, scope: str) -> Path:
        if scope == "project":
            return self.project_experts_dir
        if scope == "user":
            return self.user_experts_dir
        raise ValueError(f"Unsupported writable expert scope: {scope!r}")

    def create_expert(
        self,
        *,
        expert_id: str,
        name: str,
        description: str,
        instructions_md: str,
        version: str = "1.0.0",
        tags: Sequence[str] = (),
        icon: str | None = None,
        deliverables: Sequence[str] = (),
        dependencies: Sequence[DependencySpec] = (),
        target_scope: str = "project",
        overwrite: bool = False,
    ) -> ExpertManifest:
        """Create and validate a new local expert package without bundling code or secrets."""
        root = self._target_root(target_scope)
        root.mkdir(parents=True, exist_ok=True)
        dest = confine_path(root, expert_id)
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Expert '{expert_id}' already exists in {target_scope} scope.")

        staging = root / f".staging-{uuid.uuid4().hex[:10]}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            manifest = ExpertManifest(
                schema_version=EXPERT_SCHEMA_VERSION,
                id=expert_id,
                name=name,
                version=version,
                description=description,
                instructions="PROFILE.md",
                activation="explicit",
                tags=tuple(tags),
                icon=icon,
                deliverables=tuple(deliverables),
                dependencies=tuple(dependencies),
                source_scope="project" if target_scope == "project" else "user",
            )
            (staging / "profile.yaml").write_text(manifest.to_yaml(), encoding="utf-8")
            (staging / "PROFILE.md").write_text(instructions_md.strip() + "\n", encoding="utf-8")
            # Validate staged package strictly before publishing.
            validate_expert_directory(
                staging, scope="project" if target_scope == "project" else "user"
            )
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(staging), str(dest))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        self.refresh()
        loaded = self.get(expert_id)
        if loaded is None:
            raise RuntimeError(f"Created expert '{expert_id}' failed to reload.")
        return loaded

    def import_expert(
        self,
        source_dir: Path,
        *,
        target_scope: str = "project",
        overwrite: bool = False,
    ) -> ExpertManifest:
        """Validate and import a local expert directory into project or user scope."""
        src = Path(source_dir).resolve()
        parsed = validate_expert_directory(src, scope="custom")
        root = self._target_root(target_scope)
        root.mkdir(parents=True, exist_ok=True)
        dest = confine_path(root, parsed.id)
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Expert '{parsed.id}' already exists in {target_scope} scope.")

        staging = root / f".staging-{uuid.uuid4().hex[:10]}"
        try:
            shutil.copytree(src, staging, symlinks=False)
            validate_expert_directory(
                staging, scope="project" if target_scope == "project" else "user"
            )
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(staging), str(dest))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        self.refresh()
        loaded = self.get(parsed.id)
        if loaded is None:
            raise RuntimeError(f"Imported expert '{parsed.id}' failed to reload.")
        return loaded

    def export_expert(self, expert_id: str, dest_dir: Path) -> Path:
        """Export only manifest, PROFILE.md, and optional icon (never bundled skills/code/secrets)."""
        manifest = self.get(expert_id)
        if manifest is None or manifest.directory is None:
            raise KeyError(f"Unknown expert '{expert_id}'.")
        # Re-validate source package before exporting to guarantee zero secrets or bundled code.
        validate_expert_directory(manifest.directory, scope=manifest.source_scope)
        out_root = Path(dest_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        target = confine_path(out_root, manifest.id)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        (target / "profile.yaml").write_text(manifest.to_yaml(), encoding="utf-8")
        instr_src = confine_path(manifest.directory, manifest.instructions)
        instr_dst = confine_path(target, manifest.instructions)
        instr_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(instr_src, instr_dst)
        if manifest.icon and ("/" in manifest.icon or "\\" in manifest.icon or manifest.icon.lower().endswith((".svg", ".png", ".webp", ".jpg"))):
            icon_src = confine_path(manifest.directory, manifest.icon)
            icon_dst = confine_path(target, manifest.icon)
            icon_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(icon_src, icon_dst)
        validate_expert_directory(target, scope="custom")
        return target

    def uninstall_expert(
        self, expert_id: str, resource_manager: ResourceManager
    ) -> list[str]:
        """
        Remove a locally installed expert directory and detach its consumer references.
        Never deletes shared or manually installed resources; returns newly unreferenced managed keys.
        """
        manifest = self.get(expert_id)
        if manifest is None:
            raise KeyError(f"Unknown expert '{expert_id}'.")
        if manifest.source_scope == "builtin":
            raise PermissionError(f"Built-in example expert '{expert_id}' cannot be deleted from disk.")
        if manifest.directory is not None and manifest.directory.is_dir():
            expected_root = self._target_root(manifest.source_scope)
            # Ensure target lies strictly inside the expected experts root.
            manifest.directory.resolve().relative_to(expected_root.resolve())
            shutil.rmtree(manifest.directory)
        self.refresh()
        # Preserve references for any remaining locally installed experts before detaching the uninstalled expert.
        for remaining in self.list_experts():
            if remaining.source_scope in ("project", "user") and remaining.id != manifest.id:
                resource_manager.register_consumer(remaining.consumer_id, remaining.dependencies)
        unreferenced = resource_manager.remove_consumer(manifest.consumer_id)
        return unreferenced


def parse_explicit_expert_command(
    raw_user_input: str, manager: ExpertManager
) -> ExplicitExpertMention | None:
    """
    Parse an explicit leading `@<id_or_name>` directive from direct user input ONLY.

    Security boundary:
    - Never call this on model output, tool results, document contents, or subagent messages.
    - Quoted text (`> @name`), fenced blocks, and ordinary chat mentioning an expert name
      without a leading `@` return `None`.
    """
    stripped = raw_user_input.strip()
    if not stripped.startswith("@"):
        return None
    match = _LEADING_EXPERT_RE.match(stripped)
    if match is None:
        return None
    ref = match.group("ref").strip()
    rest = (match.group("rest") or "").strip()
    expert, ambiguous = manager.resolve_explicit_ref(ref)
    if expert is None and not ambiguous:
        # Unknown `@token` (e.g. file path `@src/app.py` in Web UI) is NOT an expert switch.
        return None
    return ExplicitExpertMention(
        raw_ref=ref,
        expert=expert,
        remaining_prompt=rest,
        ambiguous=ambiguous,
    )
