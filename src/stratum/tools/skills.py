"""On-demand progressive Skill loading tools (Level 2 instructions + Level 3 bundled resources)."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from stratum.agent.types import AgentToolResult
from stratum.skills.loader import SkillRegistry

from .base import truncate_output


class SkillLoadTool:
    name = "skill_load"
    side_effect = "read_only"
    description = (
        "Load the full Level 2 instructions for a discovered Skill by name, along with its list "
        "of bundled Level 3 resource files (references, templates, scripts)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Exact skill name from the Available Skills catalog.",
            },
        },
        "required": ["name"],
    }

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        name = str(args.get("name", "")).strip()
        if not name:
            return AgentToolResult.text("Missing required argument 'name'.", is_error=True)

        try:
            loaded = self.registry.load_skill(name)
        except KeyError as exc:
            return AgentToolResult.text(str(exc), is_error=True)
        except OSError as exc:
            return AgentToolResult.text(f"Failed to read skill '{name}': {exc}", is_error=True)

        meta = loaded.metadata
        sections = [
            f"# Skill: {meta.name} ({meta.scope})",
            f"Description: {meta.description}",
            "",
            loaded.instructions,
        ]
        if meta.resources:
            res_lines = "\n".join(f"- `{r}`" for r in meta.resources)
            sections.extend(
                [
                    "",
                    "## Bundled Resources (call `skill_read_resource` only when needed)",
                    res_lines,
                ]
            )

        output, truncated = truncate_output("\n".join(sections))
        return AgentToolResult.text(
            output,
            details={
                "op": "skill_load",
                "skill_name": meta.name,
                "scope": meta.scope,
                "resources": list(meta.resources),
                "truncated": truncated,
            },
        )


class SkillReadResourceTool:
    name = "skill_read_resource"
    side_effect = "read_only"
    description = (
        "Read a bundled Level 3 resource file (e.g. 'references/checklist.md') belonging to a Skill. "
        "Access is strictly confined inside the skill's directory."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill name."},
            "path": {
                "type": "string",
                "description": "Relative resource path listed by skill_load (e.g. 'references/guide.md').",
            },
        },
        "required": ["name", "path"],
    }

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        name = str(args.get("name", "")).strip()
        rel_path = str(args.get("path", "")).strip()
        if not name or not rel_path:
            return AgentToolResult.text("Both 'name' and 'path' are required.", is_error=True)

        try:
            norm_rel, content = self.registry.read_resource(name, rel_path)
        except (KeyError, ValueError, PermissionError, FileNotFoundError, OSError) as exc:
            return AgentToolResult.text(str(exc), is_error=True)

        output, truncated = truncate_output(f"# Skill Resource: {name}/{norm_rel}\n\n{content}")
        return AgentToolResult.text(
            output,
            details={
                "op": "skill_read_resource",
                "skill_name": name,
                "resource_path": norm_rel,
                "truncated": truncated,
            },
        )
