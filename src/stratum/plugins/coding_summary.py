"""Coding-domain compaction summary policy and file version tracking contributor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from stratum.ai.types import AssistantMessage, LLMMessage, ToolResultMessage
from stratum.context.file_tracker import FileVersionTracker
from stratum.context.policies import (
    REQUIRED_WORKING_MEMORY_SECTIONS,
    SUMMARY_TEMPLATE_INSTRUCTIONS,
    BaseContextContributor,
)
from stratum.session.store import SessionManager

from .base import BasePlugin, PluginAssemblyContext

CODING_SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context compaction assistant for a coding agent. "
    "Summarize the serialized conversation accurately without continuing it. "
    "Preserve goals, hard constraints, verified facts, failed approaches, key decisions, "
    "file paths, symbol names, error messages, and concrete next steps."
)


@dataclass(slots=True)
class FileOperations:
    read_files: set[str] = field(default_factory=set)
    modified_files: set[str] = field(default_factory=set)

    def sorted_read_only(self) -> list[str]:
        return sorted(self.read_files - self.modified_files)

    def sorted_modified(self) -> list[str]:
        return sorted(self.modified_files)

    def to_details(self) -> dict[str, list[str]]:
        return {
            "read_files": self.sorted_read_only(),
            "modified_files": self.sorted_modified(),
        }

    @classmethod
    def from_details(cls, details: Mapping[str, Any] | None) -> FileOperations:
        ops = cls()
        if not details:
            return ops
        read_list = details.get("read_files")
        mod_list = details.get("modified_files")
        if isinstance(read_list, list):
            ops.read_files.update(str(p) for p in read_list)
        if isinstance(mod_list, list):
            ops.modified_files.update(str(p) for p in mod_list)
        return ops


@dataclass(frozen=True, slots=True)
class WorkingMemoryValidation:
    missing_sections: tuple[str, ...]
    missing_modified_files: tuple[str, ...]
    repaired: bool


def extract_file_ops_from_messages(
    messages: Sequence[LLMMessage],
    *,
    seed: FileOperations | None = None,
) -> FileOperations:
    """Cumulatively extract read and modified file paths from tool calls and tool results."""
    ops = FileOperations(
        read_files=set(seed.read_files) if seed else set(),
        modified_files=set(seed.modified_files) if seed else set(),
    )
    for msg in messages:
        if isinstance(msg, AssistantMessage):
            for tc in msg.tool_calls:
                path = tc.arguments.get("path")
                if not isinstance(path, str) or not path.strip():
                    continue
                if tc.name == "read":
                    ops.read_files.add(path.strip())
                elif tc.name in ("write", "edit"):
                    ops.modified_files.add(path.strip())
        elif isinstance(msg, ToolResultMessage):
            path = msg.details.get("path")
            op = msg.details.get("op")
            if isinstance(path, str) and path.strip():
                if op == "read":
                    ops.read_files.add(path.strip())
                elif op in ("write", "edit"):
                    ops.modified_files.add(path.strip())
    return ops


def format_file_ops_section(file_ops: FileOperations) -> str:
    sections: list[str] = []
    read_only = file_ops.sorted_read_only()
    modified = file_ops.sorted_modified()
    if read_only:
        sections.append("<read-files>\n" + "\n".join(read_only) + "\n</read-files>")
    if modified:
        sections.append("<modified-files>\n" + "\n".join(modified) + "\n</modified-files>")
    return "\n\n".join(sections)


def validate_and_repair_summary(
    summary: str,
    file_ops: FileOperations,
) -> tuple[str, WorkingMemoryValidation]:
    """
    Verify that a coding compaction summary preserves required working-memory sections and
    every modified file path. Deterministically repairs missing file anchors if needed.
    """
    missing_sections = tuple(sec for sec in REQUIRED_WORKING_MEMORY_SECTIONS if sec not in summary)
    missing_modified = tuple(path for path in file_ops.sorted_modified() if path not in summary)

    repaired_summary = summary.strip()
    repaired = False

    file_section = format_file_ops_section(file_ops)
    if file_section and "<modified-files>" not in repaired_summary and "<read-files>" not in repaired_summary:
        repaired_summary = f"{repaired_summary}\n\n{file_section}".strip()
        repaired = bool(missing_modified)
    elif missing_modified:
        anchor_block = "<preserved-modified-files>\n" + "\n".join(missing_modified) + "\n</preserved-modified-files>"
        repaired_summary = f"{repaired_summary}\n\n{anchor_block}".strip()
        repaired = True

    validation = WorkingMemoryValidation(
        missing_sections=missing_sections,
        missing_modified_files=missing_modified,
        repaired=repaired,
    )
    return repaired_summary, validation


@dataclass(frozen=True, slots=True)
class CodingSummaryPolicy:
    """Coding-domain SummaryPolicy preserving cumulative read/modified file anchors."""

    name: str = "coding"
    system_prompt: str = CODING_SUMMARIZATION_SYSTEM_PROMPT
    template_instructions: str = SUMMARY_TEMPLATE_INSTRUCTIONS

    def extract_state(
        self,
        messages: Sequence[LLMMessage],
        previous_details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        seed = FileOperations.from_details(previous_details)
        ops = extract_file_ops_from_messages(messages, seed=seed)
        return ops.to_details()

    def build_history_prompt(
        self,
        transcript: str,
        *,
        previous_summary: str | None = None,
        state: Mapping[str, Any] | None = None,
        custom_instructions: str | None = None,
    ) -> str:
        del state
        extra = f"\n\nAdditional focus instructions from user:\n{custom_instructions}" if custom_instructions else ""
        if previous_summary:
            return (
                "Update the previous summary with the new conversation segment below.\n\n"
                f"<previous_summary>\n{previous_summary}\n</previous_summary>\n\n"
                f"<new_messages>\n{transcript}\n</new_messages>\n\n"
                f"{self.template_instructions}{extra}"
            )
        return (
            "Summarize the following coding agent conversation.\n\n"
            f"<conversation>\n{transcript}\n</conversation>\n\n"
            f"{self.template_instructions}{extra}"
        )

    def build_turn_prefix_prompt(
        self,
        prefix_transcript: str,
        *,
        target_tokens: int,
        state: Mapping[str, Any] | None = None,
        custom_instructions: str | None = None,
    ) -> str:
        del state
        extra = f"\n\nAdditional focus instructions from user:\n{custom_instructions}" if custom_instructions else ""
        return (
            "Summarize the early portion of this ongoing turn for an agent that will see the recent messages.\n\n"
            f"<turn_prefix>\n{prefix_transcript}\n</turn_prefix>{extra}\n\n"
            f"Write at most {target_tokens} tokens in concise bullets. Start with the original user goal, hard constraints "
            "and completion criteria. Then give verified progress, failed approaches, blockers and next steps. "
            "Group related file paths and symbols. Omit code listings, logs and turn-by-turn narration."
        )

    def build_branch_prompt(
        self,
        transcript: str,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> str:
        del state
        return (
            "Summarize the work performed on the abandoned session branch below so the coding agent "
            "continuing from another branch knows what was tried, learned, or modified.\n\n"
            f"<abandoned_branch>\n{transcript}\n</abandoned_branch>\n\n"
            f"{self.template_instructions}"
        )

    def finalize_summary(
        self,
        summary: str,
        state: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        file_ops = FileOperations.from_details(state)
        final_summary, validation = validate_and_repair_summary(summary, file_ops)
        return final_summary, {
            **file_ops.to_details(),
            "validation": {
                "missing_sections": list(validation.missing_sections),
                "missing_modified_files": list(validation.missing_modified_files),
                "repaired": validation.repaired,
            },
        }


CODING_SUMMARY_POLICY = CodingSummaryPolicy()


class FileTrackingContributor(BaseContextContributor):
    """Coding-domain context telemetry contributor reporting tracked/modified/stale file metrics."""

    name = "file_tracking"

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        tracker = FileVersionTracker.from_branch(session.get_branch())
        return {
            "tracked_files": len(tracker.files),
            "modified_files": tuple(tracker.modified_paths()),
            "stale_read_count": len(tracker.find_stale_reads()),
        }


class CodingSummaryPlugin(BasePlugin):
    """Installs CodingSummaryPolicy and FileTrackingContributor into the session context."""

    name = "coding_summary"

    def __init__(
        self,
        *,
        policy: CodingSummaryPolicy | None = None,
        include_file_tracking: bool = True,
    ) -> None:
        self.policy = policy or CODING_SUMMARY_POLICY
        self.include_file_tracking = include_file_tracking

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.set_summary_policy(self.policy)
        if self.include_file_tracking:
            ctx.add_context_contributor(FileTrackingContributor())
