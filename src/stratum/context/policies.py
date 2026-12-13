"""Kernel extension points for domain-specific context contribution and compaction summarization."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from stratum.ai.types import LLMMessage
from stratum.session.entries import SessionEntry

if TYPE_CHECKING:
    from stratum.session.store import SessionManager

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context compaction assistant for an autonomous agent. "
    "Summarize the serialized conversation accurately without continuing it. "
    "Preserve goals, hard constraints, verified facts, failed approaches, key decisions, "
    "artifact identifiers, error messages, and concrete next steps."
)

SUMMARY_TEMPLATE_INSTRUCTIONS = """Produce a concise, structured summary using these exact sections:

## Goal
## Constraints & Preferences
## Progress
### Done
### In Progress
### Blocked
## Key Decisions
## Tried & Failed
## Next Steps
## Critical Context"""

REQUIRED_WORKING_MEMORY_SECTIONS: tuple[str, ...] = (
    "## Goal",
    "## Progress",
    "## Next Steps",
)


class SummaryPolicy(Protocol):
    """Domain policy customizing compaction & branch summary prompts, state extraction, and validation."""

    @property
    def name(self) -> str: ...

    @property
    def system_prompt(self) -> str: ...

    def extract_state(
        self,
        messages: Sequence[LLMMessage],
        previous_details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def build_history_prompt(
        self,
        transcript: str,
        *,
        previous_summary: str | None = None,
        state: Mapping[str, Any] | None = None,
        custom_instructions: str | None = None,
    ) -> str: ...

    def build_turn_prefix_prompt(
        self,
        prefix_transcript: str,
        *,
        target_tokens: int,
        state: Mapping[str, Any] | None = None,
        custom_instructions: str | None = None,
    ) -> str: ...

    def build_branch_prompt(
        self,
        transcript: str,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> str: ...

    def finalize_summary(
        self,
        summary: str,
        state: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class DefaultSummaryPolicy:
    """Domain-neutral Kernel summary policy with zero coding/file assumptions."""

    name: str = "default"
    system_prompt: str = SUMMARIZATION_SYSTEM_PROMPT
    template_instructions: str = SUMMARY_TEMPLATE_INSTRUCTIONS
    required_sections: tuple[str, ...] = REQUIRED_WORKING_MEMORY_SECTIONS

    def extract_state(
        self,
        messages: Sequence[LLMMessage],
        previous_details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del messages, previous_details
        return {}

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
            "Summarize the following agent conversation.\n\n"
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
            "Group related artifact identifiers and outcomes. Omit verbose raw outputs and turn-by-turn narration."
        )

    def build_branch_prompt(
        self,
        transcript: str,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> str:
        del state
        return (
            "Summarize the work performed on the abandoned session branch below so the agent "
            "continuing from another branch knows what was tried, learned, or changed.\n\n"
            f"<abandoned_branch>\n{transcript}\n</abandoned_branch>\n\n"
            f"{self.template_instructions}"
        )

    def finalize_summary(
        self,
        summary: str,
        state: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        del state
        cleaned = summary.strip()
        missing_sections = [sec for sec in self.required_sections if sec not in cleaned]
        return cleaned, {
            "validation": {
                "missing_sections": missing_sections,
                "repaired": False,
            }
        }


DEFAULT_SUMMARY_POLICY = DefaultSummaryPolicy()


@runtime_checkable
class HistoryContributor(Protocol):
    """Carry protocol records needed by the retained tail across a compaction boundary."""

    def retain_messages(self, session: SessionManager, first_kept: str) -> list[dict[str, Any]]: ...

    def restore_messages(self, definitions: list[dict[str, Any]], available: Collection[str] | None) -> list[LLMMessage]: ...


class ContextContributor(Protocol):
    """Domain contributor for frozen Zone B prefix blocks, post-compaction addenda, and telemetry."""

    name: str

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]: ...

    def refresh(self, session: SessionManager) -> None: ...

    def post_compaction_token_budget(self) -> int: ...

    async def build_post_compaction_details(
        self,
        branch: Sequence[SessionEntry],
        cwd: Path,
        compaction_details: Mapping[str, Any],
    ) -> dict[str, Any]: ...

    def render_post_compaction_blocks(
        self,
        details: Mapping[str, Any],
        *,
        available_tools: Collection[str] = (),
    ) -> list[str]: ...

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]: ...


class BaseContextContributor:
    """Convenience base class with no-op defaults for domain ContextContributors."""

    name: str = "unnamed_contributor"

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        del session, force_refresh, query_hints
        return []

    def refresh(self, session: SessionManager) -> None:
        del session

    def post_compaction_token_budget(self) -> int:
        return 0

    async def build_post_compaction_details(
        self,
        branch: Sequence[SessionEntry],
        cwd: Path,
        compaction_details: Mapping[str, Any],
    ) -> dict[str, Any]:
        del branch, cwd, compaction_details
        return {}

    def render_post_compaction_blocks(
        self,
        details: Mapping[str, Any],
        *,
        available_tools: Collection[str] = (),
    ) -> list[str]:
        del details, available_tools
        return []

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        del session
        return {}
