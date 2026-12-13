"""RepoMap context contributor plugin (Tree-sitter + PageRank) decoupled from Kernel ContextEngine."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from stratum.ai.types import UserMessage
from stratum.codeintel.repo_map import build_repo_map
from stratum.context.file_tracker import FileVersionTracker
from stratum.context.policies import BaseContextContributor
from stratum.session.entries import MessageEntry, SessionEntry
from stratum.session.store import SessionManager

from .base import BasePlugin, PluginAssemblyContext


class RepoMapContributor(BaseContextContributor):
    """
    Coding-domain ContextContributor that:
    - Computes and freezes the opening RepoMap in Zone B (Prefix Freeze cache invariant).
    - Reserves token budget and refreshes a focus-weighted RepoMap during compaction.
    - Renders the `<repository_map>` addendum only when this contributor is installed.
    """

    name = "repo_map"

    def __init__(
        self,
        *,
        max_tokens: int = 1_200,
        refresh_on_compaction: bool = True,
    ) -> None:
        self.max_tokens = max_tokens
        self.refresh_on_compaction = refresh_on_compaction
        self._frozen_repo_map: str | None = None

    @property
    def frozen_text(self) -> str | None:
        return self._frozen_repo_map

    def zone_b_blocks(
        self,
        session: SessionManager,
        *,
        force_refresh: bool = False,
        query_hints: Sequence[str] = (),
    ) -> list[str]:
        if self._frozen_repo_map is None or force_refresh:
            cwd = Path(session.header.cwd)
            if cwd.exists():
                branch = session.get_branch()
                tracker = FileVersionTracker.from_branch(branch)
                focus = tracker.read_paths()
                hints = list(query_hints)
                if not hints:
                    for entry in branch:
                        if (
                            isinstance(entry, MessageEntry)
                            and isinstance(entry.message, UserMessage)
                            and entry.message.text.strip()
                        ):
                            hints.append(entry.message.text)
                            break
                res = build_repo_map(
                    cwd,
                    max_tokens=self.max_tokens,
                    focus_files=focus,
                    query_hints=hints,
                )
                self._frozen_repo_map = res.text
        return [self._frozen_repo_map] if self._frozen_repo_map else []

    def refresh(self, session: SessionManager) -> None:
        self.zone_b_blocks(session, force_refresh=True)

    def post_compaction_token_budget(self) -> int:
        return self.max_tokens if self.refresh_on_compaction else 0

    async def build_post_compaction_details(
        self,
        branch: Sequence[SessionEntry],
        cwd: Path,
        compaction_details: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not self.refresh_on_compaction or not cwd.exists():
            return {}
        tracker = FileVersionTracker.from_branch(branch)
        read_list = compaction_details.get("read_files")
        mod_list = compaction_details.get("modified_files")
        raw_focus = [
            *(mod_list if isinstance(mod_list, list) else ()),
            *tracker.modified_paths(),
            *(read_list if isinstance(read_list, list) else ()),
            *tracker.read_paths(),
        ]
        focus = list(dict.fromkeys(str(path) for path in raw_focus if path))
        rmap = await asyncio.to_thread(build_repo_map, cwd, max_tokens=self.max_tokens, focus_files=focus)
        if rmap.files_indexed <= 0:
            return {}
        return {
            "repo_map": rmap.text,
            "repo_map_tokens": rmap.estimated_tokens,
            "repo_map_focus_files": focus[:20],
        }

    def render_post_compaction_blocks(
        self,
        details: Mapping[str, Any],
        *,
        available_tools: Collection[str] = (),
    ) -> list[str]:
        del available_tools
        refreshed_map = details.get("repo_map")
        if isinstance(refreshed_map, str) and refreshed_map.strip():
            return [
                "Updated repository map (refreshed programmatically at compaction and focused on active files):\n\n"
                f"<repository_map>\n{refreshed_map.strip()}\n</repository_map>"
            ]
        return []

    def collect_diagnostics(self, session: SessionManager) -> dict[str, Any]:
        del session
        return {"repo_map_injected": self._frozen_repo_map is not None}


class RepoMapPlugin(BasePlugin):
    """Installs RepoMapContributor into ContextEngine for Zone B + post-compaction refresh."""

    name = "repo_map"

    def __init__(
        self,
        *,
        max_tokens: int = 1_200,
        refresh_on_compaction: bool = True,
    ) -> None:
        self.max_tokens = max_tokens
        self.refresh_on_compaction = refresh_on_compaction

    def install(self, ctx: PluginAssemblyContext) -> None:
        ctx.add_context_contributor(
            RepoMapContributor(
                max_tokens=self.max_tokens,
                refresh_on_compaction=self.refresh_on_compaction,
            ),
            replace=True,
        )
