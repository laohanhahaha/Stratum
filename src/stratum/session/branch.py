"""Domain-agnostic branch summarization when navigating across session tree branches."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from stratum.ai.registry import DEFAULT_REGISTRY, ProviderRegistry
from stratum.ai.types import LLMMessage, LLMRequest, ModelSpec, SystemBlock, UserMessage
from stratum.context.compaction import serialize_conversation
from stratum.context.policies import DEFAULT_SUMMARY_POLICY, SummaryPolicy
from stratum.context.token_counter import estimate_message_tokens

from .entries import BranchSummaryEntry, MessageEntry
from .store import SessionManager


@dataclass(slots=True)
class BranchSummaryPreparation:
    old_leaf_id: str
    target_id: str
    common_ancestor_id: str | None
    messages: list[LLMMessage]
    domain_state: dict[str, Any] = field(default_factory=dict)


def prepare_branch_summary(
    session: SessionManager,
    old_leaf_id: str,
    target_id: str,
    *,
    token_budget: int = 24_000,
    policy: SummaryPolicy | None = None,
) -> BranchSummaryPreparation | None:
    """Collect messages from the abandoned branch strictly after the common ancestor, within budget."""
    if old_leaf_id == target_id:
        return None

    active_policy = policy or DEFAULT_SUMMARY_POLICY
    common_ancestor_id = session.find_common_ancestor(old_leaf_id, target_id)
    old_branch = session.get_branch(old_leaf_id)

    if common_ancestor_id is not None:
        ancestor_idx = next(
            (i for i, e in enumerate(old_branch) if e.id == common_ancestor_id),
            -1,
        )
        abandoned_entries = old_branch[ancestor_idx + 1 :] if ancestor_idx >= 0 else old_branch
    else:
        abandoned_entries = old_branch

    if not abandoned_entries:
        return None

    # Walk newest-first so we preserve the latest findings if budget is tight
    selected: list[LLMMessage] = []
    used_tokens = 0
    for entry in reversed(abandoned_entries):
        if isinstance(entry, MessageEntry):
            est = estimate_message_tokens(entry.message)
            if selected and used_tokens + est > token_budget:
                break
            selected.append(entry.message)
            used_tokens += est
        elif isinstance(entry, BranchSummaryEntry):
            msg = UserMessage(content=f"<branch_summary>\n{entry.summary}\n</branch_summary>")
            est = estimate_message_tokens(msg)
            if selected and used_tokens + est > token_budget:
                break
            selected.append(msg)
            used_tokens += est

    if not selected:
        return None

    selected.reverse()
    domain_state = active_policy.extract_state(selected)
    return BranchSummaryPreparation(
        old_leaf_id=old_leaf_id,
        target_id=target_id,
        common_ancestor_id=common_ancestor_id,
        messages=selected,
        domain_state=domain_state,
    )


async def summarize_and_navigate(
    session: SessionManager,
    target_id: str,
    *,
    model: ModelSpec,
    registry: ProviderRegistry = DEFAULT_REGISTRY,
    api_key: str | None = None,
    summarize: bool = True,
    token_budget: int = 24_000,
    max_output_tokens: int = 3_072,
    cancel_event: asyncio.Event | None = None,
    policy: SummaryPolicy | None = None,
) -> BranchSummaryEntry | None:
    """Navigate session head to target_id and optionally inject a summary of the left branch."""
    active_policy = policy or DEFAULT_SUMMARY_POLICY
    old_leaf_id = session.leaf_id
    prep = (
        prepare_branch_summary(
            session,
            old_leaf_id,
            target_id,
            token_budget=token_budget,
            policy=active_policy,
        )
        if summarize and old_leaf_id is not None
        else None
    )

    session.navigate(target_id)
    if prep is None:
        return None

    transcript = serialize_conversation(prep.messages)
    prompt = active_policy.build_branch_prompt(transcript, state=prep.domain_state)
    request = LLMRequest(
        model=model,
        system_blocks=[SystemBlock(text=active_policy.system_prompt)],
        messages=[UserMessage(content=prompt)],
        cache_retention="none",
        max_output_tokens=min(max_output_tokens, model.max_output_tokens),
    )
    stream = registry.stream(request, api_key=api_key, cancel_event=cancel_event)
    msg = await stream.result()
    if msg.stop_reason in ("error", "aborted"):
        raise RuntimeError(msg.error_message or f"Branch summarization failed ({msg.stop_reason})")

    summary_text, policy_details = active_policy.finalize_summary(msg.text.strip(), prep.domain_state)

    return session.append_branch_summary(
        from_id=prep.old_leaf_id,
        summary=summary_text,
        details=policy_details,
        usage=msg.usage,
    )
