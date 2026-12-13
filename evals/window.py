"""Bound the projected request after context governance, leaving the session log intact."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from stratum.agent import AgentLoopConfig, AgentSession, BaseHarnessHook
from stratum.ai import LLMMessage, TextContent, ToolResultMessage, UserMessage
from stratum.context import estimate_context_tokens
from stratum.context.token_counter import estimate_message_tokens


def trim_history(messages: list[LLMMessage], budget: int) -> list[LLMMessage]:
    """Pin the initial instruction and last user turn, then keep a suffix of intact call groups."""
    groups: list[list[LLMMessage]] = []
    for message in messages:
        if isinstance(message, ToolResultMessage) and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
    users = [index for index, group in enumerate(groups) if isinstance(group[0], UserMessage)]
    pinned = {users[0], users[-1]} if users else set()
    costs = [sum(estimate_message_tokens(message) for message in group) for group in groups]
    remaining = budget - sum(costs[index] for index in pinned)
    for index in reversed(range(len(groups))):
        if index in pinned:
            continue
        if costs[index] > remaining:
            if index == len(groups) - 1:
                group = groups[index]
                for position, message in enumerate(group):
                    if isinstance(message, ToolResultMessage) and costs[index] > remaining:
                        stub = replace(message, content=(TextContent(text="[tool output omitted to fit window]"),))
                        costs[index] -= estimate_message_tokens(message) - estimate_message_tokens(stub)
                        group[position] = stub
            if costs[index] > remaining:
                break
        pinned.add(index)
        remaining -= costs[index]
    return [message for index in sorted(pinned) for message in groups[index]]


class WindowGuard(BaseHarnessHook):
    name = "eval_window_guard"

    def __init__(self, input_limit: int) -> None:
        self.input_limit = input_limit
        self.trimmed_requests = 0

    async def before_turn(
        self,
        session: AgentSession,
        messages: list[LLMMessage],
        config: AgentLoopConfig,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[LLMMessage] | None:
        blocks = session.context_engine.effective_system_blocks(session.session, config.system_blocks)
        fixed = estimate_context_tokens([], system_blocks=blocks, tools=config.tool_schemas())
        budget = self.input_limit - fixed
        if sum(estimate_message_tokens(message) for message in messages) <= budget:
            return None
        projected = trim_history(messages, budget)
        if projected != messages:
            self.trimmed_requests += 1
            return projected
        return None
