"""Event-driven async agent loop with sequential/parallel tool execution and lifecycle hooks."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

from stratum.ai.retry import RetryAttemptEvent, stream_with_retry
from stratum.ai.stream import EventStream
from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    LLMRequest,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallContent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultMessage,
)

from .budget import BudgetConfig, BudgetTracker
from .types import (
    AgentEndEvent,
    AgentEvent,
    AgentEventSink,
    AgentLoopConfig,
    AgentStartEvent,
    AgentTool,
    AgentToolResult,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    MessageEndEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
    TurnStartEvent,
    tool_to_schema,
)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _default_build_request(messages: list[LLMMessage], config: AgentLoopConfig) -> LLMRequest:
    return LLMRequest(
        model=config.model,
        system_blocks=list(config.system_blocks),
        messages=list(messages),
        tools=[tool_to_schema(t) for t in config.tools],
        cache_key=config.cache_key,
        cache_retention=config.cache_retention,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
        temperature=config.temperature,
    )


def _tool_result_text(result: AgentToolResult) -> str:
    return "\n".join(block.text for block in result.content)


async def _execute_single_tool(
    assistant_message: AssistantMessage,
    tool_call: ToolCallContent,
    tools_by_name: dict[str, AgentTool],
    config: AgentLoopConfig,
    emit: AgentEventSink,
    cancel_event: asyncio.Event | None,
) -> ToolResultMessage:
    trace = config.trace
    tool_cm = (
        trace.span(
            "tool_exec",
            "tool",
            tool_call.name,
            attributes={"tool_call_id": tool_call.id, "arguments": tool_call.arguments},
        )
        if trace is not None
        else nullcontext(None)
    )
    with tool_cm as tool_span:
        await _maybe_await(emit(ToolExecutionStartEvent(tool_call=tool_call)))

        if config.before_tool_call is not None:
            decision = await _maybe_await(config.before_tool_call(assistant_message, tool_call))
            if decision is not None and decision.should_block:
                eff_decision = decision.effective_decision
                blocked_res = AgentToolResult.text(
                    decision.reason or f"Tool call '{tool_call.name}' blocked by policy.",
                    is_error=True,
                    details={
                        "blocked": True,
                        "decision": eff_decision,
                        "requires_approval": eff_decision == "require_approval",
                    },
                )
                if tool_span is not None:
                    tool_span.status = "blocked"
                    tool_span.error = _tool_result_text(blocked_res)[:240]
                    tool_span.update_attributes(
                        {
                            "blocked": True,
                            "decision": eff_decision,
                            "requires_approval": eff_decision == "require_approval",
                        }
                    )
                await _maybe_await(emit(ToolExecutionEndEvent(tool_call=tool_call, result=blocked_res)))
                return ToolResultMessage(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    content=blocked_res.content,
                    is_error=True,
                    details=blocked_res.details,
                )

        tool = tools_by_name.get(tool_call.name)
        if tool is None:
            result = AgentToolResult.text(f"Unknown tool: {tool_call.name}", is_error=True)
        else:
            try:
                result = await tool.execute(tool_call.arguments, cancel_event=cancel_event)
            except Exception as exc:
                result = AgentToolResult.text(f"Tool '{tool_call.name}' failed: {exc}", is_error=True)

        if config.after_tool_call is not None:
            override = await _maybe_await(config.after_tool_call(assistant_message, tool_call, result))
            if override is not None:
                result = AgentToolResult(
                    content=override.content if override.content is not None else result.content,
                    is_error=override.is_error if override.is_error is not None else result.is_error,
                    details=override.details if override.details is not None else result.details,
                )

        if tool_span is not None:
            span_attrs: dict[str, Any] = {"is_error": result.is_error, "blocked": False}
            for key in ("exit_code", "sandbox", "truncated", "diagnostics_checked"):
                if key in result.details:
                    span_attrs[key] = result.details[key]
            tool_span.update_attributes(span_attrs)
            if result.is_error:
                tool_span.mark_error(_tool_result_text(result)[:240])

        await _maybe_await(emit(ToolExecutionEndEvent(tool_call=tool_call, result=result)))
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=result.content,
            is_error=result.is_error,
            details=result.details,
        )


async def run_agent_loop(
    prompts: Sequence[LLMMessage],
    history: Sequence[LLMMessage],
    config: AgentLoopConfig,
    emit: AgentEventSink,
    *,
    cancel_event: asyncio.Event | None = None,
) -> list[LLMMessage]:
    """Execute multi-turn LLM + tool loop and return all newly created messages."""
    new_messages: list[LLMMessage] = list(prompts)
    context_messages: list[LLMMessage] = [*history, *prompts]
    tools_by_name = {t.name: t for t in config.tools}

    await _maybe_await(emit(AgentStartEvent()))
    for prompt in prompts:
        if config.on_message_complete is not None:
            await _maybe_await(config.on_message_complete(prompt))
        await _maybe_await(emit(MessageEndEvent(message=prompt)))

    budget_cfg = config.budget or BudgetConfig(max_turns=config.max_turns)
    budget_tracker = BudgetTracker(budget_cfg)
    trace = config.trace
    root_cm = (
        trace.span(
            "session",
            "session",
            "agent_run",
            attributes={"model": config.model.key, "max_turns": budget_cfg.max_turns},
        )
        if (trace is not None and trace.current_span_id is None)
        else nullcontext(None)
    )

    with root_cm:
        for turn_index in range(budget_cfg.max_turns):
            if cancel_event is not None and cancel_event.is_set():
                break

            pre_check = budget_tracker.check()
            if pre_check.exceeded and pre_check.reason is not None:
                if trace is not None:
                    trace.record_event(
                        "budget",
                        "harness",
                        pre_check.reason,
                        status="budget_exceeded",
                        attributes={"reason": pre_check.reason, "detail": pre_check.detail},
                    )
                await _maybe_await(emit(BudgetExceededEvent(reason=pre_check.reason, detail=pre_check.detail)))
                break

            turn_cm = (
                trace.span("turn", "session", f"turn_{turn_index}", attributes={"turn_index": turn_index})
                if trace is not None
                else nullcontext(None)
            )
            with turn_cm:
                await _maybe_await(emit(TurnStartEvent(turn_index=turn_index)))

                if config.prepare_next_turn is not None:
                    updated_ctx = await _maybe_await(config.prepare_next_turn(context_messages, config))
                    if updated_ctx is not None:
                        context_messages = list(updated_ctx)

                if config.build_request is not None:
                    request = await _maybe_await(config.build_request(context_messages, config))
                else:
                    request = _default_build_request(context_messages, config)

                llm_cm = (
                    trace.span(
                        "llm_call",
                        "model",
                        request.model.key,
                        attributes={"model": request.model.key, "message_count": len(request.messages)},
                    )
                    if trace is not None
                    else nullcontext(None)
                )
                with llm_cm as llm_span:
                    llm_t0 = time.perf_counter()
                    ttft_ms: float | None = None

                    def _on_retry(retry_ev: RetryAttemptEvent) -> None:
                        if trace is None:
                            return
                        trace.record_event(
                            "retry_attempt",
                            "harness",
                            retry_ev.model_key,
                            status="error" if not retry_ev.switched_fallback else "ok",
                            duration_ms=retry_ev.delay_sec * 1000.0,
                            error=retry_ev.error_message,
                            attributes={
                                "attempt": retry_ev.attempt,
                                "model": retry_ev.model_key,
                                "delay_sec": round(retry_ev.delay_sec, 3),
                                "switched_fallback": retry_ev.switched_fallback,
                                "next_model": retry_ev.next_model_key,
                            },
                        )

                    if config.retry_config is not None or config.fallback_models:
                        stream = stream_with_retry(
                            config.registry,
                            request,
                            retry_config=config.retry_config,
                            fallback_models=config.fallback_models,
                            api_key=config.api_key,
                            cancel_event=cancel_event,
                            on_retry=_on_retry if trace is not None else None,
                        )
                    else:
                        stream = config.registry.stream(
                            request,
                            api_key=config.api_key,
                            cancel_event=cancel_event,
                        )
                    async for ev in stream:
                        if ttft_ms is None and isinstance(
                            ev,
                            (TextDeltaEvent, ThinkingDeltaEvent, ToolCallStartEvent, ToolCallDeltaEvent),
                        ):
                            ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)
                        await _maybe_await(emit(AssistantStreamForwardEvent(event=ev)))

                    assistant_msg = await stream.result()
                    if llm_span is not None:
                        u = assistant_msg.usage
                        denom = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
                        hit_rate = (u.cache_read_tokens / denom) if denom > 0 else 0.0
                        llm_span.update_attributes(
                            {
                                "model": assistant_msg.model,
                                "stop_reason": assistant_msg.stop_reason,
                                "ttft_ms": ttft_ms,
                                "input_tokens": u.input_tokens,
                                "output_tokens": u.output_tokens,
                                "cache_read_tokens": u.cache_read_tokens,
                                "reasoning_tokens": u.reasoning_tokens,
                                "cache_hit_rate": round(hit_rate, 4),
                                "thinking_chars": len(assistant_msg.thinking),
                                "tool_call_count": len(assistant_msg.tool_calls),
                                "cost_usd": round(u.cost.total, 6),
                            }
                        )
                        if assistant_msg.stop_reason == "error":
                            llm_span.mark_error(assistant_msg.error_message or "LLM returned error")
                        elif assistant_msg.stop_reason == "aborted":
                            llm_span.status = "cancelled"

                context_messages.append(assistant_msg)
                new_messages.append(assistant_msg)

                if config.on_message_complete is not None:
                    await _maybe_await(config.on_message_complete(assistant_msg))
                await _maybe_await(emit(MessageEndEvent(message=assistant_msg)))

                if assistant_msg.stop_reason in ("error", "aborted") or not assistant_msg.tool_calls:
                    await _maybe_await(
                        emit(TurnEndEvent(turn_index=turn_index, assistant_message=assistant_msg, tool_results=()))
                    )
                    break

                tool_calls = assistant_msg.tool_calls
                if config.tool_execution_mode == "parallel" and len(tool_calls) > 1:
                    tasks = [
                        _execute_single_tool(assistant_msg, tc, tools_by_name, config, emit, cancel_event)
                        for tc in tool_calls
                    ]
                    # gather preserves assistant source order even when tools complete out of order
                    tool_results = list(await asyncio.gather(*tasks))
                else:
                    tool_results = []
                    for tc in tool_calls:
                        res_msg = await _execute_single_tool(
                            assistant_msg, tc, tools_by_name, config, emit, cancel_event
                        )
                        tool_results.append(res_msg)

                for tr in tool_results:
                    context_messages.append(tr)
                    new_messages.append(tr)
                    if config.on_message_complete is not None:
                        await _maybe_await(config.on_message_complete(tr))
                    await _maybe_await(emit(MessageEndEvent(message=tr)))

                await _maybe_await(
                    emit(
                        TurnEndEvent(
                            turn_index=turn_index,
                            assistant_message=assistant_msg,
                            tool_results=tuple(tool_results),
                        )
                    )
                )

                budget_tracker.record_turn(assistant_msg, tool_results)
                post_check = budget_tracker.check()
                if post_check.exceeded and post_check.reason is not None:
                    if trace is not None:
                        trace.record_event(
                            "budget",
                            "harness",
                            post_check.reason,
                            status="budget_exceeded",
                            attributes={"reason": post_check.reason, "detail": post_check.detail},
                        )
                    await _maybe_await(emit(BudgetExceededEvent(reason=post_check.reason, detail=post_check.detail)))
                    break

    await _maybe_await(emit(AgentEndEvent(messages=tuple(new_messages))))
    return new_messages


def agent_loop(
    prompts: Sequence[LLMMessage],
    history: Sequence[LLMMessage],
    config: AgentLoopConfig,
    *,
    cancel_event: asyncio.Event | None = None,
) -> EventStream[AgentEvent, list[LLMMessage]]:
    """Launch run_agent_loop as a push-based EventStream."""
    stream: EventStream[AgentEvent, list[LLMMessage]] = EventStream()

    async def _runner() -> None:
        produced = await run_agent_loop(
            prompts=prompts,
            history=history,
            config=config,
            emit=stream.push,
            cancel_event=cancel_event,
        )
        stream.end(produced)

    asyncio.get_running_loop().create_task(_runner())
    return stream
