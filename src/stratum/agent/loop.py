"""Event-driven async agent loop with sequential/parallel tool execution and lifecycle hooks."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from itertools import count
from typing import Any

from stratum.ai.retry import RetryAttemptEvent, stream_with_retry
from stratum.ai.stream import EventStream
from stratum.ai.types import (
    AssistantMessage,
    LLMMessage,
    LLMRequest,
    TextContent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallContent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    input_blocks,
)
from stratum.context.token_counter import media_metrics

from .budget import BudgetConfig, BudgetTracker
from .types import (
    AgentEndEvent,
    AgentEvent,
    AgentEventSink,
    AgentLoopConfig,
    AgentStartEvent,
    AgentToolResult,
    AssistantStreamForwardEvent,
    BudgetExceededEvent,
    MessageEndEvent,
    PreparedTurn,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolRoute,
    TurnEndEvent,
    TurnStartEvent,
    is_read_only_tool,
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
        tools=config.tool_schemas(),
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
    route: ToolRoute,
    config: AgentLoopConfig,
    emit: AgentEventSink,
    cancel_event: asyncio.Event | None,
) -> ToolResultMessage:
    trace = config.trace
    tool_call = route.call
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

        if route.error is not None:
            result = AgentToolResult.text(route.error, is_error=True, details={"blocked": True, "routing_error": True})
            if tool_span is not None:
                tool_span.mark_error(route.error, status="blocked")
            await _maybe_await(emit(ToolExecutionEndEvent(tool_call=tool_call, result=result)))
            return ToolResultMessage(tool_call.id, tool_call.name, result.content, is_error=True, details=result.details)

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

        tool = route.tool
        if tool is None:
            result = AgentToolResult.text(f"Unknown tool: {tool_call.name}", is_error=True)
        else:
            deadline = asyncio.timeout(config.tool_timeout_sec)
            try:
                if route.authorized is not None and not route.authorized():
                    result = AgentToolResult.text("Capability revoked.", is_error=True, details={"blocked": True})
                else:
                    async with deadline:
                        result = await tool.execute(tool_call.arguments, cancel_event=cancel_event)
            except TimeoutError as exc:
                uncertain = not is_read_only_tool(tool)
                if config.tool_timeout_sec is not None and deadline.expired():
                    reason = f"Tool '{tool_call.name}' timed out after {config.tool_timeout_sec:.2f}s."
                    timeout_source = "framework"
                else:
                    detail_txt = str(exc).strip()
                    reason = (
                        f"Tool '{tool_call.name}' timed out ({detail_txt})."
                        if detail_txt
                        else f"Tool '{tool_call.name}' raised TimeoutError."
                    )
                    timeout_source = "tool"
                reconciliation_id = f"rec_{tool_call.id}" if uncertain else None
                result = AgentToolResult.text(
                    (
                        f"{reason} "
                        + (
                            f"Side effects are unknown (reconciliation_id={reconciliation_id}); inspect current state before retrying."
                            if uncertain
                            else "Operation is read-only and safe to retry."
                        )
                    ),
                    is_error=True,
                    details={
                        "timed_out": True,
                        "timeout_source": timeout_source,
                        "outcome_unknown": uncertain,
                        "reconciliation_id": reconciliation_id,
                    },
                )
            except Exception as exc:
                result = AgentToolResult.text(f"Tool '{tool_call.name}' failed: {exc}", is_error=True)

        execution_result = result
        if config.after_tool_call is not None:
            override = await _maybe_await(config.after_tool_call(assistant_message, tool_call, result))
            if override is not None:
                result = AgentToolResult(
                    content=override.content if override.content is not None else result.content,
                    is_error=override.is_error if override.is_error is not None else result.is_error,
                    details=override.details if override.details is not None else result.details,
                )

        if any(not isinstance(block, TextContent) for block in result.content):
            try:
                input_blocks(ToolResultMessage(tool_call.id, tool_call.name, result.content), config.model)
            except ValueError as exc:
                result = AgentToolResult.text(f"Media rejected: {exc}", is_error=True, details={"media_rejected": True})

        if tool_span is not None:
            tool_outcome = execution_result if "hook_error" in result.details else result
            span_attrs: dict[str, Any] = {"is_error": tool_outcome.is_error, "blocked": bool(result.details.get("blocked"))}
            for key in ("exit_code", "sandbox", "truncated", "diagnostics_checked", "hook_error", "loaded_tools"):
                if key in result.details:
                    span_attrs[key] = result.details[key]
            tool_span.update_attributes(span_attrs)
            if tool_outcome.is_error:
                tool_span.mark_error(_tool_result_text(tool_outcome)[:240])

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
    tools_by_name = config.tool_executors()

    await _maybe_await(emit(AgentStartEvent()))
    for prompt in prompts:
        if config.on_message_complete is not None:
            await _maybe_await(config.on_message_complete(prompt))
        await _maybe_await(emit(MessageEndEvent(message=prompt)))

    budget_cfg = (config.budget or BudgetConfig()).with_default_turn_limit(config.max_turns)
    budget_tracker = config.budget_tracker or BudgetTracker(budget_cfg)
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

    async def budget_reached() -> bool:
        check = budget_tracker.check()
        if not check.exceeded or check.reason is None:
            return False
        budget_tracker.stop_reason = check.reason
        if trace is not None:
            trace.record_event(
                "budget",
                "harness",
                check.reason,
                status="budget_exceeded",
                attributes={"reason": check.reason, "detail": check.detail},
            )
        await _maybe_await(emit(BudgetExceededEvent(reason=check.reason, detail=check.detail)))
        return True

    with root_cm:
        for turn_index in count():
            if cancel_event is not None and cancel_event.is_set():
                break

            if await budget_reached():
                break

            if turn_index and config.take_steering and (instruction := config.take_steering()) is not None:
                if config.on_message_complete is not None:
                    await _maybe_await(config.on_message_complete(instruction))
                new_messages.append(instruction)
                context_messages.append(instruction)
                await _maybe_await(emit(MessageEndEvent(message=instruction)))

            turn_cm = (
                trace.span("turn", "session", f"turn_{turn_index}", attributes={"turn_index": turn_index})
                if trace is not None
                else nullcontext(None)
            )
            with turn_cm:
                await _maybe_await(emit(TurnStartEvent(turn_index=turn_index)))

                if config.prepare_next_turn is not None:
                    updated_ctx = await _maybe_await(config.prepare_next_turn(context_messages, config))
                    if isinstance(updated_ctx, PreparedTurn):
                        budget_tracker.record_usage(updated_ctx.usage)
                        if await budget_reached():
                            break
                        updated_ctx = updated_ctx.messages
                    if updated_ctx is not None:
                        context_messages = list(updated_ctx)
                    if cancel_event is not None and cancel_event.is_set():
                        break

                if config.build_request is not None:
                    request = await _maybe_await(config.build_request(context_messages, config))
                    config.validate_tool_schemas(request.tools)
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
                            fallback_guard=config.fallback_guard,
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
                    try:
                        if config.llm_timeout_sec is not None:
                            async with asyncio.timeout(config.llm_timeout_sec):
                                async for ev in stream:
                                    if ttft_ms is None and isinstance(
                                        ev,
                                        (TextDeltaEvent, ThinkingDeltaEvent, ToolCallStartEvent, ToolCallDeltaEvent),
                                    ):
                                        ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)
                                    await _maybe_await(emit(AssistantStreamForwardEvent(event=ev)))
                                assistant_msg = await stream.result()
                        else:
                            async for ev in stream:
                                if ttft_ms is None and isinstance(
                                    ev,
                                    (TextDeltaEvent, ThinkingDeltaEvent, ToolCallStartEvent, ToolCallDeltaEvent),
                                ):
                                    ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)
                                await _maybe_await(emit(AssistantStreamForwardEvent(event=ev)))
                            assistant_msg = await stream.result()
                    except TimeoutError:
                        await stream.aclose()
                        timeout_desc = (
                            f"{config.llm_timeout_sec:.2f}s"
                            if config.llm_timeout_sec is not None
                            else "configured limit"
                        )
                        assistant_msg = AssistantMessage(
                            content=(),
                            provider=request.model.provider,
                            model=request.model.model_id,
                            api=request.model.api,
                            stop_reason="error",
                            error_message=f"LLM request timed out after {timeout_desc}.",
                        )
                    except asyncio.CancelledError:
                        await stream.aclose()
                        raise
                    if llm_span is not None:
                        u = assistant_msg.usage
                        used_model = next((candidate for candidate in (request.model, *config.fallback_models)
                                           if (candidate.provider, candidate.model_id) == (assistant_msg.provider, assistant_msg.model)), request.model)
                        denom = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
                        hit_rate = (u.cache_read_tokens / denom) if denom > 0 else 0.0
                        llm_span.update_attributes(
                            {
                                "model": assistant_msg.model,
                                "stop_reason": assistant_msg.stop_reason,
                                "ttft_ms": ttft_ms,
                                "input_tokens": u.input_tokens,
                                "prompt_tokens": u.prompt_tokens,
                                **media_metrics(replace(request, model=used_model), u.prompt_tokens),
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

                routes: list[ToolRoute] = []
                for call in assistant_msg.tool_calls:
                    routed = config.tool_router.route(call, request.messages, tools_by_name) if config.tool_router else None
                    routes.append(routed or ToolRoute(call, tools_by_name.get(call.name)))
                if config.tool_router and routes:
                    routed_calls = iter(routes)
                    blocks = list(assistant_msg.content)
                    for index, block in enumerate(blocks):
                        if isinstance(block, ToolCallContent):
                            target = next(routed_calls).call.name
                            if target != block.name:
                                blocks[index] = replace(block, resolved_name=target)
                    assistant_msg = replace(assistant_msg, content=tuple(blocks))
                context_messages.append(assistant_msg)
                new_messages.append(assistant_msg)

                if config.on_message_complete is not None:
                    await _maybe_await(config.on_message_complete(assistant_msg))
                await _maybe_await(emit(MessageEndEvent(message=assistant_msg)))

                if assistant_msg.stop_reason in ("error", "aborted") or not assistant_msg.tool_calls:
                    await _maybe_await(
                        emit(TurnEndEvent(turn_index=turn_index, assistant_message=assistant_msg, tool_results=()))
                    )
                    if assistant_msg.stop_reason == "stop" and config.has_steering and config.has_steering():
                        budget_tracker.record_turn(assistant_msg, ())
                        continue
                    break

                tool_calls = assistant_msg.tool_calls
                outcomes: dict[int, ToolResultMessage] = {}
                try:
                    await _execute_tool_batch(assistant_msg, routes, config, emit, cancel_event, outcomes)
                finally:
                    tool_results: list[ToolResultMessage] = []
                    for index, call in enumerate(tool_calls):
                        result = outcomes.get(index)
                        if result is None:
                            result = ToolResultMessage(
                                call.id, call.name,
                                (TextContent("Tool request interrupted. Check the current state before retrying."),),
                                is_error=True, details={"cancelled": True},
                            )
                        tool_results.append(result)
                        context_messages.append(result)
                        new_messages.append(result)
                        if config.on_message_complete is not None:
                            await _maybe_await(config.on_message_complete(result))
                        await _maybe_await(emit(MessageEndEvent(message=result)))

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
                if await budget_reached():
                    break

    await _maybe_await(emit(AgentEndEvent(messages=tuple(new_messages))))
    return new_messages


def agent_loop(
    prompts: Sequence[LLMMessage],
    history: Sequence[LLMMessage],
    config: AgentLoopConfig,
    *,
    cancel_event: asyncio.Event | None = None,
    on_finish: Callable[[bool], Awaitable[None]] | None = None,
) -> EventStream[AgentEvent, list[LLMMessage]]:
    """Launch run_agent_loop as a push-based EventStream."""
    stream: EventStream[AgentEvent, list[LLMMessage]] = EventStream()

    async def _runner() -> None:
        completed = False
        try:
            try:
                produced = await run_agent_loop(
                    prompts=prompts,
                    history=history,
                    config=config,
                    emit=stream.push,
                    cancel_event=cancel_event,
                )
                last = produced[-1] if produced else None
                completed = isinstance(last, AssistantMessage) and last.stop_reason == "stop" and not last.tool_calls
            finally:
                if on_finish is not None:
                    await on_finish(completed)
        except (Exception, asyncio.CancelledError) as exc:
            stream.fail(exc)
        else:
            stream.end(produced)

    stream.start(_runner())
    return stream


async def _execute_tool_batch(
    assistant: AssistantMessage,
    routes: list[ToolRoute],
    config: AgentLoopConfig,
    emit: AgentEventSink,
    cancel_event: asyncio.Event | None,
    outcomes: dict[int, ToolResultMessage],
) -> None:
    async def execute(index: int, call: ToolCallContent) -> None:
        if cancel_event is None or not cancel_event.is_set():
            result = await _execute_single_tool(assistant, routes[index], config, emit, cancel_event)
            if result.tool_name != call.name:
                result = replace(result, tool_name=call.name, details={**result.details, "resolved_name": result.tool_name})
            outcomes[index] = result
            if len(calls) > 1 and config.stage_tool_result:
                config.stage_tool_result(outcomes[index])

    calls = assistant.tool_calls
    if config.tool_execution_mode == "parallel" and len(calls) > 1:
        async with asyncio.TaskGroup() as group:
            for index, call in enumerate(calls):
                group.create_task(execute(index, call))
    else:
        for index, call in enumerate(calls):
            await execute(index, call)
