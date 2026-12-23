from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest

from stratum.agent import AgentSession, AgentToolResult, BaseHarnessHook, TraceRecorder
from stratum.ai import (
    AssistantEventStream,
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    resolve_model,
)
from stratum.ai.deferred import INVOKE, SEARCH, loaded_definitions
from stratum.ai.providers.openai_compat import (
    OpenAIResponsesAdapter,
    build_completions_payload,
    build_responses_payload,
)
from stratum.context import CompactionSettings, compute_prefix_fingerprint
from stratum.context.compaction import CompactionResult
from stratum.mcp import MCPManager, MCPServerConfig
from stratum.plugins import CapabilityDiscoveryPlugin, WorkspaceAccessPlugin
from stratum.plugins.capabilities import CapabilityRegistry
from stratum.policy import WorkspacePolicyGuard
from stratum.profiles import AgentProfile, assemble_agent
from stratum.session import SessionManager
from stratum.text_search import CapabilityMetadata

MODEL = ModelSpec("faux", "local", "faux")
DONE = AssistantMessage((TextContent("ok"),), "faux", "local", "faux")
TARGET = "mcp__demo__lookup"


class Lookup:
    description = "Look up a document"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {"key": {"type": "string"}},
        "required": ["key"], "additionalProperties": False,
    }

    def __init__(self, name: str = TARGET) -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        self.calls.append(args)
        return AgentToolResult.text("document body")


def test_relative_cutoff_uses_best_available_definition_that_fits() -> None:
    best, other = Lookup("best"), Lookup("other")
    metadata = {"best": CapabilityMetadata("best", "", aliases=("document",))}
    allowed = {"best", "other"}
    catalog = CapabilityRegistry([best, other], metadata=metadata, allowed=allowed.__contains__)
    assert [d["name"] for d in catalog.search("document")] == ["best"]
    allowed.remove("best")
    assert [d["name"] for d in catalog.search("document")] == ["other"]
    best.description = "document " * 2000
    catalog = CapabilityRegistry([best, other], metadata=metadata)
    assert [d["name"] for d in catalog.search("document")] == ["other"]


def calls(*items: ToolCallContent) -> AssistantMessage:
    return replace(DONE, content=items, stop_reason="tool_use")


def search(query: str = TARGET, call_id: str = "search") -> ToolCallContent:
    return ToolCallContent(call_id, SEARCH, {"query": query})


def invoke(key: Any = "x", name: str = TARGET, call_id: str = "invoke") -> ToolCallContent:
    return ToolCallContent(call_id, INVOKE, {"name": name, "arguments": {"key": key}})


def assemble(tmp_path: Path, provider: FauxProvider, plugin: CapabilityDiscoveryPlugin, *,
             guard: WorkspacePolicyGuard | None = None, **kwargs: Any) -> AgentSession:
    registry = ProviderRegistry()
    registry.register("faux", provider)
    plugins = (plugin, WorkspaceAccessPlugin(guard)) if guard else (plugin,)
    profile = AgentProfile("discovery", "Use tools.", plugins, compaction_settings=CompactionSettings(guard_window=True))
    return assemble_agent(profile, cwd=tmp_path, model=MODEL, registry=registry, **kwargs).session


async def test_history_only_gateway_keeps_prefix_and_dispatches_real_tool(tmp_path: Path) -> None:
    tool = Lookup()
    trace = TraceRecorder()
    phases: list[str] = []

    class Audit(BaseHarnessHook):
        async def before_tool(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent) -> None:
            phases.append(f"before:{tool_call.name}")

        async def on_tool_allowed(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent) -> None:
            phases.append(f"prepare:{tool_call.name}")

        async def after_tool(self, assistant_msg: AssistantMessage, tool_call: ToolCallContent, result: AgentToolResult) -> None:
            phases.append(f"after:{tool_call.name}")

    provider = FauxProvider([calls(search()), calls(invoke()), DONE])
    plugin = CapabilityDiscoveryPlugin([tool, *(Lookup(f"other_{index}") for index in range(200))])
    agent = assemble(tmp_path, provider, plugin, trace=trace, extra_hooks=[Audit()])
    await agent.prompt("lookup").result()
    assert tool.calls == [{"key": "x"}]
    assert phases[-3:] == [f"before:{TARGET}", f"prepare:{TARGET}", f"after:{TARGET}"]
    assert [span.name for span in trace.spans if span.kind == "tool_exec"] == [SEARCH, TARGET]
    assert {schema.name for schema in agent.tool_schemas()} == {SEARCH, INVOKE}
    assert not agent.runtime_context().get_tools()
    assert agent.context_snapshot().metrics == {"deferred_tools": 201, "loaded_tools": [TARGET]}
    assert len(provider.requests) == 3
    for previous, current in zip(provider.requests, provider.requests[1:], strict=False):
        assert compute_prefix_fingerprint(previous) == compute_prefix_fingerprint(current, prefix_message_count=len(previous.messages))
        old, new = build_completions_payload(previous), build_completions_payload(current)
        assert old["tools"] == new["tools"] and TARGET not in json.dumps(new["tools"])
        assert new["messages"][:len(old["messages"])] == old["messages"]
    last = build_completions_payload(provider.requests[-1])["messages"]
    assert last[-2]["tool_calls"][0]["function"]["name"] == INVOKE
    assert last[-1]["tool_call_id"] == "invoke" and last[-1]["content"] == "document body"


async def test_native_search_stream_roundtrip_and_protocol_fallback(tmp_path: Path) -> None:
    model = resolve_model("deepseek/deepseek-flash", api="openai-responses")
    tool = Lookup()
    provider = FauxProvider([DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([tool]))
    await agent.prompt("hello").result()
    request = replace(provider.requests[0], model=model)
    item = {"type": "tool_search_call", "id": "tsc_1", "call_id": "call_1", "execution": "client", "arguments": {"query": TARGET}}
    events = [
        {"type": "response.output_item.added", "item": {**item, "arguments": {}}},
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": {"output": [item]}},
    ]
    sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=sse))) as client:
        message = await OpenAIResponsesAdapter().stream(request, api_key="test", client=client).result()
    assert message.tool_calls == (search(call_id="call_1"),)
    provider = FauxProvider([message, calls(ToolCallContent("native", TARGET, {"key": "x"})), DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([tool]))
    await agent.prompt("lookup").result()
    assert tool.calls == [{"key": "x"}]
    payloads = [build_responses_payload(replace(req, model=model)) for req in provider.requests]
    assert [tool["type"] for tool in payloads[0]["tools"]] == ["tool_search"]
    assert all(payload["tools"] == payloads[0]["tools"] for payload in payloads)
    assert all(payload["input"][:len(payloads[0]["input"])] == payloads[0]["input"] for payload in payloads)
    history = payloads[-1]["input"]
    assert history[:-2] == payloads[1]["input"]
    assert history[1] == {key: value for key, value in item.items() if key != "id"}
    assert history[2]["type"] == "tool_search_output" and history[2]["call_id"] == "call_1"
    assert history[2]["tools"][0]["parameters"] == tool.parameters
    assert history[3]["name"] == TARGET and history[4]["call_id"] == "native"
    fallback = build_responses_payload(replace(request, model=replace(model, model_id="deepseek-v4-pro")))
    assert {item["name"] for item in fallback["tools"]} == {SEARCH, INVOKE}


async def test_discovery_is_scoped_to_visible_history_and_live_authorization(tmp_path: Path) -> None:
    tool = Lookup()
    allowed = {TARGET}
    plugin = CapabilityDiscoveryPlugin([tool], allowed=allowed.__contains__)
    provider = FauxProvider([
        calls(search(), invoke()), calls(invoke(123)), calls(invoke(name="unknown")), DONE,
        calls(invoke()), DONE, calls(invoke()), DONE,
    ])
    agent = assemble(tmp_path, provider, plugin)
    root = agent.session.append_message(UserMessage("before search"))
    results = await agent.prompt("check").result()
    errors = [msg for msg in results if isinstance(msg, ToolResultMessage) and msg.is_error]
    assert len(errors) == 3 and all(msg.details["routing_error"] for msg in errors)
    assert not tool.calls
    allowed.clear()
    revoked = await agent.prompt("again").result()
    assert any("revoked" in msg.text for msg in revoked)
    allowed.add(TARGET)
    await agent.switch_branch(root.id, summarize=False)
    assert not loaded_definitions(agent.active_messages)
    await agent.prompt("other branch").result()
    assert not tool.calls


async def test_plan_mode_rejects_mutations_even_through_gateway(tmp_path: Path) -> None:
    tool = Lookup()
    provider = FauxProvider([calls(search()), calls(invoke()), DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([tool]), guard=WorkspacePolicyGuard(tmp_path, plan_mode=True))
    results = await agent.prompt("inspect").result()
    blocked = next(msg for msg in results if isinstance(msg, ToolResultMessage) and msg.is_error)
    assert blocked.details["blocked"] and blocked.details["resolved_name"] == TARGET
    assert not tool.calls


async def test_compaction_restores_only_used_schemas_across_restarts(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    tool = Lookup()
    plugin = CapabilityDiscoveryPlugin([tool, Lookup("unused")])
    provider = FauxProvider([calls(search("*")), calls(invoke()), DONE])
    agent = assemble(tmp_path, provider, plugin, session=SessionManager.create(str(tmp_path), path))
    await agent.prompt("start").result()
    assert len(loaded_definitions(agent.active_messages)) == 2
    tail = agent.session.get_branch()[-3].id
    entry = agent.context_engine.commit_summary(agent.session, CompactionResult("summary", tail, 1000, {}))
    assert 0 < entry.details["retained_tokens"] <= 2048
    assert list(loaded_definitions(agent.active_messages)) == [TARGET]
    provider = FauxProvider([calls(invoke(call_id="again")), DONE])
    reopened = assemble(tmp_path, provider, plugin, session=SessionManager.open(path))
    await reopened.prompt("continue").result()
    assert len(tool.calls) == 2
    reopened.context_engine.commit_summary(reopened.session, CompactionResult("summary", reopened.session.get_branch()[-3].id, 500, {}))
    assert list(loaded_definitions(reopened.active_messages)) == [TARGET]
    reopened.context_engine.commit_summary(reopened.session, CompactionResult("done", reopened.session.get_branch()[-2].id, 200, {}))
    assert not loaded_definitions(reopened.active_messages)


async def test_interrupted_gateway_recovers_with_real_target_approval(tmp_path: Path) -> None:
    started = asyncio.Event()

    class Stalled(Lookup):
        async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("expected cancellation")

    path = tmp_path / "interrupt.jsonl"
    provider = FauxProvider([calls(search()), calls(invoke())])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([Stalled()]), session=SessionManager.create(str(tmp_path), path))
    stream = agent.prompt("start")
    await asyncio.wait_for(started.wait(), 3)
    await stream.aclose()
    await agent.aclose()
    tool = Lookup()
    provider = FauxProvider([calls(ToolCallContent("retry", TARGET, {"key": "x"})), DONE])
    reopened = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([tool]), session=SessionManager.open(path))
    info = reopened.recovery_info()
    assert info and info["pending_tools"] == [TARGET]
    results = await reopened.resume().result()
    assert any(isinstance(msg, ToolResultMessage) and msg.details.get("requires_approval") for msg in results)
    assert not tool.calls


def test_catalog_rejects_conflicts_and_static_target_shadowing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="already registered"):
        assemble(tmp_path, FauxProvider(), CapabilityDiscoveryPlugin([Lookup(), Lookup()]))
    agent = assemble(tmp_path, FauxProvider(), CapabilityDiscoveryPlugin([Lookup()]))
    with pytest.raises(ValueError, match="deferred target"):
        agent.register_tool(Lookup())


async def test_live_local_stdio_mcp_with_deferred_schemas(tmp_path: Path) -> None:
    manager = MCPManager(tmp_path)
    target = "mcp__demo__eval_math"
    try:
        await manager.connect(MCPServerConfig(
            name="demo", transport="stdio", command=sys.executable, args=("-m", "stratum.mcp.demo_server"),
        ))
        provider = FauxProvider([
            calls(search(target)),
            calls(ToolCallContent("calculate", INVOKE, {"name": target, "arguments": {"expression": "(12 + 8) * 3"}})),
            DONE,
        ])
        agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin(manager.get_agent_tools()))
        await agent.prompt("Compute").result()
        assert agent.active_messages[-2].text == "(12 + 8) * 3 = 60"
        assert list(loaded_definitions(agent.active_messages)) == [target]
        assert target not in json.dumps(build_completions_payload(provider.requests[0]))
    finally:
        await manager.close_all()


async def test_authorization_can_change_during_an_approval(tmp_path: Path) -> None:
    tool = Lookup()
    allowed = {TARGET}

    async def revoke(message: AssistantMessage, call: ToolCallContent) -> None:
        if call.name == TARGET:
            allowed.remove(TARGET)

    provider = FauxProvider([calls(search()), calls(invoke()), DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([tool], allowed=allowed.__contains__), before_tool_call=revoke)
    await agent.prompt("lookup").result()
    assert not tool.calls and "revoked" in agent.active_messages[-2].text


@pytest.mark.parametrize("change", ["schema", "preview", "unload"])
async def test_old_or_clipped_definitions_never_activate_a_target(tmp_path: Path, change: str) -> None:
    original = Lookup()
    first = assemble(tmp_path, FauxProvider([calls(search()), DONE]), CapabilityDiscoveryPlugin([original]))
    await first.prompt("find").result()
    history = SessionManager.in_memory(str(tmp_path))
    for message in first.active_messages:
        clipped = change == "preview" and isinstance(message, ToolResultMessage)
        history.append_message(message, tool_preview="[truncated]" if clipped else None)
    replacement = Lookup()
    if change == "schema":
        replacement.description = "A different deployment"
    provider = FauxProvider([calls(invoke()), DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin([replacement]), session=history)
    if change == "unload":
        agent.replace_tools_for_owner("capability_discovery", [])
    await agent.prompt("continue").result()
    outcome = agent.active_messages[-2]
    assert isinstance(outcome, ToolResultMessage) and outcome.is_error
    assert not replacement.calls


async def test_search_limit_and_exact_name_match(tmp_path: Path) -> None:
    tools = [Lookup(f"tool_{index}") for index in range(8)]
    provider = FauxProvider([calls(search("document")), calls(search("tool_7", "exact")), DONE])
    agent = assemble(tmp_path, provider, CapabilityDiscoveryPlugin(tools))
    await agent.prompt("find").result()
    assert list(loaded_definitions(provider.requests[1].messages)) == ["tool_0", "tool_1", "tool_2", "tool_3"]
    assert "tool_7" in loaded_definitions(agent.active_messages)


@pytest.mark.parametrize("interrupted", [False, True])
async def test_responses_http_roundtrip_only_executes_completed_calls(tmp_path: Path, interrupted: bool) -> None:
    payloads: list[dict[str, Any]] = []
    tool = Lookup()

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/responses"
        payloads.append(json.loads(request.content))
        if len(payloads) == 1:
            item = {"type": "tool_search_call", "call_id": "lookup", "execution": "client", "arguments": {"query": TARGET}}
        elif len(payloads) == 2:
            item = {"type": "function_call", "call_id": "exec", "name": TARGET, "arguments": '{"key":"x"}'}
        else:
            return httpx.Response(200, text='data: {"type":"response.output_text.delta","delta":"ok"}\n\ndata: {"type":"response.completed"}\n\n')
        events = [{"type": "response.output_item.done", "item": {**item, "id": "item_1"}}]
        if not interrupted or len(payloads) != 2:
            events.append({"type": "response.completed", "response": {"output": [item]}})
        return httpx.Response(200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        class LocalResponses:
            def stream(self, request: LLMRequest, **kwargs: Any) -> AssistantEventStream:
                return OpenAIResponsesAdapter().stream(request, api_key="offline", client=client)

        registry = ProviderRegistry()
        registry.register("openai-responses", LocalResponses())
        profile = AgentProfile("test", "Use tools.", (CapabilityDiscoveryPlugin([tool]),))
        model = resolve_model("deepseek/deepseek-flash", api="openai-responses")
        agent = assemble_agent(profile, cwd=tmp_path, model=model, registry=registry).session
        results = await agent.prompt("find").result()
    assert payloads[1]["input"][-1]["tools"][0]["name"] == TARGET
    assert all(payload["tools"] == payloads[0]["tools"] for payload in payloads)
    if interrupted:
        assert len(payloads) == 2 and not tool.calls and agent.recovery_info() is not None
    else:
        assert len(payloads) == 3 and tool.calls == [{"key": "x"}]
        assert payloads[2]["input"][-1]["output"] == "document body" and results[-1].text == "ok"
