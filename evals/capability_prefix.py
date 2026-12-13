"""Offline comparison of tool definitions and historical prefix reuse across requests."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from stratum.agent import AgentToolResult
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    resolve_model,
)
from stratum.ai.deferred import INVOKE, SEARCH
from stratum.ai.providers.openai_compat import build_completions_payload, build_responses_payload
from stratum.context.token_counter import estimate_text_tokens
from stratum.mcp.demo_server import DemoMCPServer
from stratum.plugins import CapabilityDiscoveryPlugin
from stratum.profiles import AgentProfile, assemble_agent


@dataclass
class FixtureTool:
    name: str
    description: str
    schema: dict[str, Any]

    @property
    def parameters(self) -> dict[str, Any]:
        return self.schema

    async def execute(self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None) -> AgentToolResult:
        return AgentToolResult.text("ok")


def _serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


async def compare(server_count: int = 50) -> list[dict[str, Any]]:
    """Replay two scripted requests against identical copies of the demo server's schemas."""
    tools = [FixtureTool(f"mcp__demo{index}__{spec['name']}", spec["description"], spec["inputSchema"])
             for index in range(server_count) for spec in DemoMCPServer.TOOLS]
    tasks = [(tools[0], {"expression": "2+2"}), (tools[-1], {"subdir": "."})]
    results = []
    for mode in ("static", "dynamic_top1", "gateway", "static_responses", "native", "hybrid"):
        responses = mode in ("static_responses", "native", "hybrid")
        model = resolve_model("deepseek/deepseek-flash", api="openai-responses" if responses else "openai-completions")
        static: list[FixtureTool] = []
        deferred: list[FixtureTool] = []
        if mode.startswith("static"):
            static = tools
        elif mode == "hybrid":
            static, deferred = tools[:1], tools[1:]
        elif mode in ("native", "gateway"):
            deferred = tools
        plugins = (CapabilityDiscoveryPlugin(deferred),) if deferred else ()
        done = AssistantMessage((TextContent("done"),), model.provider, model.model_id, model.api)
        script: list[AssistantMessage] = []
        for index, (target, arguments) in enumerate(tasks):
            if target in deferred:
                search = ToolCallContent(f"search{index}", SEARCH, {"query": target.name})
                script.append(replace(done, content=(search,), stop_reason="tool_use"))
            call = ToolCallContent(f"call{index}", target.name, arguments)
            if mode == "gateway":
                call = ToolCallContent(call.id, INVOKE, {"name": target.name, "arguments": arguments})
            script.extend([replace(done, content=(call,), stop_reason="tool_use"), done])
        provider = FauxProvider(script)
        registry = ProviderRegistry()
        registry.register(model.api, provider)
        profile = AgentProfile("audit", "Use the requested tools.", plugins)
        agent = assemble_agent(profile, cwd=Path.cwd(), registry=registry, model=model, extra_tools=static).session
        for index, (target, _) in enumerate(tasks):
            if mode == "dynamic_top1":
                agent.replace_tools_for_owner("dynamic", [target])
            prompt = ("log " * 100_000 if index == 0 else "") + f"Use {target.name}"
            await agent.prompt(prompt).result()
        if any(getattr(message, "is_error", False) for message in agent.active_messages):
            raise RuntimeError(f"Failed to dispatch a fixture in {mode}")
        await agent.aclose()
        encode = build_responses_payload if responses else build_completions_payload
        payloads = [encode(request) for request in provider.requests]
        key = "input" if responses else "messages"
        changes = sum(
            _serialize(prev["tools"]) != _serialize(curr["tools"]) or prev.get("instructions") != curr.get("instructions")
            or _serialize(prev[key]) != _serialize(curr[key][:len(prev[key])])
            for prev, curr in pairwise(payloads)
        )
        declarations = _serialize(payloads[0]["tools"])
        results.append({
            "mode": mode, "api": model.api, "catalog_size": len(tools), "initial_tools_bytes": len(declarations.encode()),
            "estimated_initial_tools_tokens": estimate_text_tokens(declarations), "requests": len(payloads),
            "prefix_changes": changes, "final_history_bytes": len(_serialize(payloads[-1][key]).encode()),
        })
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(compare()), indent=2))
