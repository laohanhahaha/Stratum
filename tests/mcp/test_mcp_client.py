"""End-to-end tests for MCP stdio & Streamable HTTP JSON-RPC 2.0 clients, config loading, and AgentSession integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from stratum.agent import AgentSession
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    UserMessage,
    compute_usage,
)
from stratum.mcp import HttpMCPClient, MCPManager, MCPServerConfig, load_mcp_configs
from stratum.session import SessionManager


@pytest.mark.asyncio
async def test_stdio_mcp_end_to_end_with_demo_server_and_agent_session(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    mgr = MCPManager(tmp_path)
    try:
        conn = await mgr.connect(
            MCPServerConfig(
                name="demo",
                transport="stdio",
                command=sys.executable,
                args=("-m", "stratum.mcp.demo_server"),
            )
        )
        assert conn.client.server_info.get("name") == "stratum-demo-mcp"
        tool_names = {t.name for t in conn.tools}
        assert {"eval_math", "kv_set", "kv_get", "workspace_file_stats"}.issubset(tool_names)

        # Stateful kv_set -> kv_get roundtrip over real stdio pipe
        r_set = await mgr.call_tool("demo", "kv_set", {"key": "k1", "value": "hello-mcp"})
        assert not r_set["is_error"]
        r_get = await mgr.call_tool("demo", "kv_get", {"key": "k1"})
        assert not r_get["is_error"]
        assert r_get["text"] == "hello-mcp"

        # Structured error handling
        r_miss = await mgr.call_tool("demo", "kv_get", {"key": "does-not-exist"})
        assert r_miss["is_error"] is True

        # AgentSession executing namespaced MCPToolAdapter end-to-end
        model = ModelSpec(provider="faux", model_id="mcp-test", api="faux", context_window=32_000, max_output_tokens=2048)

        def _handler(req: LLMRequest, _idx: int) -> AssistantMessage:
            last = req.messages[-1] if req.messages else None
            usage = compute_usage(input_tokens=80, output_tokens=20)
            if isinstance(last, UserMessage):
                return AssistantMessage(
                    content=(
                        ToolCallContent(
                            id="mcp_tc_1",
                            name="mcp__demo__eval_math",
                            arguments={"expression": "(12 + 8) * 3"},
                        ),
                    ),
                    provider="faux",
                    model="mcp-test",
                    api="faux",
                    usage=usage,
                    stop_reason="tool_use",
                )
            return AssistantMessage(
                content=(TextContent(text="The MCP math tool returned 60."),),
                provider="faux",
                model="mcp-test",
                api="faux",
                usage=usage,
                stop_reason="stop",
            )

        reg = ProviderRegistry()
        reg.register("faux", FauxProvider(handler=_handler))
        agent = AgentSession(
            model=model,
            session=SessionManager.in_memory(cwd=str(tmp_path)),
            tools=mgr.get_agent_tools(),
            registry=reg,
        )
        stream = agent.prompt("Compute (12 + 8) * 3 using MCP")
        await stream.result()

        joined = "\n".join(m.text for m in agent.active_messages)
        assert "(12 + 8) * 3 = 60" in joined
    finally:
        await mgr.close_all()


@pytest.mark.asyncio
async def test_http_mcp_client_supports_json_sse_and_session_header() -> None:
    seen_session_ids: list[str | None] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        seen_session_ids.append(request.headers.get("mcp-session-id"))
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")

        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-xyz"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock-http-mcp", "version": "1.0"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            # Respond with SSE-wrapped JSON-RPC frame (Streamable HTTP spec)
            frame = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "ping_remote",
                                "description": "Remote ping",
                                "inputSchema": {"type": "object", "properties": {}},
                            }
                        ]
                    },
                }
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text=f"event: message\ndata: {frame}\n\n",
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": "pong-remote"}], "isError": False},
                },
            )
        return httpx.Response(404)

    cfg = MCPServerConfig(name="remote", transport="http", url="http://mock.mcp/endpoint")
    client = HttpMCPClient(cfg)
    await client._http.aclose()
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    try:
        await client.initialize()
        assert client.server_info["name"] == "mock-http-mcp"
        tools = await client.list_tools()
        assert len(tools) == 1 and tools[0].name == "ping_remote"
        res = await client.call_tool("ping_remote", {})
        assert res.text == "pong-remote"
        assert not res.is_error
        # Subsequent requests after initialize carried Mcp-Session-Id
        assert "sess-xyz" in seen_session_ids[1:]
    finally:
        await client.close()


def test_load_mcp_configs_project_overrides_user(tmp_path: Path) -> None:
    user_home = tmp_path / "home"
    proj = tmp_path / "workspace"
    (user_home / ".stratum").mkdir(parents=True)
    (proj / ".stratum").mkdir(parents=True)

    (user_home / ".stratum" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "shared": {"command": "python", "args": ["user_ver.py"]},
                    "user_only": {"transport": "http", "url": "http://localhost:9000/mcp"},
                }
            }
        ),
        encoding="utf-8",
    )
    (proj / ".stratum" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "shared": {"command": "python", "args": ["proj_ver.py"]},
                }
            }
        ),
        encoding="utf-8",
    )

    cfgs = load_mcp_configs(proj, user_home=user_home)
    assert set(cfgs.keys()) == {"shared", "user_only"}
    assert cfgs["shared"].args == ("proj_ver.py",)
    assert cfgs["user_only"].transport == "http"
