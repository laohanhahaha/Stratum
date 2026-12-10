"""MCP server config discovery, connection lifecycle manager, and AgentTool adapter."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentTool, AgentToolResult
from stratum.tools.base import truncate_output

from .client import HttpMCPClient, MCPClient, MCPServerConfig, MCPToolInfo, StdioMCPClient


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip())
    return cleaned.strip("_") or "mcp"


def _parse_mcp_json(path: Path) -> dict[str, MCPServerConfig]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    servers_obj = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers_obj, dict):
        return {}
    out: dict[str, MCPServerConfig] = {}
    for name, raw in servers_obj.items():
        if not isinstance(raw, dict):
            continue
        transport = str(raw.get("transport") or ("http" if raw.get("url") else "stdio")).lower()
        if transport not in ("stdio", "http"):
            continue
        args_raw = raw.get("args")
        args = tuple(str(a) for a in args_raw) if isinstance(args_raw, list) else ()
        env_raw = raw.get("env")
        env = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else {}
        headers_raw = raw.get("headers")
        headers = {str(k): str(v) for k, v in headers_raw.items()} if isinstance(headers_raw, dict) else {}
        out[str(name)] = MCPServerConfig(
            name=str(name),
            transport="http" if transport == "http" else "stdio",
            command=str(raw["command"]) if raw.get("command") else None,
            args=args,
            env=env,
            url=str(raw["url"]) if raw.get("url") else None,
            headers=headers,
            timeout_sec=float(raw.get("timeout_sec", 30.0)),
        )
    return out


def load_mcp_configs(cwd: Path, *, user_home: Path | None = None) -> dict[str, MCPServerConfig]:
    """Load MCP server configs from ~/.stratum/mcp.json overridden by <cwd>/.stratum/mcp.json."""
    home = user_home or Path.home()
    merged = _parse_mcp_json(home / ".stratum" / "mcp.json")
    merged.update(_parse_mcp_json(cwd.resolve() / ".stratum" / "mcp.json"))
    return merged


class MCPToolAdapter:
    """Adapts a discovered MCP server tool into a namespaced stratum AgentTool (`mcp__<server>__<tool>`)."""

    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    def __init__(self, client: MCPClient, info: MCPToolInfo) -> None:
        self._client = client
        self._info = info
        self.name = f"mcp__{_sanitize_ident(info.server_name)}__{_sanitize_ident(info.name)}"
        self.description = f"[MCP:{info.server_name}] {info.description}"

    @classmethod
    def for_tool(cls, client: MCPClient, info: MCPToolInfo) -> MCPToolAdapter:
        bound_cls = type(
            f"MCPTool_{_sanitize_ident(info.server_name)}_{_sanitize_ident(info.name)}",
            (cls,),
            {"parameters": info.input_schema},
        )
        return bound_cls(client, info)

    async def execute(
        self,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentToolResult:
        try:
            res = await self._client.call_tool(self._info.name, args, cancel_event=cancel_event)
        except Exception as exc:
            return AgentToolResult.text(
                f"MCP tool '{self._info.server_name}/{self._info.name}' failed: {exc}",
                is_error=True,
                details={"op": "mcp", "server": self._info.server_name, "tool": self._info.name},
            )
        text, truncated = truncate_output(res.text)
        return AgentToolResult.text(
            text,
            is_error=res.is_error,
            details={
                "op": "mcp",
                "server": self._info.server_name,
                "tool": self._info.name,
                "truncated": truncated,
            },
        )


@dataclass(slots=True)
class ConnectedMCPServer:
    config: MCPServerConfig
    client: MCPClient
    tools: list[MCPToolInfo]


class MCPManager:
    """Manages active MCP server connections, tool adaptation, and clean subprocess shutdown."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._servers: dict[str, ConnectedMCPServer] = {}
        self.errors: dict[str, str] = {}

    async def connect(self, config: MCPServerConfig) -> ConnectedMCPServer:
        # Close existing connection with the same name before reconnecting
        if config.name in self._servers:
            await self.disconnect(config.name)

        client: MCPClient = (
            HttpMCPClient(config) if config.transport == "http" else StdioMCPClient(config, cwd=self.cwd)
        )
        try:
            await client.initialize()
            tools = await client.list_tools()
        except Exception as exc:
            await client.close()
            self.errors[config.name] = str(exc)
            raise

        self.errors.pop(config.name, None)
        conn = ConnectedMCPServer(config=config, client=client, tools=tools)
        self._servers[config.name] = conn
        return conn

    async def connect_from_configs(self, *, user_home: Path | None = None) -> dict[str, str]:
        """Connect all servers declared in ~/.stratum/mcp.json and <cwd>/.stratum/mcp.json."""
        configs = load_mcp_configs(self.cwd, user_home=user_home)
        failures: dict[str, str] = {}
        for name, cfg in configs.items():
            try:
                await self.connect(cfg)
            except Exception as exc:
                failures[name] = str(exc)
        return failures

    async def disconnect(self, name: str) -> bool:
        conn = self._servers.pop(name, None)
        if conn is None:
            return False
        await conn.client.close()
        return True

    async def close_all(self) -> None:
        for name in list(self._servers.keys()):
            await self.disconnect(name)

    def get_agent_tools(self) -> list[AgentTool]:
        """Return deterministically sorted AgentTool adapters for all connected MCP servers."""
        adapters: list[AgentTool] = []
        for sname in sorted(self._servers):
            conn = self._servers[sname]
            for info in sorted(conn.tools, key=lambda t: t.name):
                adapters.append(MCPToolAdapter.for_tool(conn.client, info))
        return adapters

    async def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        conn = self._servers.get(server_name)
        if conn is None:
            raise KeyError(f"MCP server '{server_name}' is not connected.")
        res = await conn.client.call_tool(tool_name, arguments)
        return {
            "text": res.text,
            "is_error": res.is_error,
            "structured_content": res.structured_content,
        }

    def list_servers(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in sorted(self._servers):
            conn = self._servers[name]
            out.append(
                {
                    "name": name,
                    "transport": conn.config.transport,
                    "command": conn.config.command,
                    "args": list(conn.config.args),
                    "url": conn.config.url,
                    "server_info": conn.client.server_info,
                    "tools": [
                        {
                            "name": t.name,
                            "namespaced_name": f"mcp__{_sanitize_ident(name)}__{_sanitize_ident(t.name)}",
                            "description": t.description,
                            "input_schema": t.input_schema,
                        }
                        for t in conn.tools
                    ],
                }
            )
        return out
