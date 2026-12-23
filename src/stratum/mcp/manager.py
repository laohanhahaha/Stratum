"""MCP server config discovery, connection lifecycle manager, and AgentTool adapter."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent.types import AgentTool, AgentToolResult, ToolSideEffect
from stratum.tools.base import truncate_output

from .client import HttpMCPClient, MCPClient, MCPServerConfig, MCPToolInfo, StdioMCPClient


class MCPOrigin(StrEnum):
    """Host-recorded origin of a connected MCP server."""

    BUILTIN = "builtin"
    USER_CONFIG = "user_config"
    PROJECT_CONFIG = "project_config"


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
        auth_env_raw = raw.get("auth_env")
        auth_env = (
            tuple(str(item).strip() for item in auth_env_raw if str(item).strip())
            if isinstance(auth_env_raw, list)
            else ()
        )
        tools_manifest: list[MCPToolInfo] = []
        raw_tools = raw.get("tools")
        if isinstance(raw_tools, list):
            for t in raw_tools:
                if not isinstance(t, dict):
                    continue
                tname = str(t.get("name", "")).strip()
                if not tname:
                    continue
                tdesc = str(t.get("description", "")).strip() or f"MCP tool '{tname}' from server '{name}'."
                tschema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else t.get("parameters")
                if not isinstance(tschema, dict):
                    tschema = {"type": "object", "properties": {}}
                tools_manifest.append(
                    MCPToolInfo(
                        server_name=str(name),
                        name=tname,
                        description=tdesc,
                        input_schema=tschema,
                    )
                )
        version_raw = raw.get("version")
        out[str(name)] = MCPServerConfig(
            name=str(name),
            transport="http" if transport == "http" else "stdio",
            command=str(raw["command"]) if raw.get("command") else None,
            args=args,
            env=env,
            url=str(raw["url"]) if raw.get("url") else None,
            headers=headers,
            timeout_sec=float(raw.get("timeout_sec", 30.0)),
            description=str(raw.get("description", "")).strip(),
            tools=tuple(tools_manifest),
            auth_env=auth_env,
            version=str(version_raw).strip() if isinstance(version_raw, str) and version_raw.strip() else None,
        )
    return out


def load_mcp_configs_with_origin(
    cwd: Path, *, user_home: Path | None = None
) -> dict[str, tuple[MCPServerConfig, MCPOrigin]]:
    """Load MCP configs with origin tracking; project config overrides user config."""
    home = user_home or Path.home()
    merged: dict[str, tuple[MCPServerConfig, MCPOrigin]] = {
        name: (cfg, MCPOrigin.USER_CONFIG)
        for name, cfg in _parse_mcp_json(home / ".stratum" / "mcp.json").items()
    }
    for name, cfg in _parse_mcp_json(cwd.resolve() / ".stratum" / "mcp.json").items():
        merged[name] = (cfg, MCPOrigin.PROJECT_CONFIG)
    return merged


def load_mcp_configs(cwd: Path, *, user_home: Path | None = None) -> dict[str, MCPServerConfig]:
    """Load MCP server configs from ~/.stratum/mcp.json overridden by <cwd>/.stratum/mcp.json."""
    return {
        name: cfg
        for name, (cfg, _origin) in load_mcp_configs_with_origin(cwd, user_home=user_home).items()
    }


class MCPToolAdapter:
    """Adapts a discovered MCP server tool into a namespaced stratum AgentTool (`mcp__<server>__<tool>`)."""

    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    def __init__(
        self,
        client: MCPClient,
        info: MCPToolInfo,
        *,
        origin: MCPOrigin = MCPOrigin.PROJECT_CONFIG,
        side_effect: ToolSideEffect | None = None,
    ) -> None:
        if side_effect is not None and side_effect not in ("read_only", "mutating", "external"):
            raise ValueError(f"Invalid tool side_effect: {side_effect!r}")
        self._client = client
        self._info = info
        self.origin = origin
        self.side_effect = side_effect
        self.name = f"mcp__{_sanitize_ident(info.server_name)}__{_sanitize_ident(info.name)}"
        self.description = f"[MCP:{info.server_name}] {info.description}"

    @classmethod
    def for_tool(
        cls,
        client: MCPClient,
        info: MCPToolInfo,
        *,
        origin: MCPOrigin = MCPOrigin.PROJECT_CONFIG,
        side_effect: ToolSideEffect | None = None,
    ) -> MCPToolAdapter:
        bound_cls = type(
            f"MCPTool_{_sanitize_ident(info.server_name)}_{_sanitize_ident(info.name)}",
            (cls,),
            {"parameters": info.input_schema},
        )
        return bound_cls(client, info, origin=origin, side_effect=side_effect)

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
    origin: MCPOrigin = MCPOrigin.PROJECT_CONFIG


class MCPManager:
    """Manages active MCP server connections, tool adaptation, and clean subprocess shutdown."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._servers: dict[str, ConnectedMCPServer] = {}
        self._connect_locks: dict[str, asyncio.Lock] = {}
        self.errors: dict[str, str] = {}
        self.connect_count: int = 0
        self.server_connect_counts: dict[str, int] = {}

    def has_server(self, name: str) -> bool:
        return name in self._servers

    def get_server(self, name: str) -> ConnectedMCPServer | None:
        return self._servers.get(name)

    def get_origin(self, name: str) -> MCPOrigin | None:
        conn = self._servers.get(name)
        return conn.origin if conn is not None else None

    def _lock_for(self, name: str) -> asyncio.Lock:
        lock = self._connect_locks.get(name)
        if lock is None:
            lock = asyncio.Lock()
            self._connect_locks[name] = lock
        return lock

    async def ensure_connected(
        self,
        config: MCPServerConfig,
        *,
        origin: MCPOrigin = MCPOrigin.PROJECT_CONFIG,
    ) -> ConnectedMCPServer:
        """Lazily connect an MCP server once; concurrent callers wait and reuse the live connection."""
        existing = self._servers.get(config.name)
        if existing is not None:
            return existing
        async with self._lock_for(config.name):
            existing = self._servers.get(config.name)
            if existing is not None:
                return existing
            return await self.connect(config, origin=origin)

    async def connect(
        self,
        config: MCPServerConfig,
        *,
        origin: MCPOrigin = MCPOrigin.PROJECT_CONFIG,
    ) -> ConnectedMCPServer:
        # Close existing connection with the same name before reconnecting
        if config.name in self._servers:
            await self.disconnect(config.name)

        client: MCPClient = (
            HttpMCPClient(config) if config.transport == "http" else StdioMCPClient(config, cwd=self.cwd)
        )
        self.connect_count += 1
        self.server_connect_counts[config.name] = self.server_connect_counts.get(config.name, 0) + 1
        try:
            await client.initialize()
            tools = await client.list_tools()
        except BaseException as exc:
            await client.close()
            if isinstance(exc, Exception):
                self.errors[config.name] = str(exc)
            raise

        self.errors.pop(config.name, None)
        conn = ConnectedMCPServer(config=config, client=client, tools=tools, origin=origin)
        self._servers[config.name] = conn
        return conn

    async def connect_from_configs(self, *, user_home: Path | None = None) -> dict[str, str]:
        """Connect all servers declared in ~/.stratum/mcp.json and <cwd>/.stratum/mcp.json."""
        configs = load_mcp_configs_with_origin(self.cwd, user_home=user_home)
        failures: dict[str, str] = {}
        for name, (cfg, origin) in configs.items():
            try:
                await self.connect(cfg, origin=origin)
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
        first_error: Exception | None = None
        for name in list(self._servers.keys()):
            try:
                await self.disconnect(name)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def get_tool_adapter(
        self,
        server_name: str,
        tool_name: str,
        *,
        builtin_read_only_tools: Collection[str] = (),
    ) -> MCPToolAdapter | None:
        """Return an MCPToolAdapter for a single tool on an already-connected server."""
        conn = self._servers.get(server_name)
        if conn is None:
            return None
        allowlist = frozenset(builtin_read_only_tools)
        for info in conn.tools:
            if info.name == tool_name:
                side_effect: ToolSideEffect | None = (
                    "read_only"
                    if conn.origin is MCPOrigin.BUILTIN and info.name in allowlist
                    else None
                )
                return MCPToolAdapter.for_tool(
                    conn.client,
                    info,
                    origin=conn.origin,
                    side_effect=side_effect,
                )
        return None

    def get_agent_tools(self, *, builtin_read_only_tools: Collection[str] = ()) -> list[AgentTool]:
        """Return deterministically sorted AgentTool adapters for all connected MCP servers."""
        allowlist = frozenset(builtin_read_only_tools)
        adapters: list[AgentTool] = []
        for sname in sorted(self._servers):
            conn = self._servers[sname]
            for info in sorted(conn.tools, key=lambda t: t.name):
                side_effect: ToolSideEffect | None = (
                    "read_only"
                    if conn.origin is MCPOrigin.BUILTIN and info.name in allowlist
                    else None
                )
                adapters.append(
                    MCPToolAdapter.for_tool(
                        conn.client,
                        info,
                        origin=conn.origin,
                        side_effect=side_effect,
                    )
                )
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
                    "origin": conn.origin.value,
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
