"""MCP (Model Context Protocol) JSON-RPC 2.0 clients for stdio and Streamable HTTP transports."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from stratum.policy.sandbox import SandboxConfig, sanitize_environment

MCPTransport = Literal["stdio", "http"]
MCP_PROTOCOL_VERSION = "2024-11-05"


@dataclass(frozen=True, slots=True)
class MCPToolInfo:
    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    name: str
    transport: MCPTransport = "stdio"
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 30.0
    description: str = ""
    tools: tuple[MCPToolInfo, ...] = ()
    auth_env: tuple[str, ...] = ()
    version: str | None = None


@dataclass(frozen=True, slots=True)
class MCPCallResult:
    text: str
    is_error: bool = False
    raw_content: tuple[dict[str, Any], ...] = ()
    structured_content: dict[str, Any] | None = None


class MCPClient(Protocol):
    config: MCPServerConfig
    server_info: dict[str, Any]

    async def initialize(self) -> dict[str, Any]: ...
    async def list_tools(self) -> list[MCPToolInfo]: ...
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> MCPCallResult: ...
    async def close(self) -> None: ...


def _extract_mcp_content(result: dict[str, Any]) -> MCPCallResult:
    raw_items = result.get("content")
    items: list[dict[str, Any]] = [c for c in raw_items if isinstance(c, dict)] if isinstance(raw_items, list) else []
    parts: list[str] = []
    for item in items:
        ctype = item.get("type")
        if ctype == "text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
        elif ctype == "resource" and isinstance(item.get("resource"), dict):
            res = item["resource"]
            uri = res.get("uri", "")
            text = res.get("text")
            parts.append(f"[resource {uri}]\n{text}" if isinstance(text, str) else f"[resource {uri}]")
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    text = "\n".join(parts) if parts else json.dumps(result, ensure_ascii=False)
    structured = result.get("structuredContent")
    return MCPCallResult(
        text=text,
        is_error=bool(result.get("isError", False)),
        raw_content=tuple(items),
        structured_content=structured if isinstance(structured, dict) else None,
    )


def _parse_tools_page(server_name: str, result: dict[str, Any]) -> tuple[list[MCPToolInfo], str | None]:
    raw_tools = result.get("tools")
    tools: list[MCPToolInfo] = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            desc = str(item.get("description", "")).strip() or f"MCP tool '{name}' from server '{server_name}'."
            schema = item.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}
            tools.append(
                MCPToolInfo(
                    server_name=server_name,
                    name=name,
                    description=desc,
                    input_schema=schema,
                )
            )
    next_cursor = result.get("nextCursor")
    return tools, str(next_cursor) if isinstance(next_cursor, str) and next_cursor else None


class StdioMCPClient:
    """Async JSON-RPC 2.0 MCP client over subprocess stdio (newline-delimited JSON)."""

    def __init__(self, config: MCPServerConfig, *, cwd: Path) -> None:
        if not config.command:
            raise ValueError(f"Stdio MCP server '{config.name}' requires 'command'.")
        self.config = config
        self.cwd = cwd.resolve()
        self.server_info: dict[str, Any] = {}
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()

    async def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        assert self.config.command is not None
        env = sanitize_environment(self.cwd, config=SandboxConfig(mode="local"), prepend_venv_bin=True)
        env.update(self.config.env)
        cmd = self.config.command
        if (
            cmd in ("python", "python3")
            and len(self.config.args) >= 2
            and self.config.args[0] == "-m"
            and self.config.args[1].startswith("stratum.")
        ):
            cmd = sys.executable
        self._proc = await asyncio.create_subprocess_exec(
            cmd,
            *self.config.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.cwd),
            env=env,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                req_id = msg.get("id")
                if isinstance(req_id, int) and req_id in self._pending:
                    fut = self._pending.pop(req_id)
                    if not fut.done():
                        fut.set_result(msg)
        finally:
            # Fail any remaining waiters if server exited unexpectedly
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(ConnectionError(f"MCP stdio server '{self.config.name}' closed stdout."))
            self._pending.clear()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        await self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(encoded)
            await self._proc.stdin.drain()

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        await self._ensure_started()
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        eff_timeout = timeout or self.config.timeout_sec
        try:
            await self._send_json(payload)
            if cancel_event is None:
                resp = await asyncio.wait_for(fut, timeout=eff_timeout)
            else:
                cancel_task = asyncio.create_task(cancel_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {fut, cancel_task},
                        timeout=eff_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        raise TimeoutError(f"MCP request '{method}' timed out after {eff_timeout:.1f}s")
                    if cancel_task in done and fut not in done:
                        raise asyncio.CancelledError(f"MCP request '{method}' cancelled")
                    resp = await fut
                finally:
                    if not cancel_task.done():
                        cancel_task.cancel()
        finally:
            self._pending.pop(req_id, None)

        if "error" in resp and isinstance(resp["error"], dict):
            err = resp["error"]
            raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message', 'unknown error')}")
        result = resp.get("result")
        return result if isinstance(result, dict) else {}

    async def initialize(self) -> dict[str, Any]:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "stratum", "version": "0.1.0"},
            },
        )
        info = result.get("serverInfo")
        self.server_info = info if isinstance(info, dict) else {}
        await self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    async def list_tools(self) -> list[MCPToolInfo]:
        all_tools: list[MCPToolInfo] = []
        cursor: str | None = None
        for _ in range(20):  # Pagination safety bound
            params = {"cursor": cursor} if cursor else {}
            res = await self._request("tools/list", params)
            page, cursor = _parse_tools_page(self.config.name, res)
            all_tools.extend(page)
            if not cursor:
                break
        return all_tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> MCPCallResult:
        res = await self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=timeout,
            cancel_event=cancel_event,
        )
        return _extract_mcp_content(res)

    async def close(self) -> None:
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
        self._reader_task = None

        if self._proc is not None:
            if self._proc.stdin is not None:
                with contextlib.suppress(Exception):
                    self._proc.stdin.close()
            if self._proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        self._proc.kill()
                    with contextlib.suppress(Exception):
                        await self._proc.wait()
            self._proc = None


class HttpMCPClient:
    """Async JSON-RPC 2.0 MCP client over Streamable HTTP (JSON or SSE response)."""

    def __init__(self, config: MCPServerConfig) -> None:
        if not config.url:
            raise ValueError(f"HTTP MCP server '{config.name}' requires 'url'.")
        self.config = config
        self.server_info: dict[str, Any] = {}
        self._session_id: str | None = None
        self._next_id = 0
        self._http = httpx.AsyncClient(timeout=config.timeout_sec)

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.config.headers,
        }
        if self._session_id:
            hdrs["Mcp-Session-Id"] = self._session_id
        return hdrs

    def _parse_response_payload(self, resp: httpx.Response, req_id: int) -> dict[str, Any]:
        ctype = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in ctype:
            # Extract matching JSON-RPC frame from SSE stream
            last_obj: dict[str, Any] = {}
            for line in resp.text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    last_obj = parsed
                    if parsed.get("id") == req_id:
                        return parsed
            return last_obj
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        assert self.config.url is not None
        self._next_id += 1
        req_id = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        resp = await self._http.post(
            self.config.url,
            headers=self._headers(),
            json=payload,
            timeout=timeout or self.config.timeout_sec,
        )
        resp.raise_for_status()
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid

        body = self._parse_response_payload(resp, req_id)
        if "error" in body and isinstance(body["error"], dict):
            err = body["error"]
            raise RuntimeError(f"MCP HTTP error {err.get('code')}: {err.get('message', 'unknown error')}")
        result = body.get("result")
        return result if isinstance(result, dict) else {}

    async def initialize(self) -> dict[str, Any]:
        assert self.config.url is not None
        result = await self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "stratum", "version": "0.1.0"},
            },
        )
        info = result.get("serverInfo")
        self.server_info = info if isinstance(info, dict) else {}
        # Best-effort initialized notification
        with contextlib.suppress(Exception):
            await self._http.post(
                self.config.url,
                headers=self._headers(),
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
        return result

    async def list_tools(self) -> list[MCPToolInfo]:
        all_tools: list[MCPToolInfo] = []
        cursor: str | None = None
        for _ in range(20):
            params = {"cursor": cursor} if cursor else {}
            res = await self._request("tools/list", params)
            page, cursor = _parse_tools_page(self.config.name, res)
            all_tools.extend(page)
            if not cursor:
                break
        return all_tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> MCPCallResult:
        if cancel_event is not None and cancel_event.is_set():
            return MCPCallResult(text="MCP tool call cancelled.", is_error=True)
        res = await self._request("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        return _extract_mcp_content(res)

    async def close(self) -> None:
        await self._http.aclose()
