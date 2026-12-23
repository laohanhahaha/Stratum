"""Built-in zero-dependency stdio MCP server for local demos and end-to-end JSON-RPC testing."""

from __future__ import annotations

import ast
import json
import operator
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .client import MCP_PROTOCOL_VERSION, MCPToolInfo

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_math(expr: str) -> float | int:
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large (max 100)")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _eval(tree)


class DemoMCPServer:
    """Minimal spec-compliant stdio MCP server exposing 3 local utility tools."""

    TOOLS: tuple[dict[str, Any], ...] = (
        {
            "name": "eval_math",
            "description": "Safely evaluate an arithmetic expression using AST parsing (no eval).",
            "inputSchema": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Arithmetic expression, e.g. '(12 + 8) * 3'."}},
                "required": ["expression"],
            },
        },
        {
            "name": "kv_set",
            "description": "Store a key-value pair in the MCP server's in-memory scratchpad.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
        {
            "name": "kv_get",
            "description": "Read a key from the MCP server's in-memory scratchpad.",
            "inputSchema": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
        {
            "name": "workspace_file_stats",
            "description": "Count files by extension inside the current workspace directory.",
            "inputSchema": {
                "type": "object",
                "properties": {"subdir": {"type": "string", "description": "Optional relative subdirectory."}},
            },
        },
    )

    def __init__(self, cwd: Path | None = None) -> None:
        self.cwd = (cwd or Path.cwd()).resolve()
        self._kv: dict[str, str] = {}

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        raw_params = msg.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        # Notifications have no id and expect no response
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "stratum-demo-mcp", "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(self.TOOLS)}}
        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tname = str(params.get("name", ""))
        raw_args = params.get("arguments")
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        try:
            if tname == "eval_math":
                expr = str(args.get("expression", "")).strip()
                val = _safe_eval_math(expr)
                return self._ok(req_id, f"{expr} = {val}")
            if tname == "kv_set":
                k = str(args.get("key", ""))
                v = str(args.get("value", ""))
                self._kv[k] = v
                return self._ok(req_id, f"Stored key '{k}'.")
            if tname == "kv_get":
                k = str(args.get("key", ""))
                if k not in self._kv:
                    return self._err(req_id, f"Key '{k}' not found.")
                return self._ok(req_id, self._kv[k])
            if tname == "workspace_file_stats":
                subdir = str(args.get("subdir", "")).strip()
                target = (self.cwd / subdir).resolve() if subdir else self.cwd
                try:
                    target.relative_to(self.cwd)
                except ValueError:
                    return self._err(req_id, "Path escapes workspace.")
                counts: Counter[str] = Counter()
                ignored = {".git", ".venv", "node_modules", "__pycache__", "dist", ".pytest_cache"}
                if target.exists():
                    for p in target.rglob("*"):
                        if any(part in ignored for part in p.parts):
                            continue
                        if p.is_file():
                            counts[p.suffix.lower() or "(no ext)"] += 1
                summary = ", ".join(f"{ext}: {cnt}" for ext, cnt in counts.most_common(12))
                return self._ok(req_id, f"Files under {target.name}: {summary or 'none'}")
            return self._err(req_id, f"Unknown tool: {tname}")
        except Exception as exc:
            return self._err(req_id, str(exc))

    def _ok(self, req_id: Any, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }

    def _err(self, req_id: Any, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": True},
        }


def demo_mcp_tool_manifest(server_name: str = "demo") -> tuple[MCPToolInfo, ...]:
    """Return local tool manifest entries matching DemoMCPServer.TOOLS without spawning a subprocess."""
    return tuple(
        MCPToolInfo(
            server_name=server_name,
            name=str(item["name"]),
            description=str(item["description"]),
            input_schema=dict(item["inputSchema"]),
        )
        for item in DemoMCPServer.TOOLS
    )


DEMO_MCP_TOOL_MANIFEST: tuple[MCPToolInfo, ...] = demo_mcp_tool_manifest("demo")


def run_stdio_server() -> int:
    server = DemoMCPServer()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        resp = server.handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stdio_server())
