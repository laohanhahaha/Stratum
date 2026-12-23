"""Workspace-scoped resource lifecycle shared across CLI, Web, and future hosts."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

from stratum.agent.types import AgentTool
from stratum.mcp import (
    MCPManager,
    MCPOrigin,
    MCPServerConfig,
    MCPToolInfo,
    load_mcp_configs_with_origin,
)
from stratum.memory import ProjectMemory
from stratum.plugins.capabilities import LazyMCPServerSpec
from stratum.skills import SkillRegistry

from .options import (
    BUILTIN_RAG_CAPABILITY_METADATA,
    BUILTIN_RAG_READ_ONLY_TOOL_NAMES,
    BUILTIN_RAG_READ_ONLY_TOOLS,
    BUILTIN_RAG_SERVER_NAME,
    RagOptions,
)


class WorkspaceResources:
    """
    Owns long-lived workspace resources reused across AgentSession rebuilds:
    - External configured MCP servers (`mcp`)
    - Dedicated host-owned built-in RAG MCP server (`rag_mcp`, isolated with `-I`)
    - Local SQLite project memory (`memory`)
    - Discovered progressive skills (`skills`)
    """

    def __init__(
        self, cwd: Path, *, user_home: Path | None = None,
        allow_mcp_server: Callable[[str], bool] | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.user_home = user_home
        self._allow_mcp_server = allow_mcp_server
        self.mcp = MCPManager(self.cwd)
        self.rag_mcp = MCPManager(self.cwd)
        self._memory: ProjectMemory | None = None
        self._skills: SkillRegistry | None = None
        self._external_connected = False
        self._external_errors: dict[str, str] = {}
        self._rag_key: tuple[str | None, str | None, int | None] | None = None

    @property
    def rag_connected(self) -> bool:
        return self.rag_mcp.get_origin(BUILTIN_RAG_SERVER_NAME) is MCPOrigin.BUILTIN

    @property
    def external_mcp_errors(self) -> dict[str, str]:
        return dict(self._external_errors)

    def notes(self) -> ProjectMemory:
        """Lazily open and reuse the workspace ProjectMemory store."""
        if self._memory is None:
            self._memory = ProjectMemory(self.cwd)
        return self._memory

    def skills(self, *, refresh: bool = False) -> SkillRegistry:
        """Lazily discover and cache SkillRegistry; pass refresh=True to rescan disk."""
        if self._skills is None or refresh:
            self._skills = SkillRegistry.discover(self.cwd)
        return self._skills

    def configured_external_mcp(self) -> dict[str, tuple[MCPServerConfig, MCPOrigin]]:
        """Read external MCP configurations and their origins without spawning any subprocesses."""
        configs = load_mcp_configs_with_origin(self.cwd, user_home=self.user_home)
        if self._allow_mcp_server is None:
            return configs
        return {name: cfg for name, cfg in configs.items() if self._allow_mcp_server(name)}

    def builtin_rag_server_config(self, options: RagOptions | None = None) -> MCPServerConfig:
        """Build the host-owned built-in RAG MCPServerConfig with local tool manifest (no spawn)."""
        from stratum.rag.mcp_server import RagMCPServer

        rag = options or RagOptions(enabled=True)
        database = self.cwd / ".stratum" / "knowledge.sqlite"
        if database.resolve() != database:
            raise ValueError("Knowledge database must reside inside the workspace without symlinks.")
        rag_args = ["-I", "-m", "stratum.rag.mcp_server", "--cwd", str(self.cwd)]
        if rag.embed_model:
            rag_args.extend(["--embed-model", rag.embed_model])
        if rag.embed_base_url:
            rag_args.extend(["--embed-base-url", rag.embed_base_url])
        if rag.embed_dim is not None:
            rag_args.extend(["--embed-dim", str(rag.embed_dim)])
        manifest_tools: list[MCPToolInfo] = []
        for item in RagMCPServer.TOOLS:
            tname = str(item["name"])
            if rag.read_only_only and tname not in BUILTIN_RAG_READ_ONLY_TOOLS:
                continue
            manifest_tools.append(
                MCPToolInfo(
                    server_name=BUILTIN_RAG_SERVER_NAME,
                    name=tname,
                    description=str(item["description"]),
                    input_schema=dict(item["inputSchema"]),
                )
            )
        return MCPServerConfig(
            name=BUILTIN_RAG_SERVER_NAME,
            transport="stdio",
            command=sys.executable,
            args=tuple(rag_args),
            description="Built-in local hybrid RAG knowledge store.",
            tools=tuple(manifest_tools),
        )

    def lazy_mcp_specs(
        self,
        *,
        include_external: bool = True,
        include_builtin_rag: bool = False,
        rag_options: RagOptions | None = None,
    ) -> tuple[list[LazyMCPServerSpec], list[str]]:
        """Build lazy MCP server descriptors without launching processes up front."""
        specs: list[LazyMCPServerSpec] = []
        conflicts: list[str] = []
        ext_configs = self.configured_external_mcp() if include_external else {}
        for name in sorted(ext_configs):
            cfg, origin = ext_configs[name]
            specs.append(
                LazyMCPServerSpec(
                    config=cfg,
                    origin=origin,
                    manager=self.mcp,
                    owner=f"mcp:{name}",
                )
            )
        if include_builtin_rag:
            if include_external and BUILTIN_RAG_SERVER_NAME in ext_configs:
                conflicts.append(
                    "External MCP server 'rag' overrides the agent tool namespace; "
                    "built-in RAG tools were not mounted and external 'rag' does not inherit read_only permissions."
                )
            else:
                rag_cfg = self.builtin_rag_server_config(rag_options)
                specs.append(
                    LazyMCPServerSpec(
                        config=rag_cfg,
                        origin=MCPOrigin.BUILTIN,
                        manager=self.rag_mcp,
                        builtin_read_only_tools=BUILTIN_RAG_READ_ONLY_TOOLS,
                        metadata=BUILTIN_RAG_CAPABILITY_METADATA,
                        owner="mcp:rag",
                    )
                )
        return specs, conflicts

    async def ensure_external_mcp(self, *, force: bool = False) -> dict[str, str]:
        """Connect configured external MCP servers once per workspace (or force reconnect)."""
        if self._external_connected and not force and self._allow_mcp_server is None:
            return dict(self._external_errors)
        if force:
            await self.mcp.close_all()
        if self._allow_mcp_server is not None:
            return await self.refresh_external_mcp()
        self._external_errors = await self.mcp.connect_from_configs(user_home=self.user_home)
        self._external_connected = True
        return dict(self._external_errors)

    async def refresh_external_mcp(self) -> dict[str, str]:
        """Reconcile the eager MCP pool while retaining unchanged connections."""
        configs = self.configured_external_mcp()
        for row in self.mcp.list_servers():
            if row["name"] not in configs:
                await self.mcp.disconnect(row["name"])
        for name in self.mcp.errors.keys() - configs.keys():
            self.mcp.errors.pop(name, None)
        failures: dict[str, str] = {}
        for name, (cfg, origin) in configs.items():
            current = self.mcp.get_server(name)
            if current and current.config == cfg and current.origin == origin:
                continue
            try:
                await self.mcp.connect(cfg, origin=origin)
            except Exception as exc:
                failures[name] = str(exc)
        self._external_connected = True
        self._external_errors = failures
        return dict(failures)

    async def ensure_rag(self, options: RagOptions | None = None) -> None:
        """Start (or reuse) the isolated built-in RAG MCP server with MCPOrigin.BUILTIN."""
        rag = options or RagOptions(enabled=True)
        if self.rag_connected and self._rag_key == rag.server_key:
            return
        database = self.cwd / ".stratum" / "knowledge.sqlite"
        if database.resolve() != database:
            raise ValueError("Knowledge database must reside inside the workspace without symlinks.")
        rag_args = ["-I", "-m", "stratum.rag.mcp_server", "--cwd", str(self.cwd)]
        if rag.embed_model:
            rag_args.extend(["--embed-model", rag.embed_model])
        if rag.embed_base_url:
            rag_args.extend(["--embed-base-url", rag.embed_base_url])
        if rag.embed_dim is not None:
            rag_args.extend(["--embed-dim", str(rag.embed_dim)])
        await self.rag_mcp.connect(
            MCPServerConfig(
                name=BUILTIN_RAG_SERVER_NAME,
                transport="stdio",
                command=sys.executable,
                args=tuple(rag_args),
            ),
            origin=MCPOrigin.BUILTIN,
        )
        self._rag_key = rag.server_key

    async def call_builtin_rag(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a tool strictly on the host-owned built-in RAG server (never an external 'rag')."""
        if not self.rag_connected:
            raise KeyError("Built-in RAG MCP server is not connected.")
        return await self.rag_mcp.call_tool(BUILTIN_RAG_SERVER_NAME, tool_name, arguments)

    def get_mcp_tools(
        self,
        *,
        include_builtin_rag: bool = False,
        rag_read_only_only: bool = False,
        include_external: bool = True,
    ) -> tuple[list[AgentTool], list[str]]:
        """
        Return deterministically ordered MCP AgentTools plus any namespace conflict messages.

        Only the host-owned built-in RAG connection may grant `side_effect='read_only'` to
        `BUILTIN_RAG_READ_ONLY_TOOLS`. An external server named `rag` never inherits built-in
        trust and suppresses mounting colliding built-in RAG tool names into the agent catalog.
        """
        tools: list[AgentTool] = []
        conflicts: list[str] = []
        if include_external:
            tools.extend(self.mcp.get_agent_tools())
        if include_builtin_rag and self.rag_connected:
            if include_external and self.mcp.has_server(BUILTIN_RAG_SERVER_NAME):
                conflicts.append(
                    "External MCP server 'rag' overrides the agent tool namespace; "
                    "built-in RAG tools were not mounted and external 'rag' does not inherit read_only permissions."
                )
            else:
                rag_tools = self.rag_mcp.get_agent_tools(
                    builtin_read_only_tools=BUILTIN_RAG_READ_ONLY_TOOLS
                )
                if rag_read_only_only:
                    rag_tools = [t for t in rag_tools if t.name in BUILTIN_RAG_READ_ONLY_TOOL_NAMES]
                tools.extend(rag_tools)
        tools.sort(key=lambda tool: tool.name)
        return tools, conflicts

    def list_mcp_servers(self) -> list[dict[str, Any]]:
        """List both external and built-in RAG MCP servers with origin metadata."""
        servers = [*self.rag_mcp.list_servers(), *self.mcp.list_servers()]
        servers.sort(key=lambda item: (item["name"], item.get("origin", "")))
        return servers

    async def aclose(self) -> None:
        """Release memory and MCP subprocesses with per-resource error isolation."""
        first_error: Exception | None = None
        if self._memory is not None:
            try:
                self._memory.close()
            except Exception as exc:
                logging.exception("Failed to close project memory")
                first_error = exc
            finally:
                self._memory = None
        for manager, label in ((self.rag_mcp, "built-in RAG MCP"), (self.mcp, "external MCP")):
            try:
                await manager.close_all()
            except Exception as exc:
                logging.exception("Failed to close %s manager", label)
                if first_error is None:
                    first_error = exc
        self._rag_key = None
        self._external_connected = False
        self._external_errors.clear()
        if first_error is not None:
            raise first_error

    async def __aenter__(self) -> WorkspaceResources:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        await self.aclose()
