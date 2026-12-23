"""Phase A acceptance tests: minimal general agent, unified lazy discovery, and first-use initialization."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from stratum.agent import AgentToolResult
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    resolve_model,
)
from stratum.ai.deferred import INVOKE, SEARCH, decode_definitions, loaded_definitions
from stratum.ai.providers.openai_compat import build_completions_payload, build_responses_payload
from stratum.application import AgentFactory, WorkspaceResources
from stratum.context import compute_prefix_fingerprint
from stratum.context.compaction import CompactionResult
from stratum.mcp import DEMO_MCP_TOOL_MANIFEST, MCPManager, MCPOrigin, MCPServerConfig
from stratum.plugins import LazyCapability, LazyMCPServerSpec
from stratum.profiles import (
    GENERAL_RESIDENT_TOOLS,
    CodingProfile,
    GeneralAgentConfig,
    assemble_agent,
    build_general_agent,
)
from stratum.session import SessionManager
from stratum.skills import SkillRegistry

MODEL = ModelSpec("faux", "phase-a", "faux", context_window=64_000, max_output_tokens=4_096)
DONE = AssistantMessage((TextContent("done"),), "faux", "phase-a", "faux")


def _calls(*items: ToolCallContent) -> AssistantMessage:
    return replace(DONE, content=items, stop_reason="tool_use")


def _search(query: str, call_id: str = "s1") -> ToolCallContent:
    return ToolCallContent(call_id, SEARCH, {"query": query})


def _invoke(name: str, arguments: dict[str, Any], call_id: str = "i1") -> ToolCallContent:
    return ToolCallContent(call_id, INVOKE, {"name": name, "arguments": arguments})


def _faux_registry(responses: list[AssistantMessage]) -> tuple[ProviderRegistry, FauxProvider]:
    provider = FauxProvider(responses)
    reg = ProviderRegistry()
    reg.register("faux", provider)
    return reg, provider


async def test_general_agent_minimal_resident_tools_and_lazy_builtin_init(tmp_path: Path) -> None:
    """First-turn requests only contain minimal resident tools; built-in capabilities initialize on first use."""
    reg, provider = _faux_registry(
        [
            _calls(_search("写入文件", "s1")),
            _calls(_invoke("write", {"path": "hello.txt", "content": "hi stratum"}, "i1")),
            _calls(_invoke("write", {"path": "hello2.txt", "content": "hi again"}, "i2")),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            plan_mode=False,
        )
    )
    agent = assembled.session
    try:
        assert set(assembled.resident_tools) == set(GENERAL_RESIDENT_TOOLS)
        assert assembled.builtin_init_counts == {}
        report_before = assembled.capability_registry.status_report()
        assert report_before["initialized_count"] == 0
        assert report_before["discoverable_count"] >= 8

        await agent.prompt("create two files").result()

        # First request contains ONLY minimal resident tools, NOT write/edit/bash/grep/etc.
        first_tool_names = {t.name for t in provider.requests[0].tools}
        assert first_tool_names == set(GENERAL_RESIDENT_TOOLS)
        first_payload = build_completions_payload(provider.requests[0])
        assert "write" not in [t["function"]["name"] for t in first_payload["tools"]]
        assert "bash" not in [t["function"]["name"] for t in first_payload["tools"]]

        # Stable prefix across all turns.
        for prev, curr in zip(provider.requests, provider.requests[1:], strict=False):
            assert compute_prefix_fingerprint(prev) == compute_prefix_fingerprint(
                curr, prefix_message_count=len(prev.messages)
            )

        # `write` initialized once and reused on second call; untouched tools stay at 0.
        assert assembled.builtin_init_counts == {"write": 1}
        assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hi stratum"
        assert (tmp_path / "hello2.txt").read_text(encoding="utf-8") == "hi again"

        # Compare first-turn tool payload size vs CodingProfile (real measured comparison).
        coding = assemble_agent(CodingProfile.default(), cwd=tmp_path, model=MODEL, registry=reg).session
        general_bytes = len(json.dumps(first_payload["tools"], ensure_ascii=False).encode("utf-8"))
        coding_payload = build_completions_payload(
            replace(provider.requests[0], tools=coding.tool_schemas())
        )
        coding_bytes = len(json.dumps(coding_payload["tools"], ensure_ascii=False).encode("utf-8"))
        assert general_bytes < coding_bytes
    finally:
        await agent.aclose()


async def test_concurrent_first_use_initializes_lazy_factory_exactly_once(tmp_path: Path) -> None:
    """Concurrent first invocations of a lazy capability run its factory once and share the executor."""
    init_calls = 0
    closed_tools: list[str] = []
    started_init = asyncio.Event()
    release_init = asyncio.Event()

    class _SlowTool:
        name = "custom_calc"
        side_effect = "read_only"
        description = "Compute a value"
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
            "additionalProperties": False,
        }

        def __init__(self) -> None:
            self.invocations: list[int] = []

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del cancel_event
            self.invocations.append(int(args["n"]))
            return AgentToolResult.text(f"val={int(args['n']) * 2}")

    created_holder: list[_SlowTool] = []

    async def _factory() -> _SlowTool:
        nonlocal init_calls
        init_calls += 1
        started_init.set()
        await release_init.wait()
        inst = _SlowTool()
        created_holder.append(inst)
        return inst

    async def _closer(tool: Any) -> None:
        closed_tools.append(tool.name)

    lazy = LazyCapability(
        name="custom_calc",
        description=_SlowTool.description,
        parameters=dict(_SlowTool.parameters),
        factory=_factory,
        closer=_closer,
        side_effect="read_only",
    )

    reg, _provider = _faux_registry(
        [
            _calls(_search("custom_calc", "s1")),
            _calls(
                _invoke("custom_calc", {"n": 3}, "c1"),
                _invoke("custom_calc", {"n": 7}, "c2"),
            ),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            tool_execution_mode="parallel",
            lazy_capabilities=(lazy,),
        )
    )
    agent = assembled.session

    async def _release_soon() -> None:
        await asyncio.wait_for(started_init.wait(), timeout=3.0)
        await asyncio.sleep(0.02)
        release_init.set()

    releaser = asyncio.create_task(_release_soon())
    try:
        results = await agent.prompt("compute concurrently").result()
        await releaser
        tool_msgs = [m for m in results if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE]
        assert [m.text for m in tool_msgs] == ["val=6", "val=14"]
        assert init_calls == 1
        assert len(created_holder) == 1
        assert sorted(created_holder[0].invocations) == [3, 7]
        assert assembled.capability_registry.status_report()["capabilities"]["custom_calc"]["init_count"] == 1
    finally:
        await agent.aclose()
    assert closed_tools == ["custom_calc"]


async def test_lazy_factory_failure_and_cancellation_rollback_then_retry_succeeds(tmp_path: Path) -> None:
    """Failed or cancelled initialization leaves capability uninitialized so subsequent retry succeeds."""
    attempts = 0
    cancel_started = asyncio.Event()

    class _FlakyTool:
        name = "flaky_op"
        side_effect = "read_only"
        description = "Flaky operation"
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "additionalProperties": False,
        }

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del cancel_event
            return AgentToolResult.text(f"ok:{args['x']}")

    async def _factory() -> _FlakyTool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient backend error")
        if attempts == 2:
            cancel_started.set()
            await asyncio.Event().wait()
        return _FlakyTool()

    lazy = LazyCapability(
        name="flaky_op",
        description=_FlakyTool.description,
        parameters=dict(_FlakyTool.parameters),
        factory=_factory,
        side_effect="read_only",
    )

    reg, _provider = _faux_registry(
        [
            _calls(_search("flaky_op", "s1")),
            _calls(_invoke("flaky_op", {"x": "first"}, "i1")),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(cwd=tmp_path, model=MODEL, registry=reg, lazy_capabilities=(lazy,))
    )
    agent = assembled.session
    try:
        # Attempt 1: factory raises -> rolled back, not initialized.
        res1 = await agent.prompt("try 1").result()
        err_msg = next(m for m in res1 if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE)
        assert err_msg.is_error and "transient backend error" in err_msg.text
        assert assembled.capability_registry.state_of("flaky_op") == "discoverable"

        # Attempt 2: cancel during factory init -> rolled back cleanly.
        reg.register("faux", FauxProvider([_calls(_invoke("flaky_op", {"x": "second"}, "i2"))]))
        stream = agent.prompt("try 2")
        await asyncio.wait_for(cancel_started.wait(), timeout=3.0)
        await stream.aclose(grace=0.5)
        assert assembled.capability_registry.state_of("flaky_op") == "discoverable"

        # Attempt 3: retry succeeds and initializes once.
        agent.abandon()
        reg.register("faux", FauxProvider([_calls(_invoke("flaky_op", {"x": "third"}, "i3")), DONE]))
        res3 = await agent.prompt("try 3").result()
        ok_msg = next(m for m in res3 if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE)
        assert not ok_msg.is_error and ok_msg.text == "ok:third"
        assert assembled.capability_registry.state_of("flaky_op") == "initialized"
        assert attempts == 3
    finally:
        await agent.aclose()


async def test_lazy_mcp_manifest_zero_spawn_until_first_use_and_singleflight_reuse(tmp_path: Path) -> None:
    """Manifest-backed local MCP server has 0 spawns during startup/search, 1 on concurrent first use, and reuses."""
    manager = MCPManager(tmp_path)
    cfg = MCPServerConfig(
        name="demo",
        transport="stdio",
        command=sys.executable,
        args=("-m", "stratum.mcp.demo_server"),
        description="Local arithmetic and scratchpad MCP",
        tools=DEMO_MCP_TOOL_MANIFEST,
    )
    target = "mcp__demo__eval_math"
    reg, provider = _faux_registry(
        [
            _calls(_search(target, "s1")),
            _calls(
                _invoke(target, {"expression": "2 + 3"}, "c1"),
                _invoke(target, {"expression": "10 * 4"}, "c2"),
            ),
            _calls(_invoke(target, {"expression": "100 - 1"}, "c3")),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            tool_execution_mode="parallel",
            lazy_mcp_servers=(
                LazyMCPServerSpec(config=cfg, origin=MCPOrigin.PROJECT_CONFIG, manager=manager),
            ),
        )
    )
    try:
        # Startup: zero MCP process spawns, zero MCP tools in first turn prefix.
        assert manager.connect_count == 0
        assert not manager.has_server("demo")
        assert target not in {t.name for t in assembled.session.tool_schemas()}

        # Searching alone must NOT spawn the MCP server.
        assert [d["name"] for d in assembled.capability_registry.search(target)] == [target]
        assert manager.connect_count == 0

        # Execute full prompt: concurrent first calls + follow-up call -> exactly 1 MCP launch!
        results = await assembled.session.prompt("evaluate math").result()
        outputs = [m.text for m in results if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE]
        assert outputs == ["2 + 3 = 5", "10 * 4 = 40", "100 - 1 = 99"]
        assert manager.connect_count == 1
        assert manager.server_connect_counts == {"demo": 1}
        assert target not in json.dumps(build_completions_payload(provider.requests[0])["tools"])
    finally:
        await assembled.session.aclose()
        await manager.close_all()


async def test_lazy_mcp_without_manifest_discovers_server_first_then_connects_on_demand(
    tmp_path: Path,
) -> None:
    """When an MCP config lacks a local tool manifest, search discovers the server without starting it."""
    manager = MCPManager(tmp_path)
    cfg = MCPServerConfig(
        name="demo",
        transport="stdio",
        command=sys.executable,
        args=("-m", "stratum.mcp.demo_server"),
        description="Local math demo server",
    )
    connect_tool = "mcp_connect__demo"
    eval_tool = "mcp__demo__eval_math"
    reg, _provider = _faux_registry(
        [
            _calls(_search("demo", "s1")),
            _calls(_invoke(connect_tool, {}, "c1")),
            _calls(_search(eval_tool, "s2")),
            _calls(_invoke(eval_tool, {"expression": "(6 + 4) * 5"}, "c2")),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            lazy_mcp_servers=(
                LazyMCPServerSpec(config=cfg, origin=MCPOrigin.PROJECT_CONFIG, manager=manager),
            ),
        )
    )
    try:
        assert manager.connect_count == 0
        # Unrelated search never connects MCP.
        assembled.capability_registry.search("write")
        assert manager.connect_count == 0
        # Server search discovers mcp_connect__demo without connecting yet.
        assert [d["name"] for d in assembled.capability_registry.search("demo")] == [connect_tool]
        assert manager.connect_count == 0

        results = await assembled.session.prompt("use demo server").result()
        assert manager.connect_count == 1
        assert any(isinstance(m, ToolResultMessage) and m.text == "(6 + 4) * 5 = 50" for m in results)
    finally:
        await assembled.session.aclose()
        await manager.close_all()


async def test_plan_mode_revocation_and_branch_switch_prevent_unauthorized_lazy_init(
    tmp_path: Path,
) -> None:
    """Plan Mode, post-search revocation, and branch switching block execution before lazy factory init."""
    init_count = 0

    class _MutatingTool:
        name = "danger_write"
        side_effect = "mutating"
        description = "Mutate external resource"
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
            "additionalProperties": False,
        }

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del cancel_event
            return AgentToolResult.text(f"wrote:{args['v']}")

    def _make_tool() -> _MutatingTool:
        nonlocal init_count
        init_count += 1
        return _MutatingTool()

    allowed = {"danger_write"}
    lazy = LazyCapability(
        name="danger_write",
        description=_MutatingTool.description,
        parameters=dict(_MutatingTool.parameters),
        factory=_make_tool,
        side_effect="mutating",
    )

    # 1. Plan Mode blocks before init.
    reg, _ = _faux_registry([_calls(_search("danger_write")), _calls(_invoke("danger_write", {"v": "1"})), DONE])
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            plan_mode=True,
            lazy_capabilities=(lazy,),
            allowed_capabilities=allowed.__contains__,
        )
    )
    agent = assembled.session
    try:
        root = agent.session.append_message(UserMessage("root"))
        res_plan = await agent.prompt("try in plan").result()
        blocked = next(m for m in res_plan if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE)
        assert blocked.is_error and blocked.details.get("blocked")
        assert init_count == 0

        # 2. Switch to Build Mode, revoke permission during before_tool -> STILL 0 init!
        agent.set_plan_mode(False)
        allowed.clear()
        reg.register("faux", FauxProvider([_calls(_invoke("danger_write", {"v": "2"})), DONE]))
        res_revoked = await agent.prompt("try revoked").result()
        assert any(isinstance(m, ToolResultMessage) and "revoked" in m.text.lower() for m in res_revoked)
        assert init_count == 0

        # 3. Restore permission, switch branch back to root (before search) -> old search cannot be reused!
        allowed.add("danger_write")
        await agent.switch_branch(root.id, summarize=False)
        assert not loaded_definitions(agent.active_messages)
        reg.register("faux", FauxProvider([_calls(_invoke("danger_write", {"v": "3"})), DONE]))
        res_branch = await agent.prompt("try after branch switch").result()
        assert any(isinstance(m, ToolResultMessage) and m.is_error for m in res_branch)
        assert init_count == 0
    finally:
        await agent.aclose()


async def test_unified_skill_discovery_and_progressive_loading_with_native_search_compat(
    tmp_path: Path,
) -> None:
    """Skills are discovered via CapabilityRegistry without preloading bodies; native search stays valid."""
    skill_dir = tmp_path / ".stratum" / "skills" / "spatial-planning"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: spatial-planning\ndescription: Architectural layout and zoning guidelines\ntags: [architecture, 空间规划]\n---\n"
        "# Spatial Planning Playbook\nSECRET_BODY_LINE_ONLY_IN_LEVEL_2\n",
        encoding="utf-8",
    )
    (skill_dir / "references" / "checklist.md").write_text("Check daylighting ratios.", encoding="utf-8")

    skills = SkillRegistry.discover(tmp_path, user_skills_dir=tmp_path / "empty_user_skills")
    reg, provider = _faux_registry(
        [
            _calls(_search("空间规划", "s1")),
            _calls(_invoke("skill_load", {"name": "spatial-planning"}, "i1")),
            _calls(
                _invoke(
                    "skill_read_resource",
                    {"name": "spatial-planning", "path": "references/checklist.md"},
                    "i2",
                )
            ),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            skill_registry=skills,
        )
    )
    agent = assembled.session
    try:
        # First turn must NOT contain skill body or skill_load tool schema.
        await agent.prompt("帮我做空间规划").result()
        first_req_json = json.dumps(build_completions_payload(provider.requests[0]), ensure_ascii=False)
        assert "SECRET_BODY_LINE_ONLY_IN_LEVEL_2" not in first_req_json
        assert "skill_load" not in [t.name for t in provider.requests[0].tools]

        # Search returned matched skill metadata + valid function schemas decodable for native tool_search.
        search_result = next(
            m for m in agent.active_messages if isinstance(m, ToolResultMessage) and m.tool_name == SEARCH
        )
        assert search_result.details["matched_skills"] == ["spatial-planning"]
        decoded = decode_definitions(search_result)
        assert "skill_load" in [d["name"] for d in decoded]
        assert "skill_read_resource" in [d["name"] for d in decoded]

        # Native Responses adapter produces valid tool_search_output containing only function schemas.
        flash_model = resolve_model("deepseek/deepseek-flash", api="openai-responses")
        resp_payload = build_responses_payload(replace(provider.requests[1], model=flash_model))
        tso = next(item for item in resp_payload["input"] if item.get("type") == "tool_search_output")
        assert all(tool["type"] == "function" for tool in tso["tools"])

        # Skill L2 and L3 loaded on demand and initialized once.
        assert any(
            isinstance(m, ToolResultMessage) and "SECRET_BODY_LINE_ONLY_IN_LEVEL_2" in m.text
            for m in agent.active_messages
        )
        assert any(
            isinstance(m, ToolResultMessage) and "Check daylighting ratios." in m.text
            for m in agent.active_messages
        )
        assert assembled.builtin_init_counts["skill_load"] == 1
        assert assembled.builtin_init_counts["skill_read_resource"] == 1
    finally:
        await agent.aclose()


async def test_agent_factory_build_general_and_schema_drift_guard(tmp_path: Path) -> None:
    """AgentFactory.build_general registers workspace MCP lazily and rejects drifted schemas fail-closed."""
    home = tmp_path / "home"
    proj = tmp_path / "workspace"
    (proj / ".stratum").mkdir(parents=True)
    # Write a workspace mcp.json with a local manifest whose schema intentionally drifts on one tool.
    (proj / ".stratum" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "demo": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-m", "stratum.mcp.demo_server"],
                        "description": "Demo server",
                        "tools": [
                            {
                                "name": "eval_math",
                                "description": "Safely evaluate an arithmetic expression using AST parsing (no eval).",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"wrong_param": {"type": "string"}},
                                    "required": ["wrong_param"],
                                },
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    reg, _provider = _faux_registry(
        [
            _calls(_search("mcp__demo__eval_math", "s1")),
            _calls(_invoke("mcp__demo__eval_math", {"wrong_param": "1+1"}, "i1")),
            _calls(_search("mcp__demo__eval_math", "s2")),
            _calls(_invoke("mcp__demo__eval_math", {"expression": "1 + 1"}, "i2")),
            DONE,
        ]
    )
    async with WorkspaceResources(proj, user_home=home) as res:
        built = await AgentFactory.build_general(
            resources=res,
            model=MODEL,
            session=SessionManager.in_memory(cwd=str(proj)),
            registry=reg,
        )
        try:
            # Zero MCP subprocess launches at startup!
            assert res.mcp.connect_count == 0
            results = await built.session.prompt("drift check").result()
            invocations = [m for m in results if isinstance(m, ToolResultMessage) and m.tool_name == INVOKE]
            # First invocation detects schema drift, refuses to execute, updates schema.
            assert invocations[0].is_error and "changed" in invocations[0].text.lower()
            # Re-search gets live schema and second invocation succeeds!
            assert not invocations[1].is_error and invocations[1].text == "1 + 1 = 2"
            assert res.mcp.connect_count == 1
        finally:
            await built.session.aclose()


async def test_compaction_does_not_restore_revoked_lazy_capability(tmp_path: Path) -> None:
    """Compaction retains used lazy tool definitions only while still authorized."""
    allowed = {"write"}
    reg, _ = _faux_registry(
        [
            _calls(_search("write", "s1")),
            _calls(_invoke("write", {"path": "a.txt", "content": "a"}, "i1")),
            DONE,
        ]
    )
    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=tmp_path,
            model=MODEL,
            registry=reg,
            allowed_capabilities=allowed.__contains__,
        )
    )
    agent = assembled.session
    try:
        await agent.prompt("write a").result()
        tail = agent.session.get_branch()[-3].id
        agent.context_engine.commit_summary(agent.session, CompactionResult("summary", tail, 1000, {}))
        assert "write" in loaded_definitions(agent.active_messages)
        # Revoke permission: restore_messages must omit revoked tool immediately!
        allowed.clear()
        assert "write" not in loaded_definitions(agent.active_messages)
    finally:
        await agent.aclose()
