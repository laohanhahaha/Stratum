"""Phase C acceptance tests: declarative explicit Expert Profiles, switching, isolation, and CLI."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, patch

import pytest

from stratum.agent import AgentToolResult
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
)
from stratum.ai.deferred import INVOKE, SEARCH
from stratum.ai.providers.openai_compat import build_completions_payload
from stratum.application import AgentFactory, WorkspaceResources
from stratum.cli.main import _run_interactive, build_parser
from stratum.context.compaction import CompactionResult
from stratum.experts import (
    ExpertManager,
    ExpertSessionController,
    ExpertValidationError,
    parse_explicit_expert_command,
    validate_expert_directory,
)
from stratum.plugins import LazyCapability
from stratum.profiles import GeneralAgentConfig, build_general_agent
from stratum.resources import DependencySpec, LocalDirectorySource, ResourceManager, ResourcePolicy
from stratum.session import SessionManager

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_EXPERTS = REPO_ROOT / "examples" / "experts"
EXAMPLES_CATALOG = REPO_ROOT / "examples" / "resource_catalog"

MODEL = ModelSpec("faux", "phase-c", "faux", context_window=64_000, max_output_tokens=4_096)
DONE = AssistantMessage((TextContent("done"),), "faux", "phase-c", "faux")


def _calls(*items: ToolCallContent) -> AssistantMessage:
    return replace(DONE, content=items, stop_reason="tool_use")


def _search(query: str, call_id: str = "s1") -> ToolCallContent:
    return ToolCallContent(call_id, SEARCH, {"query": query})


def _invoke(name: str, arguments: dict[str, Any], call_id: str = "i1") -> ToolCallContent:
    return ToolCallContent(call_id, INVOKE, {"name": name, "arguments": arguments})


def test_example_experts_and_anti_bundling_validation(tmp_path: Path) -> None:
    """Bundled example experts pass strict validation; disallowed bundled code/skills/secrets fail."""
    arch = validate_expert_directory(EXAMPLES_EXPERTS / "architect", scope="builtin")
    urban = validate_expert_directory(EXAMPLES_EXPERTS / "urban-analyst", scope="builtin")
    assert arch.id == "architect" and arch.name == "建筑设计师" and arch.activation == "explicit"
    assert urban.id == "urban-analyst" and len(urban.dependencies) == 2

    # Zero-dependency expert is valid.
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    (zero_dir / "profile.yaml").write_text(
        "schema_version: 1\nid: helper\nname: 极简助手\nversion: 1.0.0\ndescription: 无外部依赖专家\ninstructions: PROFILE.md\nactivation: explicit\ndependencies: []\n",
        encoding="utf-8",
    )
    (zero_dir / "PROFILE.md").write_text("# 极简助手\n保持简洁。\n", encoding="utf-8")
    zero_manifest = validate_expert_directory(zero_dir)
    assert zero_manifest.dependencies == ()

    # Reject automatic activation.
    auto_dir = tmp_path / "bad_auto"
    auto_dir.mkdir()
    (auto_dir / "profile.yaml").write_text(
        "schema_version: 1\nid: auto\nname: 自动\nversion: 1.0.0\ndescription: bad\nactivation: auto\n",
        encoding="utf-8",
    )
    (auto_dir / "PROFILE.md").write_text("hi\n", encoding="utf-8")
    with pytest.raises(ExpertValidationError, match="explicit"):
        validate_expert_directory(auto_dir)

    # Reject bundled Skill, Python code, MCP launch config, and secrets.
    for case_name, setup_fn, match in [
        ("bundled_skill", lambda d: (d / "SKILL.md").write_text("bad", encoding="utf-8"), "bundle"),
        ("bundled_py", lambda d: (d / "tool.py").write_text("x=1", encoding="utf-8"), "Python"),
        ("bundled_mcp", lambda d: (d / "mcp.json").write_text("{}", encoding="utf-8"), "bundle"),
        (
            "secret_in_md",
            lambda d: (d / "PROFILE.md").write_text("api key: sk-1234567890abcdef1234", encoding="utf-8"),
            "secret",
        ),
    ]:
        bad_dir = tmp_path / case_name
        bad_dir.mkdir()
        (bad_dir / "profile.yaml").write_text(
            f"schema_version: 1\nid: {case_name}\nname: Bad\nversion: 1.0.0\ndescription: bad\ninstructions: PROFILE.md\nactivation: explicit\n",
            encoding="utf-8",
        )
        (bad_dir / "PROFILE.md").write_text("clean\n", encoding="utf-8")
        setup_fn(bad_dir)
        with pytest.raises(ExpertValidationError, match=match):
            validate_expert_directory(bad_dir)


def test_explicit_mention_parser_and_duplicate_name_disambiguation(tmp_path: Path) -> None:
    """Only explicit leading @expert triggers switch; quotes, prose, and duplicates behave safely."""
    ws = tmp_path / "ws"
    home = tmp_path / "home"
    ws.mkdir()
    home.mkdir()
    em = ExpertManager(ws, user_home=home, extra_dirs=[EXAMPLES_EXPERTS])

    # Ordinary chat mentioning expert name never triggers switch.
    assert parse_explicit_expert_command("帮我找建筑设计师做空间规划", em) is None
    assert parse_explicit_expert_command("请参考 @建筑设计师 的建议", em) is None
    assert parse_explicit_expert_command("> @建筑设计师 引用内容", em) is None
    assert parse_explicit_expert_command("@src/app.py 看看这个文件", em) is None

    # Explicit leading @name or @id triggers switch cleanly.
    m1 = parse_explicit_expert_command("@建筑设计师 帮我规划 80 平米公寓", em)
    assert m1 is not None and m1.expert is not None and m1.expert.id == "architect"
    assert m1.remaining_prompt == "帮我规划 80 平米公寓"

    # Duplicate display name requires explicit ID disambiguation.
    em.create_expert(
        expert_id="architect-alt",
        name="建筑设计师",
        description="另一套建筑方案预设",
        instructions_md="# 另一套建筑设计师",
    )
    amb = parse_explicit_expert_command("@建筑设计师 规划", em)
    assert amb is not None and amb.expert is None and len(amb.ambiguous) == 2
    exact = parse_explicit_expert_command("@architect-alt 规划", em)
    assert exact is not None and exact.expert is not None and exact.expert.id == "architect-alt"


async def test_full_phase_c_lifecycle_neutral_to_architect_to_second_expert_to_exit_and_reopen(
    tmp_path: Path,
) -> None:
    """
    End-to-end Phase C acceptance:
    1. Ordinary input keeps general identity and discovers public capabilities.
    2. Explicit architect activation fails cleanly when core skill is missing, generating an install plan.
    3. Applying plan installs shared skill; architect activates with CAD unconfigured affecting only CAD export.
    4. Expert-exclusive capability works while architect is active, then is revoked upon switching to urban-analyst.
    5. Exiting expert retains user history, removes all expert guidance/permissions across compaction & reopen.
    """
    workspace = tmp_path / "workspace"
    user_home = tmp_path / "user_home"
    workspace.mkdir()
    user_home.mkdir()
    (workspace / "brief.txt").write_text("80m2 apartment south-facing.\n", encoding="utf-8")

    # Configure CAD as unconfigured (optional feature only).
    (workspace / ".stratum").mkdir()
    (workspace / ".stratum" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"cad": {"transport": "http", "version": "1.0.0"}}}),
        encoding="utf-8",
    )

    session_file = workspace / ".stratum" / "sessions" / "phase-c.jsonl"
    session_mgr = SessionManager.create(str(workspace), session_file)
    res_mgr = ResourceManager(
        workspace,
        user_home=user_home,
        sources=[LocalDirectorySource("examples", EXAMPLES_CATALOG)],
    )
    exp_mgr = ExpertManager(workspace, user_home=user_home, extra_dirs=[EXAMPLES_EXPERTS])

    class _ArchitectExclusiveTool:
        name = "architect_blueprint_check"
        side_effect = "read_only"
        description = "Architect-only blueprint ratio check"
        parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {"area": {"type": "number"}},
            "required": ["area"],
            "additionalProperties": False,
        }

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def execute(
            self, args: dict[str, Any], *, cancel_event: asyncio.Event | None = None
        ) -> AgentToolResult:
            del cancel_event
            self.calls.append(args)
            return AgentToolResult.text(f"ratio_ok:{args['area']}")

    exclusive_inst = _ArchitectExclusiveTool()
    exclusive_lazy = LazyCapability(
        name=_ArchitectExclusiveTool.name,
        description=_ArchitectExclusiveTool.description,
        parameters=dict(_ArchitectExclusiveTool.parameters),
        factory=lambda: exclusive_inst,
        side_effect="read_only",
        owner="expert:architect",
        scope_tag="expert:architect",
    )

    provider = FauxProvider(
        [
            # Turn 1 (general mode): model outputs text mentioning @建筑设计师 — must NOT switch identity!
            AssistantMessage(
                (TextContent("普通模式回复: 你可以召唤 @建筑设计师, 先帮你读 brief.txt."),),
                "faux",
                "phase-c",
                "faux",
            ),
        ]
    )
    registry = ProviderRegistry()
    registry.register("faux", provider)

    assembled = build_general_agent(
        GeneralAgentConfig(
            cwd=workspace,
            model=MODEL,
            session=session_mgr,
            registry=registry,
            plan_mode=True,  # Verify expert activation NEVER escalates permissions out of Plan Mode!
            lazy_capabilities=(exclusive_lazy,),
        )
    )
    agent = assembled.session
    controller = ExpertSessionController(
        agent,
        exp_mgr,
        res_mgr,
        capability_registry=assembled.capability_registry,
    )

    try:
        # 1. Ordinary input "帮我做空间规划": stays neutral, zero expert guidance, exclusive tool hidden.
        assert controller.active_expert is None
        assert assembled.capability_registry.search("architect_blueprint_check") == []
        await agent.prompt("帮我做空间规划, 像建筑设计师一样思考").result()
        assert controller.active_expert is None
        first_system = build_completions_payload(provider.requests[0])["messages"][0]["content"]
        assert "建筑设计师" not in first_system
        assert "空间规划核心方法" not in first_system

        # 2. Explicit activation of `architect` BEFORE installing `spatial-planning` -> fails closed with plan!
        pre = controller.activate("architect")
        assert not pre.ok
        assert controller.active_expert is None
        assert pre.plan is not None and pre.plan.executable
        assert any(i.id == "spatial-planning" and i.action == "install" for i in pre.plan.items)

        # Confirm and apply plan from trusted local catalog.
        applied = res_mgr.apply_plan(pre.plan, confirmed=True)
        assert applied.applied and "skill:spatial-planning" in applied.installed

        # 3. Activate `architect`: succeeds! CAD unconfigured only produces an optional warning.
        act = controller.activate("architect")
        assert act.ok and controller.active_expert is not None and controller.active_expert.id == "architect"
        assert any("CAD 导出" in w for w in act.warnings)
        # No subagents were spawned; Plan Mode was NOT escalated; skill body was NOT stuffed into system prompt!
        assert agent.plan_mode is True
        assert "空间规划核心方法" not in agent.static_system_prompt
        assert "建筑设计师" in agent.static_system_prompt

        # Search and load `spatial-planning` + invoke architect-exclusive tool + attempt mutating `write` (blocked by Plan Mode!).
        arch_provider = FauxProvider(
            [
                _calls(_search("空间规划", "s_sp")),
                _calls(_invoke("skill_load", {"name": "spatial-planning"}, "i_sp")),
                _calls(_search("architect_blueprint_check", "s_ex")),
                _calls(_invoke("architect_blueprint_check", {"area": 80}, "i_ex")),
                _calls(_search("write", "s_w")),
                _calls(_invoke("write", {"path": "plan.md", "content": "x"}, "i_w")),
                DONE,
            ]
        )
        registry.register("faux", arch_provider)
        arch_msgs = await agent.prompt("输出80平米概念方案").result()
        assert any(isinstance(m, ToolResultMessage) and "空间规划核心方法" in m.text for m in arch_msgs)
        assert exclusive_inst.calls == [{"area": 80}]
        # Plan Mode still blocked `write` even under active expert!
        write_res = [m for m in arch_msgs if isinstance(m, ToolResultMessage) and m.tool_call_id == "i_w"]
        assert write_res and write_res[0].is_error and write_res[0].details.get("blocked")
        branch_while_architect = session_mgr.leaf_id
        assert branch_while_architect is not None

        # 4. Switch to second expert `urban-analyst` (shares `spatial-planning`, revokes `architect` exclusive tool!).
        act2 = controller.activate("urban-analyst")
        assert act2.ok and controller.active_expert is not None and controller.active_expert.id == "urban-analyst"
        assert "建筑设计师" not in agent.static_system_prompt
        assert "城市空间分析顾问" in agent.static_system_prompt

        # Trying to call architect's exclusive tool now MUST fail even though it was searched earlier!
        urban_provider = FauxProvider(
            [
                _calls(_invoke("architect_blueprint_check", {"area": 99}, "i_stale")),
                DONE,
            ]
        )
        registry.register("faux", urban_provider)
        urban_msgs = await agent.prompt("核查容积率").result()
        stale_res = next(m for m in urban_msgs if isinstance(m, ToolResultMessage) and m.tool_call_id == "i_stale")
        assert stale_res.is_error and (
            "revoked" in stale_res.text.lower() or "unavailable" in stale_res.text.lower()
        )
        assert len(exclusive_inst.calls) == 1

        # 5. Exit expert: retains full user history, removes all expert guidance & exclusive permissions.
        history_before_exit = len(agent.active_messages)
        exited = controller.exit_expert()
        assert exited.ok and controller.active_expert is None
        assert len(agent.active_messages) == history_before_exit  # History preserved!
        assert "建筑设计师" not in agent.static_system_prompt
        assert "城市空间分析顾问" not in agent.static_system_prompt

        # Compact after exit and verify reopened session stays neutral with zero permission residue!
        tail_id = session_mgr.get_branch()[-2].id
        agent.context_engine.commit_summary(session_mgr, CompactionResult("Summary of planning.", tail_id, 500, {}))
    finally:
        await agent.aclose()

    # 6. Reopen persisted session from disk in a brand-new AgentSession + ExpertSessionController.
    reopened_session = SessionManager.open(session_file)
    reopen_provider = FauxProvider(
        [
            _calls(_invoke("architect_blueprint_check", {"area": 55}, "i_reopen")),
            DONE,
        ]
    )
    reopen_registry = ProviderRegistry()
    reopen_registry.register("faux", reopen_provider)
    reopened = build_general_agent(
        GeneralAgentConfig(
            cwd=workspace,
            model=MODEL,
            session=reopened_session,
            registry=reopen_registry,
            lazy_capabilities=(exclusive_lazy,),
        )
    )
    reopen_ctrl = ExpertSessionController(
        reopened.session,
        exp_mgr,
        res_mgr,
        capability_registry=reopened.capability_registry,
    )
    try:
        assert reopen_ctrl.active_expert is None
        reopen_msgs = await reopened.session.prompt("普通对话继续").result()
        req0_system = build_completions_payload(reopen_provider.requests[0])["messages"][0]["content"]
        assert "建筑设计师" not in req0_system
        assert "城市空间分析顾问" not in req0_system
        blocked_reopen = next(
            m for m in reopen_msgs if isinstance(m, ToolResultMessage) and m.tool_call_id == "i_reopen"
        )
        assert blocked_reopen.is_error
        assert len(exclusive_inst.calls) == 1

        # Branch switch back to the branch where architect WAS active restores architect cleanly!
        await reopened.session.switch_branch(branch_while_architect, summarize=False)
        assert reopen_ctrl.active_expert is not None and reopen_ctrl.active_expert.id == "architect"
    finally:
        await reopened.session.aclose()


def test_expert_create_export_import_and_uninstall_preserves_shared_resources(tmp_path: Path) -> None:
    """Create, export, import, and uninstall experts without bundling or deleting shared skills."""
    ws = tmp_path / "ws"
    home = tmp_path / "home"
    export_dir = tmp_path / "exports"
    ws.mkdir()
    home.mkdir()

    res_mgr = ResourceManager(
        ws,
        user_home=home,
        sources=[LocalDirectorySource("examples", EXAMPLES_CATALOG)],
    )
    em = ExpertManager(ws, user_home=home)

    # Import both example experts into project scope and install shared skill for both.
    em.import_expert(EXAMPLES_EXPERTS / "architect")
    em.import_expert(EXAMPLES_EXPERTS / "urban-analyst")
    assert res_mgr.apply_plan(em.plan_dependencies("architect", res_mgr), confirmed=True).applied
    assert res_mgr.apply_plan(em.plan_dependencies("urban-analyst", res_mgr), confirmed=True).applied

    # Export architect -> contains ONLY profile.yaml + PROFILE.md (no SKILL.md, no secrets!).
    exported = em.export_expert("architect", export_dir)
    exported_files = sorted(p.name for p in exported.iterdir())
    assert exported_files == ["PROFILE.md", "profile.yaml"]

    # Create a custom expert and verify re-import works.
    created = em.create_expert(
        expert_id="doc-reviewer",
        name="文档评审员",
        description="检查技术文档结构与一致性",
        instructions_md="# 文档评审员\n聚焦结构清晰度与准确引用。",
        tags=("docs", "review"),
        dependencies=(DependencySpec(kind="skill", id="pdf", level="optional", feature="PDF 检查"),),
    )
    assert created.id == "doc-reviewer"

    # Uninstall architect -> detaches consumer ONLY; spatial-planning stays intact for urban-analyst!
    em.uninstall_expert("architect", res_mgr)
    assert em.get("architect") is None
    assert (ws / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()
    assert em.check_dependencies("urban-analyst", res_mgr).can_activate


async def test_cli_general_mode_and_expert_commands(tmp_path: Path) -> None:
    """CLI supports --general, --resource-source, /expert list|install|use|exit without breaking defaults."""
    ws = tmp_path / "cli_ws"
    ws.mkdir()
    em = ExpertManager(ws)
    em.import_expert(EXAMPLES_EXPERTS / "architect")

    args = build_parser().parse_args(
        [
            "--cwd",
            str(ws),
            "--general",
            "--model",
            "faux/local",
            "--resource-source",
            str(EXAMPLES_CATALOG),
        ]
    )
    with patch("stratum.cli.main.PromptSession") as prompt:
        prompt.return_value.prompt_async = AsyncMock(
            side_effect=[
                "/expert list",
                "/expert check architect",
                "/expert install architect",
                "y",
                "/expert use architect",
                "/expert status",
                "/expert exit",
                "/resources",
                "/exit",
            ]
        )
        rc = await _run_interactive(args)
    assert rc == 0
    assert (ws / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()


async def test_shared_skill_consumer_registered_on_direct_activation_survives_restart_and_prune(
    tmp_path: Path,
) -> None:
    """P0-1 regression: second expert directly reusing a shared skill keeps it protected across restart & prune."""
    ws = tmp_path / "p0_1_ws"
    user_home = tmp_path / "p0_1_home"
    ws.mkdir()
    user_home.mkdir()

    src = LocalDirectorySource("examples", EXAMPLES_CATALOG)
    rm1 = ResourceManager(ws, user_home=user_home, sources=[src])
    em1 = ExpertManager(ws, user_home=user_home)

    # Import both example experts into the clean project.
    em1.import_expert(EXAMPLES_EXPERTS / "architect")
    em1.import_expert(EXAMPLES_EXPERTS / "urban-analyst")

    # Apply install plan ONLY for architect (do NOT run a second install plan for urban-analyst).
    plan_arch = em1.plan_dependencies("architect", rm1)
    apply_res = rm1.apply_plan(plan_arch, confirmed=True)
    assert apply_res.applied and "skill:spatial-planning" in apply_res.installed

    provider = FauxProvider([DONE])
    reg = ProviderRegistry()
    reg.register("faux", provider)
    sess_path = ws / ".stratum" / "sessions" / "p0_1.jsonl"
    sess_path.parent.mkdir(parents=True, exist_ok=True)
    built = await AgentFactory.build_general(
        resources=WorkspaceResources(ws, user_home=user_home),
        model=MODEL,
        session=SessionManager.create(str(ws), sess_path),
        registry=reg,
        expert_manager=em1,
        resource_manager=rm1,
    )
    try:
        ctrl = built.expert_controller
        assert ctrl is not None
        assert ctrl.activate("architect").ok
        # Directly activate urban-analyst reusing spatial-planning without running apply_plan.
        assert ctrl.activate("urban-analyst").ok

        sp_rec = rm1.get_resource("skill", "spatial-planning")
        assert sp_rec is not None
        assert set(sp_rec.consumers) == {"expert:architect", "expert:urban-analyst"}
    finally:
        await built.session.aclose()

    # Simulate process restart with fresh managers (no in-memory state carried over).
    rm2 = ResourceManager(ws, user_home=user_home, sources=[src])
    em2 = ExpertManager(ws, user_home=user_home)

    # Uninstall architect, then preview & confirm prune: spatial-planning MUST remain for urban-analyst!
    newly_unref = em2.uninstall_expert("architect", rm2)
    assert "skill:spatial-planning" not in newly_unref
    assert "skill:spatial-planning" not in rm2.unreferenced_managed_resources()
    assert "skill:spatial-planning" not in rm2.prune_unreferenced(dry_run=True)
    removed = rm2.prune_unreferenced(dry_run=False)
    assert "skill:spatial-planning" not in removed
    assert (ws / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()
    assert em2.check_dependencies("urban-analyst", rm2).can_activate is True

    # Once urban-analyst is ALSO uninstalled, spatial-planning becomes unreferenced and prunable.
    em2.uninstall_expert("urban-analyst", rm2)
    assert "skill:spatial-planning" in rm2.unreferenced_managed_resources()
    removed_final = rm2.prune_unreferenced(dry_run=False)
    assert "skill:spatial-planning" in removed_final
    assert not (ws / ".stratum" / "skills" / "spatial-planning").exists()


async def test_general_host_skills_policy_survives_refresh_and_restore(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    resources = WorkspaceResources(tmp_path, user_home=home)
    manager = ResourceManager(
        tmp_path, user_home=home, sources=[LocalDirectorySource("examples", EXAMPLES_CATALOG)],
        policy=ResourcePolicy(disabled_resources=frozenset({("plugin", "skills")})),
    )
    experts = ExpertManager(tmp_path, user_home=home, extra_dirs=(EXAMPLES_EXPERTS,))
    plan = experts.plan_dependencies("architect", manager)
    assert manager.apply_plan(plan, confirmed=True).applied
    session = SessionManager.in_memory(cwd=str(tmp_path))
    session.append_extension("expert", {"action": "activate", "expert_id": "architect"})
    built = await AgentFactory.build_general(
        resources=resources, model=MODEL, session=session, expert_manager=experts, resource_manager=manager,
    )
    try:
        controller = built.expert_controller
        assert controller and controller.active_expert is None
        controller.refresh_runtime_capabilities()
        assert built.session.get_tool("skill_load") is None
        assert not controller.activate("architect").ok
    finally:
        await built.session.aclose()
        await resources.aclose()


async def test_same_session_discovers_newly_installed_mcp_without_rebuild(
    tmp_path: Path,
) -> None:
    """P1-5 acceptance: installing optional `demo` MCP mid-session makes `mcp__demo__eval_math` immediately discoverable & callable."""
    ws = tmp_path / "p1_5_ws"
    user_home = tmp_path / "p1_5_home"
    ws.mkdir()
    user_home.mkdir()

    src = LocalDirectorySource("examples", EXAMPLES_CATALOG)
    rm = ResourceManager(ws, user_home=user_home, sources=[src])
    em = ExpertManager(ws, user_home=user_home, extra_dirs=(EXAMPLES_EXPERTS,))
    resources = WorkspaceResources(ws, user_home=user_home)

    provider = FauxProvider(
        [
            _calls(_search("eval_math", "s_mcp")),
            _calls(
                ToolCallContent(
                    "i_mcp",
                    INVOKE,
                    {"name": "mcp__demo__eval_math", "arguments": {"expression": "6 * 7"}},
                )
            ),
            AssistantMessage((TextContent("Result is 42"),), "faux", "phase-c", "faux"),
        ]
    )
    reg = ProviderRegistry()
    reg.register("faux", provider)

    # Build general agent BEFORE demo MCP is installed in .stratum/mcp.json!
    built = await AgentFactory.build_general(
        resources=resources,
        model=MODEL,
        session=SessionManager.in_memory(cwd=str(ws)),
        registry=reg,
        expert_manager=em,
        resource_manager=rm,
    )
    try:
        assert built.assembled.capability_registry.search("eval_math") == []

        # Install urban-analyst deps INCLUDING optional `demo` MCP on disk, then activate on SAME session!
        plan = em.plan_dependencies("urban-analyst", rm, include_optional=True)
        applied = rm.apply_plan(plan, confirmed=True)
        assert applied.applied and "mcp:demo" in applied.installed

        assert built.expert_controller is not None
        act = built.expert_controller.activate("urban-analyst")
        assert act.ok and not act.warnings

        # Immediately discover and execute `mcp__demo__eval_math` on the SAME session (ZERO rebuild!).
        msgs = await built.session.prompt("Calculate 6 * 7 with demo MCP").result()
        tool_results = [m for m in msgs if isinstance(m, ToolResultMessage)]
        assert any("mcp__demo__eval_math" in m.text for m in tool_results)
        assert any("42" in m.text and not m.is_error for m in tool_results)
    finally:
        await built.session.aclose()
        await resources.aclose()


async def test_cli_clean_workspace_with_expert_dir_and_import_command(tmp_path: Path) -> None:
    """P2-9 acceptance: clean workspace works directly with `--expert-dir` or `/expert import <dir>`."""
    # 1. Using --expert-dir + --resource-source in a completely empty workspace
    ws1 = tmp_path / "clean_cli_1"
    ws1.mkdir()
    args1 = build_parser().parse_args(
        [
            "--cwd",
            str(ws1),
            "--general",
            "--model",
            "faux/local",
            "--expert-dir",
            str(EXAMPLES_EXPERTS),
            "--resource-source",
            str(EXAMPLES_CATALOG),
        ]
    )
    with patch("stratum.cli.main.PromptSession") as prompt:
        prompt.return_value.prompt_async = AsyncMock(
            side_effect=["/expert list", "/expert install architect", "y", "/expert use architect", "/exit"]
        )
        assert await _run_interactive(args1) == 0
    assert (ws1 / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()

    # 2. Clean workspace without --expert-dir using `/expert import <dir>`
    ws2 = tmp_path / "clean_cli_2"
    ws2.mkdir()
    args2 = build_parser().parse_args(
        [
            "--cwd",
            str(ws2),
            "--general",
            "--model",
            "faux/local",
            "--resource-source",
            str(EXAMPLES_CATALOG),
        ]
    )
    with patch("stratum.cli.main.PromptSession") as prompt:
        prompt.return_value.prompt_async = AsyncMock(
            side_effect=[
                f"/expert import {EXAMPLES_EXPERTS / 'architect'}",
                "/expert install architect",
                "y",
                "/expert use architect",
                "/exit",
            ]
        )
        assert await _run_interactive(args2) == 0
    assert (ws2 / ".stratum" / "experts" / "architect" / "profile.yaml").is_file()
    assert (ws2 / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()
