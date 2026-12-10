"""Tests for three-level progressive Skill loading, prefix stability, path confinement, and Epoch collapsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.agent import AgentSession
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
)
from stratum.context import (
    MaskingPolicy,
    PrefixLayoutConfig,
    compute_prefix_fingerprint,
    plan_epoch_collapse,
)
from stratum.session import SessionManager
from stratum.skills import SkillRegistry
from stratum.tools import SkillReadResourceTool, create_default_tools


def _write_skill(root: Path, folder: str, content: str, *, resources: dict[str, str] | None = None) -> Path:
    sdir = root / folder
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "SKILL.md").write_text(content, encoding="utf-8")
    for rel, body in (resources or {}).items():
        p = sdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    return sdir


def _faux_model() -> ModelSpec:
    return ModelSpec(
        provider="faux",
        model_id="faux-skill",
        api="faux",
        cost=ModelCost(input=2.0, output=8.0, cache_read=0.2, cache_write=2.5),
    )


def test_skill_discovery_precedence_and_l1_catalog_excludes_body(tmp_path: Path) -> None:
    user_dir = tmp_path / "user_skills"
    project_root = tmp_path / "repo"
    proj_skills = project_root / ".stratum" / "skills"

    _write_skill(
        user_dir,
        "tdd-base",
        "---\nname: tdd\ndescription: Global TDD workflow\n---\nGLOBAL_ONLY_SECRET_BODY\n",
    )
    _write_skill(
        proj_skills,
        "tdd-project",
        "---\nname: tdd\ndescription: Project-specific pytest TDD workflow\ntags: [python, pytest]\n---\nPROJECT_BODY_INSTRUCTIONS\n",
        resources={"references/conventions.md": "Always isolate tmp_path."},
    )
    _write_skill(
        proj_skills,
        "broken-skill",
        "---\nname: incomplete\n---\nMissing description should produce diagnostic.\n",
    )

    reg = SkillRegistry.discover(project_root, user_skills_dir=user_dir)
    assert len(reg) == 1
    assert len(reg.diagnostics) == 1

    meta = reg.get("tdd")
    assert meta is not None
    assert meta.scope == "project"
    assert meta.description == "Project-specific pytest TDD workflow"
    assert meta.tags == ("python", "pytest")
    assert meta.resources == ("references/conventions.md",)

    # Level 1 catalog must contain metadata only, never the Level 2 body
    catalog = reg.render_catalog()
    assert "`tdd`" in catalog
    assert "Project-specific pytest TDD workflow" in catalog
    assert "PROJECT_BODY_INSTRUCTIONS" not in catalog
    assert "GLOBAL_ONLY_SECRET_BODY" not in catalog


@pytest.mark.asyncio
async def test_progressive_skill_l1_l2_l3_preserves_prefix_and_blocks_escape(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".stratum" / "skills"
    _write_skill(
        skills_dir,
        "stm32-hal",
        "---\nname: stm32-hal\ndescription: Configure STM32 peripherals and DMA safely\n---\n"
        "Always check RCC clock enable before touching peripheral registers.\n",
        resources={"references/adc_checklist.md": "Set ADC_CR2.DMA=1 and ADC_CR2.DDS=1 for circular mode."},
    )
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    reg = SkillRegistry.discover(tmp_path, user_skills_dir=tmp_path / "empty_user_skills")
    faux = FauxProvider(
        responses=[
            AssistantMessage(
                content=(ToolCallContent(id="s1", name="skill_load", arguments={"name": "stm32-hal"}),),
                provider="faux",
                model="faux-skill",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(
                    ToolCallContent(
                        id="s2",
                        name="skill_read_resource",
                        arguments={"name": "stm32-hal", "path": "references/adc_checklist.md"},
                    ),
                ),
                provider="faux",
                model="faux-skill",
                api="faux",
                stop_reason="tool_use",
            ),
            AssistantMessage(
                content=(TextContent(text="Configured ADC DMA circular mode per skill guidance."),),
                provider="faux",
                model="faux-skill",
                api="faux",
                stop_reason="stop",
            ),
        ]
    )
    provider_reg = ProviderRegistry()
    provider_reg.register("faux", faux)

    agent = AgentSession(
        model=_faux_model(),
        session=SessionManager.in_memory(str(tmp_path)),
        tools=create_default_tools(tmp_path, include_semantic=False, skill_registry=reg),
        registry=provider_reg,
        skill_registry=reg,
        masking_policy=MaskingPolicy(epoch_reclaim_threshold_tokens=50_000),
        prefix_config=PrefixLayoutConfig(cache_aware=True, cache_retention="short"),
    )

    produced = await agent.prompt("Help me enable STM32 ADC DMA circular mode").result()
    assert isinstance(produced[-1], AssistantMessage)
    assert "ADC DMA" in produced[-1].text

    assert len(faux.requests) == 3
    r0, r1, r2 = faux.requests
    # Zone B has Level 1 catalog only (not Level 2 body)
    sys_text = "\n".join(sb.text for sb in r0.system_blocks)
    assert "`stm32-hal`" in sys_text
    assert "RCC clock enable" not in sys_text

    # Prefix remains 100% byte-stable across L2 and L3 tool loads (zero KV-Cache bust)
    assert compute_prefix_fingerprint(r0, prefix_message_count=len(r0.messages)) == compute_prefix_fingerprint(
        r1, prefix_message_count=len(r0.messages)
    )
    assert compute_prefix_fingerprint(r1, prefix_message_count=len(r1.messages)) == compute_prefix_fingerprint(
        r2, prefix_message_count=len(r1.messages)
    )

    # Path traversal out of skill directory must be blocked
    res_tool = SkillReadResourceTool(reg)
    esc = await res_tool.execute({"name": "stm32-hal", "path": "../../../secret.txt"})
    assert esc.is_error is True
    assert "escapes skill directory" in esc.content[0].text


def test_epoch_masker_deduplicates_reloaded_skills_and_collapses_old_skill_bodies() -> None:
    mgr = SessionManager.in_memory()
    mgr.append_message(UserMessage(content="Use stm32-hal skill"))

    # Turn 1: first load of stm32-hal
    mgr.append_message(
        AssistantMessage(
            content=(ToolCallContent(id="l1", name="skill_load", arguments={"name": "stm32-hal"}),),
            provider="faux",
            model="m",
            api="faux",
            stop_reason="tool_use",
            timestamp=10_000,
        )
    )
    load1 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="l1",
            tool_name="skill_load",
            content=(TextContent(text="Long skill instruction line.\n" * 120),),
            details={"op": "skill_load", "skill_name": "stm32-hal"},
        )
    )
    # Turn 2: second load of same skill (supersedes load1)
    mgr.append_message(
        AssistantMessage(
            content=(ToolCallContent(id="l2", name="skill_load", arguments={"name": "stm32-hal"}),),
            provider="faux",
            model="m",
            api="faux",
            stop_reason="tool_use",
            timestamp=20_000,
        )
    )
    load2 = mgr.append_message(
        ToolResultMessage(
            tool_call_id="l2",
            tool_name="skill_load",
            content=(TextContent(text="Long skill instruction line.\n" * 120),),
            details={"op": "skill_load", "skill_name": "stm32-hal"},
        )
    )
    # Two newer turns so load1 and load2 fall outside protect_recent_turns=1
    mgr.append_message(
        AssistantMessage(
            content=(TextContent(text="Working on code."),),
            provider="faux",
            model="m",
            api="faux",
            stop_reason="stop",
            timestamp=30_000,
        )
    )

    plan = plan_epoch_collapse(
        mgr.get_branch(),
        policy=MaskingPolicy(
            protect_recent_turns=1,
            verbose_log_token_threshold=400,
            epoch_reclaim_threshold_tokens=500,
        ),
        current_time_ms=40_000,
    )
    assert plan is not None
    by_id = {ref.entry_id: ref for ref in plan.collapsed}
    assert load1.id in by_id and by_id[load1.id].reason == "superseded_output"
    assert load2.id in by_id and by_id[load2.id].reason == "verbose_log"
    assert "reload via skill_load('stm32-hal')" in by_id[load2.id].stub_text
