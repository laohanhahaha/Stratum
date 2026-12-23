"""Phase B acceptance tests: centralized resource manager, 7-status checks, plans, rollback, and refs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stratum.resources import (
    DependencySpec,
    LocalDirectorySource,
    ResourceManager,
    ResourcePolicy,
    assert_no_secrets,
    compute_directory_sha256,
    satisfies,
)


def _create_skill_pkg(
    parent: Path,
    skill_id: str,
    *,
    version: str = "1.2.0",
    description: str = "Spatial planning guidelines",
    body: str = "Use ergonomic zoning and daylight rules.",
    extra_files: dict[str, str] | None = None,
) -> Path:
    pkg = parent / skill_id
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "SKILL.md").write_text(
        f"---\nname: {skill_id}\nversion: {version}\ndescription: {description}\ntags: [design, spatial]\n---\n\n{body}\n",
        encoding="utf-8",
    )
    for rel, content in (extra_files or {}).items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return pkg


def test_confirmed_plan_rechecks_package_contents_before_installing(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog"
    _create_skill_pkg(catalog / "skills", "example")
    manager = ResourceManager(tmp_path, user_home=tmp_path / "home", sources=[LocalDirectorySource("host", catalog)])
    deps = [DependencySpec("skill", "example")]
    plan = manager.plan_install(deps, consumer_id="expert:test")
    assert plan.items[0].sha256
    _create_skill_pkg(catalog / "skills", "example", body="changed without a version bump")
    rejected = manager.apply_plan(plan, confirmed=True)
    assert not rejected.applied and rejected.rolled_back
    assert not manager.check_dependencies(deps).can_activate
    fresh = manager.plan_install(deps, consumer_id="expert:test")
    assert manager.apply_plan(fresh, confirmed=True).applied


def test_semver_constraints() -> None:
    assert satisfies("1.2.0", ">=1,<2")
    assert not satisfies("2.0.0", ">=1,<2")
    assert satisfies("1.5.3", "^1.2.0")
    assert not satisfies("2.0.0", "^1.2.0")
    assert satisfies("1.2.9", "~1.2.0")
    assert not satisfies("1.3.0", "~1.2.0")
    assert satisfies("1.0.0", None)
    assert not satisfies(None, ">=1.0.0")


def test_shared_skill_lifecycle_two_experts_reuse_uninstall_and_prune(tmp_path: Path) -> None:
    """Two experts share one Skill: preview, confirm, reuse, repeat, detach, keep manual, explicit prune."""
    workspace = tmp_path / "workspace"
    user_home = tmp_path / "user_home"
    catalog = tmp_path / "trusted_source"
    workspace.mkdir()
    user_home.mkdir()

    _create_skill_pkg(catalog / "skills", "spatial-planning", version="1.2.0")
    _create_skill_pkg(catalog / "skills", "pdf", version="1.0.0", description="PDF document generation")
    # Manually installed user-scoped skill (must never be moved or pruned).
    _create_skill_pkg(
        user_home / ".stratum" / "skills",
        "manual-notes",
        version="1.0.0",
        description="User manual notes skill",
    )

    source = LocalDirectorySource("local-trusted", catalog)
    mgr = ResourceManager(workspace, user_home=user_home, sources=[source])

    architect_deps = [
        DependencySpec(kind="skill", id="spatial-planning", version=">=1,<2", level="required"),
        DependencySpec(kind="skill", id="pdf", level="recommended"),
    ]
    urban_deps = [
        DependencySpec(kind="skill", id="spatial-planning", version=">=1,<2", level="required"),
        DependencySpec(kind="skill", id="manual-notes", level="optional"),
    ]

    # 1. Check before install: required dependency blocks activation.
    pre_report = mgr.check_dependencies(architect_deps, consumer_id="expert:architect")
    assert not pre_report.can_activate
    assert [b.spec.id for b in pre_report.blocking_issues] == ["spatial-planning"]
    assert pre_report.blocking_issues[0].status == "not_installed"

    # 2. Preview install plan: disk remains untouched!
    plan1 = mgr.plan_install(architect_deps, consumer_id="expert:architect")
    assert plan1.executable
    assert {i.id: i.action for i in plan1.items} == {"spatial-planning": "install", "pdf": "install"}
    assert not (workspace / ".stratum" / "skills" / "spatial-planning").exists()

    # Applying without confirmation must fail closed.
    with pytest.raises(PermissionError, match="confirmation"):
        mgr.apply_plan(plan1, confirmed=False)

    # 3. Confirm install for expert 1.
    res1 = mgr.apply_plan(plan1, confirmed=True)
    assert res1.applied and not res1.rolled_back
    assert set(res1.installed) == {"skill:spatial-planning", "skill:pdf"}
    assert (workspace / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()

    # 4. Repeat install plan for expert 1 -> reuses existing copy!
    repeat_plan = mgr.plan_install(architect_deps, consumer_id="expert:architect")
    assert all(i.action == "reuse" for i in repeat_plan.items)
    res_repeat = mgr.apply_plan(repeat_plan, confirmed=True)
    assert res_repeat.applied and res_repeat.installed == () and len(res_repeat.reused) == 2

    # 5. Expert 2 shares `spatial-planning` + references user manual skill -> reuses both, only ONE copy exists!
    plan2 = mgr.plan_install(urban_deps, consumer_id="expert:urban-analyst", include_optional=True)
    assert plan2.executable
    assert {i.id: i.action for i in plan2.items} == {"spatial-planning": "reuse", "manual-notes": "reuse"}
    res2 = mgr.apply_plan(plan2, confirmed=True)
    assert res2.applied and res2.installed == ()
    assert list((workspace / ".stratum" / "skills").iterdir()) == sorted(
        [workspace / ".stratum" / "skills" / "pdf", workspace / ".stratum" / "skills" / "spatial-planning"]
    )
    # User manual skill stays in user_home and was NOT moved into workspace.
    assert (user_home / ".stratum" / "skills" / "manual-notes" / "SKILL.md").is_file()
    assert not (workspace / ".stratum" / "skills" / "manual-notes").exists()

    shared_rec = mgr.get_resource("skill", "spatial-planning")
    assert shared_rec is not None
    assert shared_rec.source_scope == "project"
    assert shared_rec.consumers == ("expert:architect", "expert:urban-analyst")

    # 6. Uninstall expert 1 -> detaches reference ONLY; spatial-planning stays available for expert 2!
    unreferenced = mgr.remove_consumer("expert:architect")
    assert unreferenced == ["skill:pdf"]  # pdf has 0 consumers left; spatial-planning still has urban-analyst
    assert (workspace / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()
    assert (workspace / ".stratum" / "skills" / "pdf" / "SKILL.md").is_file()  # Not deleted until explicit prune!
    assert mgr.check_dependencies(urban_deps, consumer_id="expert:urban-analyst").can_activate

    # 7. Explicit prune removes ONLY unreferenced managed resource (`pdf`), keeping `spatial-planning` and `manual-notes`!
    pruned = mgr.prune_unreferenced()
    assert pruned == ["skill:pdf"]
    assert not (workspace / ".stratum" / "skills" / "pdf").exists()
    assert (workspace / ".stratum" / "skills" / "spatial-planning" / "SKILL.md").is_file()
    assert (user_home / ".stratum" / "skills" / "manual-notes" / "SKILL.md").is_file()

    # 8. Detach expert 2 -> manual-notes is NEVER pruned even at 0 consumers; spatial-planning becomes pruneable.
    mgr.remove_consumer("expert:urban-analyst")
    assert mgr.unreferenced_managed_resources() == ["skill:spatial-planning"]
    assert mgr.prune_unreferenced() == ["skill:spatial-planning"]
    assert (user_home / ".stratum" / "skills" / "manual-notes" / "SKILL.md").is_file()


def test_all_seven_statuses_conflicts_offline_auth_policy_and_rollback(tmp_path: Path) -> None:
    """Verify not_installed, version_conflict, unconfigured, auth_required, disabled_by_policy, unavailable, ready, and rollback."""
    workspace = tmp_path / "workspace"
    user_home = tmp_path / "user_home"
    catalog = tmp_path / "trusted_source"
    (workspace / ".stratum").mkdir(parents=True)
    user_home.mkdir()

    # Create two versions of skill `core-design` in trusted source (1.0.0 and 2.0.0).
    _create_skill_pkg(catalog / "skills" / "core-design", "1.0.0", version="1.0.0")
    (catalog / "skills" / "core-design" / "1.0.0" / "SKILL.md").write_text(
        "---\nname: core-design\nversion: 1.0.0\ndescription: Core design v1\n---\nv1\n",
        encoding="utf-8",
    )
    _create_skill_pkg(catalog / "skills" / "core-design", "2.0.0", version="2.0.0")
    (catalog / "skills" / "core-design" / "2.0.0" / "SKILL.md").write_text(
        "---\nname: core-design\nversion: 2.0.0\ndescription: Core design v2\n---\nv2\n",
        encoding="utf-8",
    )
    _create_skill_pkg(catalog / "skills", "extra-skill", version="1.0.0", description="Extra skill")

    # Configure MCP servers demonstrating unconfigured, auth_required, unavailable, and ready.
    (workspace / ".stratum" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "cad_unconfigured": {"transport": "stdio", "version": "1.0.0", "description": "Missing command"},
                    "cad_auth": {
                        "transport": "http",
                        "url": "https://cad.local/mcp",
                        "version": "1.0.0",
                        "auth_env": ["CAD_API_KEY"],
                    },
                    "cad_down": {
                        "transport": "http",
                        "url": "https://down.local/mcp",
                        "version": "1.0.0",
                    },
                    "blocked_mcp": {
                        "transport": "stdio",
                        "command": "python",
                        "version": "1.0.0",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    env_state: dict[str, bool] = {"CAD_API_KEY": False}
    runtime_health: dict[str, tuple[bool, str | None]] = {
        "cad_down": (False, "Connection refused"),
    }
    source = LocalDirectorySource("local", catalog)
    policy = ResourcePolicy(disabled_resources=frozenset({("mcp", "blocked_mcp")}))
    mgr = ResourceManager(
        workspace,
        user_home=user_home,
        sources=[source],
        policy=policy,
        env_checker=lambda k: env_state.get(k, False),
        runtime_mcp_status=lambda name: runtime_health.get(name, (True, None)),
    )

    # Install core-design v1.0.0 for expert A.
    plan_a = mgr.plan_install(
        [DependencySpec(kind="skill", id="core-design", version=">=1,<2", level="required")],
        consumer_id="expert:a",
    )
    assert mgr.apply_plan(plan_a, confirmed=True).applied

    # Check all statuses in one report for expert B.
    deps_b = [
        DependencySpec(kind="skill", id="core-design", version=">=2,<3", level="required"),  # version_conflict
        DependencySpec(kind="skill", id="missing-no-source", level="recommended"),  # not_installed
        DependencySpec(kind="mcp", id="cad_unconfigured", level="optional", feature="CAD 配置"),
        DependencySpec(kind="mcp", id="cad_auth", level="optional", feature="CAD 认证"),
        DependencySpec(kind="mcp", id="cad_down", level="optional", feature="CAD 连接"),
        DependencySpec(kind="mcp", id="blocked_mcp", level="optional", feature="策略禁用"),
        DependencySpec(kind="plugin", id="filesystem", level="required"),  # ready
    ]
    report = mgr.check_dependencies(deps_b, consumer_id="expert:b")
    by_id = {item.spec.id: item for item in report.items}
    assert by_id["core-design"].status == "version_conflict"
    assert any("expert:a" in c for c in by_id["core-design"].conflict_with)
    assert by_id["missing-no-source"].status == "not_installed"
    assert by_id["cad_unconfigured"].status == "unconfigured"
    assert by_id["cad_auth"].status == "auth_required"
    assert "CAD_API_KEY" in by_id["cad_auth"].resolution_steps[0]
    assert by_id["cad_down"].status == "unavailable"
    assert by_id["blocked_mcp"].status == "disabled_by_policy"
    assert by_id["filesystem"].status == "ready"
    assert not report.can_activate

    # Plan must flag conflict (naming both sides) and refuse silent overwrite!
    conflict_plan = mgr.plan_install(deps_b, consumer_id="expert:b", include_optional=True)
    assert conflict_plan.has_conflicts and not conflict_plan.executable
    with pytest.raises(ValueError, match="conflicts"):
        mgr.apply_plan(conflict_plan, confirmed=True)
    # Existing v1.0.0 remains untouched!
    assert mgr.get_resource("skill", "core-design") is not None
    assert mgr.get_resource("skill", "core-design").version == "1.0.0"  # type: ignore[union-attr]

    # Providing auth env var transitions cad_auth from auth_required -> ready without reinstalling!
    env_state["CAD_API_KEY"] = True
    auth_check = mgr.check_dependencies([DependencySpec(kind="mcp", id="cad_auth", level="optional")])
    assert auth_check.items[0].status == "ready"

    # Offline source yields manual resolution guidance without guessing URLs.
    offline_source = LocalDirectorySource("offline-local", catalog, offline=True)
    offline_mgr = ResourceManager(workspace, user_home=user_home, sources=[offline_source])
    offline_plan = offline_mgr.plan_install(
        [DependencySpec(kind="skill", id="extra-skill", level="required")],
        consumer_id="expert:offline",
    )
    assert not offline_plan.executable and offline_plan.has_missing_sources
    assert offline_plan.items[0].action == "manual"
    assert "http" not in " ".join(offline_plan.items[0].manual_steps).lower()

    # Simulated failure mid-install rolls back cleanly and allows safe retry!
    rollback_plan = mgr.plan_install(
        [DependencySpec(kind="skill", id="extra-skill", level="required")],
        consumer_id="expert:rollback",
    )
    failed = mgr.apply_plan(rollback_plan, confirmed=True, _fail_after_step=1)
    assert not failed.applied and failed.rolled_back
    assert not (workspace / ".stratum" / "skills" / "extra-skill").exists()
    # Clean retry succeeds!
    retried = mgr.apply_plan(rollback_plan, confirmed=True)
    assert retried.applied and not retried.rolled_back
    assert (workspace / ".stratum" / "skills" / "extra-skill" / "SKILL.md").is_file()


def test_security_rejects_secrets_python_code_and_digest_tampering(tmp_path: Path) -> None:
    """Validate package integrity, secret hygiene, and directory boundary enforcement."""
    with pytest.raises(ValueError, match="credential"):
        assert_no_secrets({"api_key": "sk-1234567890abcdef1234"}, context="test")
    with pytest.raises(ValueError, match="secret"):
        assert_no_secrets({"note": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"}, context="test")
    # Env var NAMES under auth_env are safe.
    assert_no_secrets({"auth_env": ["CAD_API_KEY"]}, context="mcp:cad")

    catalog = tmp_path / "bad_catalog"
    # Package with disallowed .py file
    _create_skill_pkg(catalog / "skills", "bad-skill", extra_files={"scripts/hack.py": "print(1)"})
    with pytest.raises(PermissionError, match="Python"):
        LocalDirectorySource("bad", catalog).list_candidates()

    # Package with tampered sha256 in manifest.json
    tampered = tmp_path / "tampered_catalog"
    skill_dir = _create_skill_pkg(tampered / "skills", "good-skill")
    real_sha = compute_directory_sha256(skill_dir)
    assert len(real_sha) == 64
    (skill_dir / "manifest.json").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="Integrity mismatch"):
        LocalDirectorySource("tampered", tampered).list_candidates()
