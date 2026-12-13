"""Tests for ablation evaluation tasks, naive vs cache-aware masking, multi-agent routing,
and Git/SWE-bench dataset & workspace loaders."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from evals.configs import ABLATION_CONFIGS
from evals.datasets import BENCHMARK_PRESETS, mine_git_pr_tasks, write_jsonl
from evals.report import TaskRunMetrics, render_markdown_report, save_predictions_jsonl, save_report
from evals.runner import (
    _build_eval_sandbox,
    _system_prompt_for_eval,
    _verify_workspace,
    build_parser,
    run_ablation_suite,
)
from evals.tasks import BUILTIN_TASKS, EvalTask, load_tasks, task_from_dict
from evals.workspace import apply_post_test_patch, extract_model_patch, prepare_task_workspace

from stratum.agent import AgentSession, compaction_only
from stratum.ai import (
    AssistantMessage,
    FauxProvider,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    resolve_model,
)
from stratum.context import compute_compaction_threshold
from stratum.policy import DockerSandbox
from stratum.policy import sandbox as sandbox_mod
from stratum.session import SessionManager


@pytest.mark.parametrize("scenario", ["epoch", "compact"])
@pytest.mark.parametrize("window_k", [8, 16, 32, 64, 96, 128])
async def test_delayed_recall_requires_hidden_evidence_and_correct_answer(
    tmp_path: Path, scenario: str, window_k: int,
) -> None:
    from evals.audit_window import audit_report
    from evals.recall_probe import ARTIFACT, RELEASE, run_probe

    model = ModelSpec(provider="faux", model_id="probe", api="faux", context_window=1_000_000)
    window = window_k * 1024
    call = ToolCallContent(id="search", name="session_recall", arguments={"query": "ARTIFACT_LABEL"})
    search = AssistantMessage(
        (call,), "faux", "probe", "faux", stop_reason="tool_use", usage=Usage(input_tokens=window // 4),
    )
    summary = AssistantMessage((TextContent(text=f"Keep release {RELEASE}"),), "faux", "probe", "faux")
    answer = AssistantMessage((TextContent(text=f"{RELEASE} {ARTIFACT}"),), "faux", "probe", "faux")
    for final, correct in ((answer, True), (summary, False)):
        provider = FauxProvider(([summary] if scenario == "compact" else []) + [search, final])
        registry = ProviderRegistry()
        registry.register("faux", provider)
        result = await run_probe(scenario, f"recall_{window_k}k", model, tmp_path, registry=registry)
        assert result["context_window"] == window
        assert result["history_estimate_tokens"] >= window * 0.72
        assert (result["history_estimate_tokens"] > window * 0.8) == (scenario == "compact")
        assert result["initial_compactions"] == int(scenario == "compact")
        assert result["initial_epochs"] == int(scenario == "epoch")
        assert result["constraint_correct"] and not result["initially_visible"]
        assert result["tool_returned_artifact"] and result["verified_recall"] is correct
        report = tmp_path / "latest.json"
        if window_k == 8:
            del result["context_window"]
        report.write_text(json.dumps({"runs": [result]}), encoding="utf-8")
        audited = audit_report(report)[0]
        assert audited["context_window"] == window and audited["over_total"] == 0


async def test_matched_context_policies_change_only_the_visible_log() -> None:
    full = ABLATION_CONFIGS["cache_aware_full"]
    summary = ABLATION_CONFIGS["compaction_only"]
    assert replace(summary, name=full.name, description=full.description, masking_policy=full.masking_policy) == full
    model = ModelSpec(provider="faux", model_id="context-test", api="faux", context_window=64_000)
    log = "running test successfully\n" * 1200
    call = ToolCallContent(id="log", name="bash", arguments={"command": "pytest"})
    for config, expected_epochs in ((summary, 0), (full, 1)):
        history = SessionManager.in_memory()
        history.append_message(UserMessage(content="Run tests"))
        history.append_message(AssistantMessage((call,), "faux", model.model_id, "faux", stop_reason="tool_use"))
        original = ToolResultMessage(call.id, call.name, (TextContent(text=log),))
        history.append_message(original)
        provider = FauxProvider([AssistantMessage((TextContent(text="done"),), "faux", model.model_id, "faux")])
        registry = ProviderRegistry()
        registry.register("faux", provider)
        agent = AgentSession(
            model=model,
            session=history,
            registry=registry,
            context_policy=config.context_policy,
            compaction_settings=config.compaction_settings,
            hooks=replace(config, masking_policy=replace(config.masking_policy, protect_recent_turns=0, soft_context_ceiling_tokens=1)).legacy_hooks(),
            prefix_config=config.prefix_config,
        )
        await agent.prompt("Continue").result()
        visible = next(msg for msg in provider.requests[0].messages if isinstance(msg, ToolResultMessage))
        assert (visible.text == log) == (expected_epochs == 0)
        assert original.text == log
        assert agent.context_snapshot().epoch_collapses == expected_epochs


def test_builtin_and_json_eval_tasks_initially_fail_before_fix(tmp_path: Path) -> None:
    """Every built-in and tasks.json bug-fix task must fail its pytest suite before any agent edits."""
    tasks_json = Path(__file__).resolve().parents[2] / "evals" / "tasks.json"
    all_tasks = [*BUILTIN_TASKS, *(load_tasks(tasks_json) if tasks_json.exists() else [])]
    assert len(all_tasks) >= 16
    for task in all_tasks:
        ws = tmp_path / task.id
        task.materialize(ws)
        assert _verify_workspace(ws, task.verify_command) is False, f"{task.id} passed before fix!"


@pytest.mark.parametrize("window_k", [8, 16, 32, 64, 96, 128, 272])
def test_restricted_window_presets_share_budget_across_policies(window_k: int) -> None:
    window = 272_000 if window_k == 272 else window_k * 1024
    policies = {"truncate": None, "summary": compaction_only, "layered": compaction_only, "recall": compaction_only}
    for name, policy in policies.items():
        config = ABLATION_CONFIGS[f"{name}_{window_k}k"]
        settings = config.compaction_settings
        assert config.context_policy is policy
        assert bool(config.legacy_hooks()) == (name in ("layered", "recall"))
        assert config.enable_session_recall is (name == "recall")
        assert settings.max_context_tokens == window
        assert settings.reserve_tokens == window // 8
        assert settings.keep_recent_tokens == window // 4
        assert settings.summary_max_tokens == 768
        assert compute_compaction_threshold(1_000_000, settings) == window * 4 // 5
    assert ABLATION_CONFIGS["window_reference"].compaction_settings.max_context_tokens is None


def test_long_horizon_threshold_counts_only_active_request_and_new_tail() -> None:
    settings = ABLATION_CONFIGS["summary_272k"].compaction_settings
    model = ModelSpec("faux", "long", "faux", context_window=1_000_000)
    agent = AgentSession(model=model, compaction_settings=settings, system_prompt="")
    for _ in range(3):
        agent.session.append_message(AssistantMessage((), "faux", "long", "faux", usage=Usage(input_tokens=217_600)))
    assert agent.context_snapshot().compaction_threshold == 217_600
    assert not agent.should_compact()
    agent.session.append_message(UserMessage(content="Continue"))
    assert agent.should_compact()


def test_eval_turn_limit_is_opt_in_and_independent_of_timeout() -> None:
    parser = build_parser()
    assert parser.parse_args([]).max_turns is None
    assert parser.parse_args(["--task-timeout", "3600"]).max_turns is None
    assert parser.parse_args(["--max-turns", "2"]).max_turns == 2


@pytest.mark.asyncio
async def test_restricted_window_accounts_for_summary_calls_and_preserves_simulation(tmp_path: Path) -> None:
    task = BUILTIN_TASKS[0]
    test_file = "tests/test_checkout.py"
    log = ("# " + "verbose test fixture data " * 5 + "\n") * 200
    files = {**task.files, test_file: task.files[test_file] + log}
    results = await run_ablation_suite(
        config_names=["truncate_8k", "summary_8k"],
        tasks=[replace(task, files=files)],
        model=resolve_model("deepseek/deepseek-flash"),
        simulate=True,
        output_dir=tmp_path,
    )
    truncated, summarized = results
    assert truncated.passed and summarized.passed
    assert truncated.turns == summarized.turns
    assert truncated.compactions == 0 and truncated.trimmed_requests > 0
    assert summarized.compactions > 0 and summarized.summary_calls >= summarized.compactions
    assert summarized.summary_prompt_tokens > 0
    assert summarized.total_cost_usd == pytest.approx(summarized.main_cost_usd + summarized.summary_cost_usd)
    assert summarized.summary_cost_usd > 0
    assert summarized.context_window == 8192 and summarized.over_window_requests == 0
    assert summarized.peak_total_tokens == summarized.peak_prompt_tokens + 60
    assert summarized.over_window_total == 0
    assert summarized.peak_summary_output_tokens == 60
    assert "context_compaction" in Path(summarized.trace_path or "").read_text(encoding="utf-8")
    root = next(
        span for span in map(json.loads, Path(summarized.trace_path or "").read_text(encoding="utf-8").splitlines())
        if span["name"] == "agent_run"
    )
    assert root["attributes"]["max_turns"] is None
    from evals.audit_window import audit_report

    audited = audit_report(tmp_path / "latest.json")
    assert audited[1]["summary_calls"] == summarized.summary_calls
    assert audited[1]["over_total"] == 0
    assert audited[1]["within_window_pass"]
    report = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    report["runs"][1]["total_cost_usd"] += 0.005
    (tmp_path / "latest.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="total_cost_usd"):
        audit_report(tmp_path / "latest.json")


@pytest.mark.asyncio
async def test_simulated_ablation_compares_baseline_and_cache_aware(tmp_path: Path) -> None:
    model = resolve_model("anthropic/claude-sonnet-4-5")
    tasks = list(BUILTIN_TASKS[:2])
    results = await run_ablation_suite(
        config_names=["baseline", "cache_aware_full"],
        tasks=tasks,
        model=model,
        simulate=True,
    )

    assert len(results) == 4
    assert all(r.passed for r in results)

    baseline_rows = [r for r in results if r.config_name == "baseline"]
    full_rows = [r for r in results if r.config_name == "cache_aware_full"]

    assert sum(r.cache_read_tokens for r in baseline_rows) == 0
    assert sum(r.cache_read_tokens for r in full_rows) > 0
    assert sum(r.turns for r in full_rows) <= sum(r.turns for r in baseline_rows)
    assert sum(r.total_cost_usd for r in full_rows) < sum(r.total_cost_usd for r in baseline_rows)

    md_path, json_path = save_report(
        results,
        output_dir=tmp_path / "results",
        mode_label="simulated-prefix-cache",
        model_key=model.key,
    )
    assert md_path.exists() and json_path.exists()
    assert "cache_aware_full" in md_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_naive_per_turn_masking_busts_cache_compared_to_cache_aware() -> None:
    """Demonstrates the core trade-off: aggressive per-turn pruning busts KV-Cache repeatedly."""
    model = resolve_model("anthropic/claude-sonnet-4-5")
    # Build a multi-file task with verbose files so per-turn pruning fires repeatedly
    filler = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}" for i in range(45))
    big_task = EvalTask(
        id="verbose_multi_file_cache_test",
        title="Multi-file verbose read cache trade-off",
        prompt="Fix add_one in pkg/core.py so tests pass.",
        files={
            "pkg/__init__.py": "",
            "pkg/alpha.py": filler + "\n",
            "pkg/beta.py": filler + "\n",
            "pkg/core.py": filler + "\n\ndef add_one(x: int) -> int:\n    return x\n",
            "tests/test_core.py": "from pkg.core import add_one\n\ndef test_add_one() -> None:\n    assert add_one(1) == 2\n",
        },
        reference_edits=(("pkg/core.py", "def add_one(x: int) -> int:\n    return x", "def add_one(x: int) -> int:\n    return x + 1"),),
    )

    results = await run_ablation_suite(
        config_names=["naive_per_turn_masking", "cache_aware_full"],
        tasks=[big_task],
        model=model,
        simulate=True,
    )
    by_cfg = {r.config_name: r for r in results}
    naive = by_cfg["naive_per_turn_masking"]
    full = by_cfg["cache_aware_full"]

    assert naive.passed and full.passed
    assert naive.epoch_collapses > 0
    assert naive.missed_tokens > full.missed_tokens
    assert naive.cache_hit_rate < full.cache_hit_rate
    assert naive.total_cost_usd > full.total_cost_usd


@pytest.mark.asyncio
async def test_multi_agent_hetero_saves_subagent_cost_over_same_model() -> None:
    model = resolve_model("anthropic/claude-sonnet-4-5")
    tasks = list(BUILTIN_TASKS[:1])
    results = await run_ablation_suite(
        config_names=["multi_agent_same", "multi_agent_hetero"],
        tasks=tasks,
        model=model,
        simulate=True,
    )
    by_cfg = {r.config_name: r for r in results}
    same = by_cfg["multi_agent_same"]
    hetero = by_cfg["multi_agent_hetero"]

    assert same.passed and hetero.passed
    assert same.subagent_runs >= 1 and hetero.subagent_runs >= 1
    assert hetero.subagent_cost_usd < same.subagent_cost_usd
    assert hetero.total_cost_usd < same.total_cost_usd


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


def test_git_repo_miner_anti_leakage_archive_and_swebench_loader(tmp_path: Path) -> None:
    # 1. Create a realistic local Git repo with a buggy base commit and a bugfix PR commit
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "dev")
    _git(repo, "config", "core.autocrlf", "false")

    (repo / "mylib").mkdir()
    (repo / "tests").mkdir()
    (repo / "mylib" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "mylib" / "math_ops.py").write_text("def double(x: int) -> int:\n    return x\n", encoding="utf-8")
    (repo / "tests" / "test_math_ops.py").write_text(
        "from mylib.math_ops import double\n\ndef test_zero() -> None:\n    assert double(0) == 0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial buggy commit")

    # Bugfix commit touching both src and tests
    (repo / "mylib" / "math_ops.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (repo / "tests" / "test_math_ops.py").write_text(
        "from mylib.math_ops import double\n\n"
        "def test_zero() -> None:\n    assert double(0) == 0\n\n"
        "def test_positive() -> None:\n    assert double(3) == 6\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fix: double() should multiply by 2")

    # 2. Mine + verify reproducible task and persist as JSONL
    mined = mine_git_pr_tasks(repo, limit=5, test_patch_stage="post", verify=True)
    assert len(mined) == 1
    jsonl_path = write_jsonl(mined, tmp_path / "mined.jsonl")
    loaded = load_tasks(jsonl_path)
    assert len(loaded) == 1
    task = loaded[0]
    assert task.git_repo == str(repo.resolve())
    assert task.base_commit is not None
    assert task.test_patch is not None

    # 3. Verify anti-leakage archive isolation: agent only sees 1 commit, never future fix commit
    with prepare_task_workspace(task, config_name="test", isolation_mode="archive") as ws:
        log_count = subprocess.run(
            ["git", "rev-list", "--count", "HEAD"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert log_count == "1"

        # Agent modifies source file and also tries to tamper with the test file
        (ws / "mylib" / "math_ops.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
        (ws / "tests" / "test_math_ops.py").write_text("# tampered\n", encoding="utf-8")

        model_patch = extract_model_patch(ws)
        assert "return x * 2" in model_patch

        # Post-stage test_patch reverts agent's test tampering and applies real grading tests
        ok, err = apply_post_test_patch(ws, task.test_patch)
        assert ok, err
        assert _verify_workspace(ws, task.verify_command) is True

    # 4. Verify standard SWE-bench schema parsing + predictions.jsonl export
    swe_task = task_from_dict(
        {
            "instance_id": "django__django-11099",
            "repo": "django/django",
            "base_commit": "abc1234",
            "problem_statement": "UsernameValidator allows trailing newline in usernames.",
            "test_patch": "diff --git a/tests/t.py b/tests/t.py\n",
            "FAIL_TO_PASS": '["tests/auth_tests/test_validators.py::test_trailing_newline"]',
        }
    )
    assert swe_task.id == "django__django-11099"
    assert swe_task.git_repo == "django/django"
    assert swe_task.test_patch_stage == "post"
    assert "test_trailing_newline" in swe_task.verify_command

    preds = save_predictions_jsonl(
        [
            TaskRunMetrics(
                task_id=swe_task.id,
                config_name="cache_aware_full",
                passed=False,
                turns=5,
                tool_calls=8,
                peak_prompt_tokens=2000,
                total_prompt_tokens=8000,
                cache_read_tokens=5000,
                cache_hit_rate=0.625,
                missed_tokens=0,
                missed_cost_usd=0.0,
                epoch_collapses=0,
                compactions=0,
                total_cost_usd=0.01,
                duration_sec=12.0,
                failure_category="stuck_loop",
                model_patch="diff --git a/x.py b/x.py\n",
            )
        ],
        output_path=tmp_path / "predictions.jsonl",
        model_key="anthropic/claude-sonnet-4-5",
    )
    pred_row = json.loads(preds.read_text(encoding="utf-8").strip())
    assert pred_row["instance_id"] == "django__django-11099"
    assert pred_row["model_patch"].startswith("diff --git")

    md = render_markdown_report(
        [
            TaskRunMetrics(
                task_id="t1",
                config_name="baseline",
                passed=False,
                turns=10,
                tool_calls=12,
                peak_prompt_tokens=5000,
                total_prompt_tokens=20000,
                cache_read_tokens=0,
                cache_hit_rate=0.0,
                missed_tokens=0,
                missed_cost_usd=0.0,
                epoch_collapses=0,
                compactions=1,
                total_cost_usd=0.05,
                duration_sec=30.0,
                failure_category="stuck_loop",
            )
        ],
        mode_label="live-api",
        model_key="anthropic/claude-sonnet-4-5",
    )
    assert "## Failure Attribution" in md
    assert "Compactions" in md
    assert "FAIL (stuck_loop)" in md


def test_nextgen_benchmark_schema_normalization() -> None:
    assert {"pro", "pro-hard", "featurebench", "featurebench-lite", "live", "swe-evo"}.issubset(
        BENCHMARK_PRESETS.keys()
    )

    # SWE-bench Pro (polyglot + requirements + interface + docker_image)
    pro_task = task_from_dict(
        {
            "instance_id": "instance_NodeBB__NodeBB-abc",
            "repo": "NodeBB/NodeBB",
            "repo_language": "js",
            "base_commit": "deadbeef",
            "problem_statement": "Add rate limit middleware for posts API.",
            "requirements": "Must return HTTP 429 on burst limit.",
            "interface": "export function rateLimit(opts): Middleware",
            "docker_image": "ghcr.io/scaleapi/swe-bench_pro-v2:nodebb",
            "fail_to_pass": ["test/api.js"],
            "benchmark": "pro",
        }
    )
    assert "Requirements:" in pro_task.prompt
    assert "Expected Interface:" in pro_task.prompt
    assert pro_task.docker_image == "ghcr.io/scaleapi/swe-bench_pro-v2:nodebb"
    assert "js" in pro_task.tags
    assert "pro" in pro_task.tags

    # FeatureBench (image_name field)
    fb_task = task_from_dict(
        {
            "instance_id": "mlflow__mlflow-feat-1",
            "repo": "mlflow/mlflow",
            "base_commit": "12345678",
            "problem_statement": "Implement trace export batching.",
            "image_name": "ghcr.io/libercoders/featurebench:mlflow",
            "FAIL_TO_PASS": ["tests/tracing/test_export.py::test_batch"],
            "benchmark": "featurebench-lite",
        }
    )
    assert fb_task.docker_image == "ghcr.io/libercoders/featurebench:mlflow"
    assert "tests/tracing/test_export.py::test_batch" in fb_task.verify_command

    # SWE-bench Live / SWE-EVO (test_cmds + image)
    live_task = task_from_dict(
        {
            "instance_id": "conan__conan-evo-1",
            "repo": "conan-io/conan",
            "base_commit": "9999aaaa",
            "problem_statement": "Evolve package lockfile schema to v2.",
            "image": "swe-evo/conan:2.0",
            "test_cmds": ["pytest -q test/test_lock.py"],
            "benchmark": "swe-evo",
        }
    )
    assert live_task.docker_image == "swe-evo/conan:2.0"
    assert live_task.verify_command == "pytest -q test/test_lock.py"


def test_task_docker_sandbox_wiring_and_paired_ablation_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox_mod, "is_docker_available", lambda: True)
    task = EvalTask(
        id="pro_demo",
        title="Pro Docker task",
        prompt="Fix bug",
        docker_image="ghcr.io/scaleapi/swe-bench_pro-v2:demo",
    )

    # Disabled in simulate mode or --no-docker
    assert (
        _build_eval_sandbox(
            tmp_path,
            task,
            simulate=True,
            use_task_docker=True,
            docker_workdir="/testbed",
            docker_memory="4g",
        )
        is None
    )
    assert (
        _build_eval_sandbox(
            tmp_path,
            task,
            simulate=False,
            use_task_docker=False,
            docker_workdir="/testbed",
            docker_memory="4g",
        )
        is None
    )

    # Enabled in live mode -> binds DockerSandbox with custom /testbed mount and writable container caches
    sbx = _build_eval_sandbox(
        tmp_path,
        task,
        simulate=False,
        use_task_docker=True,
        docker_workdir="/testbed",
        docker_memory="4g",
    )
    assert isinstance(sbx, DockerSandbox)
    args = sbx.build_docker_args("go test ./...", container_name="eval_cid")
    assert f"{tmp_path.resolve()}:/testbed:rw" in args
    assert "--memory=4g" in args
    assert "--read-only" not in args
    assert "ghcr.io/scaleapi/swe-bench_pro-v2:demo" in args
    sys_prompt = _system_prompt_for_eval(sbx, "/testbed")
    assert "Linux Docker container" in sys_prompt
    assert "/testbed" in sys_prompt

    # Paired ablation comparison table computes wins/losses and deltas against baseline
    md = render_markdown_report(
        [
            TaskRunMetrics("t1", "baseline", False, 12, 15, 8000, 40000, 0, 0.0, 0, 0.0, 0, 0, 0.10, 60.0, failure_category="test_failed"),
            TaskRunMetrics("t2", "baseline", True, 10, 12, 6000, 30000, 0, 0.0, 0, 0.0, 0, 0, 0.08, 40.0),
            TaskRunMetrics("t1", "cache_aware_full", True, 8, 10, 5000, 22000, 16000, 0.72, 0, 0.0, 1, 0, 0.04, 30.0),
            TaskRunMetrics("t2", "cache_aware_full", True, 6, 8, 4500, 18000, 13000, 0.72, 0, 0.0, 0, 0, 0.03, 20.0),
        ],
        mode_label="live-api",
        model_key="deepseek/deepseek-chat",
    )
    assert "## Paired Ablation vs `baseline`" in md
    assert "| `cache_aware_full` | 2 | 1 | +1 | -0 | +50.0pp | -61.1% | -50.0% |" in md


def test_polyglot_swebench_pro_verify_command_extraction() -> None:
    go_task = task_from_dict(
        {
            "instance_id": "vuls_go_1",
            "repo": "future-architect/vuls",
            "repo_language": "go",
            "base_commit": "abc123",
            "problem_statement": "Fix CPE conversion.",
            "test_patch": "diff --git a/contrib/snmp2cpe/pkg/cpe/cpe_test.go b/contrib/snmp2cpe/pkg/cpe/cpe_test.go\n--- a/contrib/snmp2cpe/pkg/cpe/cpe_test.go\n+++ b/contrib/snmp2cpe/pkg/cpe/cpe_test.go\n@@ -1 +1 @@\n",
            "fail_to_pass": ["TestConvert", "TestConvert/FortiSwitch-108E"],
        }
    )
    assert go_task.verify_command == "go test -v -run '^(TestConvert)$' ./contrib/snmp2cpe/pkg/cpe"

    py_task = task_from_dict(
        {
            "instance_id": "qb_py_1",
            "repo": "qutebrowser/qutebrowser",
            "repo_language": "python",
            "base_commit": "def456",
            "problem_statement": "Fix version attribute check.",
            "selected_test_files_to_run": [
                "tests/unit/utils/test_version.py",
                "tests/unit/components/test_blockutils.py",
            ],
            "fail_to_pass": [
                "tests/unit/utils/test_version.py::TestModuleVersions::test_version_attribute[VERSION-0]"
            ],
        }
    )
    assert "tests/unit/utils/test_version.py::TestModuleVersions::test_version_attribute[VERSION-0]" in py_task.verify_command
    assert "test_blockutils.py" not in py_task.verify_command


def test_resume_retries_runtime_and_zero_token_api_errors(tmp_path: Path) -> None:
    from evals.runner import _load_resume_metrics

    report = {
        "mode": "live-api",
        "model": "deepseek/deepseek-flash",
        "runs": [
            {
                "task_id": "t_pass",
                "config_name": "multi_agent_same",
                "passed": True,
                "turns": 10,
                "tool_calls": 12,
                "peak_prompt_tokens": 5000,
                "total_prompt_tokens": 20000,
                "cache_read_tokens": 18000,
                "cache_hit_rate": 0.9,
                "missed_tokens": 0,
                "missed_cost_usd": 0.0,
                "epoch_collapses": 0,
                "compactions": 0,
                "total_cost_usd": 0.01,
                "duration_sec": 30.0,
                "failure_category": "none",
            },
            {
                "task_id": "t_zero_tok",
                "config_name": "multi_agent_same",
                "passed": False,
                "turns": 1,
                "tool_calls": 0,
                "peak_prompt_tokens": 0,
                "total_prompt_tokens": 0,
                "cache_read_tokens": 0,
                "cache_hit_rate": 0.0,
                "missed_tokens": 0,
                "missed_cost_usd": 0.0,
                "epoch_collapses": 0,
                "compactions": 0,
                "total_cost_usd": 0.0,
                "duration_sec": 5.0,
                "failure_category": "test_failed",
            },
            {
                "task_id": "t_real_fail",
                "config_name": "multi_agent_same",
                "passed": False,
                "turns": 15,
                "tool_calls": 20,
                "peak_prompt_tokens": 8000,
                "total_prompt_tokens": 40000,
                "cache_read_tokens": 35000,
                "cache_hit_rate": 0.875,
                "missed_tokens": 0,
                "missed_cost_usd": 0.0,
                "epoch_collapses": 0,
                "compactions": 0,
                "total_cost_usd": 0.02,
                "duration_sec": 90.0,
                "failure_category": "test_failed",
            },
        ],
    }
    (tmp_path / "latest.json").write_text(json.dumps(report), encoding="utf-8")
    loaded = _load_resume_metrics(tmp_path, retry_categories={"runtime_error"})
    assert ("t_pass", "multi_agent_same") in loaded
    assert ("t_real_fail", "multi_agent_same") in loaded
    assert ("t_zero_tok", "multi_agent_same") not in loaded


def test_window_guard_preserves_parallel_call_pairs_and_original_history() -> None:
    from evals.window import trim_history

    from stratum.ai import LLMMessage
    from stratum.context import estimate_context_tokens

    first = ToolCallContent(id="first", name="read", arguments={"path": "one"})
    second = ToolCallContent(id="second", name="read", arguments={"path": "two"})
    instruction = UserMessage(content="Keep the original goal")
    step = AssistantMessage((first, second), "faux", "window", "faux", stop_reason="tool_use")
    large = ToolResultMessage(first.id, first.name, (TextContent(text="large log" * 1000),))
    small = ToolResultMessage(second.id, second.name, (TextContent(text="diagnostic"),))
    messages: list[LLMMessage] = [instruction, AssistantMessage((TextContent(text="old" * 700),), "faux", "window", "faux"), step, large, small]
    projected = trim_history(messages, 150)
    assert projected[:2] == [instruction, step] and projected[-1] == small
    assert [msg.tool_call_id for msg in projected if isinstance(msg, ToolResultMessage)] == [first.id, second.id]
    assert estimate_context_tokens(projected) <= 150
    assert messages[3] is large and "large log" in messages[3].text
