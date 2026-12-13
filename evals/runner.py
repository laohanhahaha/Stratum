"""Ablation evaluation runner supporting live LLM APIs, prefix-aware simulation,
multi-agent heterogeneous routing, and real Git/SWE-bench repositories."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from stratum.agent import (
    DEFAULT_SYSTEM_PROMPT,
    BudgetExceededEvent,
    CodingAgentConfig,
    SubagentRole,
    TraceRecorder,
    build_coding_agent,
    default_scout_model_for,
)
from stratum.ai import (
    DEFAULT_REGISTRY,
    AssistantMessage,
    FauxProvider,
    LLMRequest,
    ModelCost,
    ModelSpec,
    ProviderRegistry,
    TextContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    compute_usage,
    resolve_model,
)
from stratum.context import (
    compute_prefix_fingerprint,
    estimate_context_tokens,
)
from stratum.context.compaction import SUMMARIZATION_SYSTEM_PROMPT
from stratum.plugins.coding_summary import CODING_SUMMARIZATION_SYSTEM_PROMPT
from stratum.policy import DockerSandbox, SandboxBackend, SandboxConfig, create_sandbox
from stratum.recovery import CheckpointManager
from stratum.session import CompactionEntry, MessageEntry, SessionManager

from .configs import ABLATION_CONFIGS, DEFAULT_CONTEXT_ABLATION, AblationConfig
from .report import (
    FailureCategory,
    TaskRunMetrics,
    render_markdown_report,
    save_predictions_jsonl,
    save_report,
)
from .tasks import EvalTask, load_tasks
from .window import WindowGuard
from .workspace import (
    IsolationMode,
    apply_post_test_patch,
    extract_model_patch,
    image_has_baked_repo,
    prepare_task_workspace,
    verify_workspace,
)


def _verify_workspace(workspace: Path, command: str) -> bool:
    """Run task verification command (backward-compatible boolean helper)."""
    passed, _ = verify_workspace(workspace, command)
    return passed


def _build_simulated_provider(task: EvalTask, cfg: AblationConfig, model: ModelSpec) -> FauxProvider:
    """
    Build a deterministic prefix-cache-aware simulator that exercises real tools,
    real ContextEngine prefix layout, real Epoch/naive masking, real subagents,
    and real pytest verification without network API keys.
    """
    # Per-session prefix state keyed by cache_key so parent & subagents track cache independently
    sessions_state: dict[str, dict[str, object]] = {}

    target_files = sorted(p for p in task.files if p.endswith(".py") and not p.startswith("tests/"))
    edit_file = task.reference_edits[0][0] if task.reference_edits else (target_files[-1] if target_files else "")
    test_files = sorted(p for p in task.files if p.startswith("tests/"))

    steps: list[tuple[str, dict[str, object]]] = []
    if cfg.enable_multi_agent:
        scout_targets = [p for p in [*test_files[:1], edit_file] if p]
        steps.append(
            (
                "delegate_task",
                {
                    "role": "explorer",
                    "task": f"Inspect {', '.join(scout_targets)} and report exact lines causing test failure.",
                    "focus_files": scout_targets,
                },
            )
        )
    elif cfg.inject_repo_map:
        # RepoMap already injected in Semi-Static zone: go directly to test + target file
        if test_files:
            steps.append(("read", {"path": test_files[0]}))
        if edit_file:
            steps.append(("read", {"path": edit_file}))
        # In naive_per_turn_masking, include a couple extra exploratory reads/greps typical of
        # multi-file tasks so per-turn pruning triggers and its cache-busting penalty is visible
        if cfg.masking_policy.collapse_non_stale_reads:
            for extra_f in target_files:
                if extra_f != edit_file:
                    steps.append(("read", {"path": extra_f}))
            steps.append(("grep", {"pattern": "def "}))
    elif cfg.include_semantic_tools:
        steps.append(("repo_map", {"max_tokens": 800}))
        if edit_file:
            steps.append(("symbol_outline", {"path": edit_file}))
            steps.append(("read", {"path": edit_file}))
    else:
        # Baseline explores via grep + reading all candidate files
        steps.append(("grep", {"pattern": "def "}))
        for f in [*test_files, *target_files]:
            steps.append(("read", {"path": f}))

    for path, old_text, new_text in task.reference_edits:
        steps.append(("edit", {"path": path, "old_text": old_text, "new_text": new_text}))

    # Verify with pytest via bash tool
    steps.append(("bash", {"command": f'"{sys.executable}" -m pytest -q'}))

    coord_step_idx = {"n": 0}
    sub_step_idx: dict[str, int] = {}

    def _compute_sim_usage(req: LLMRequest, active_model: ModelSpec) -> tuple[int, Usage]:
        ck = req.cache_key or "default"
        st = sessions_state.setdefault(
            ck,
            {"prev_fp": None, "prev_msg_count": 0, "prev_prompt_tokens": 0, "ts": 10_000},
        )
        prompt_tokens = estimate_context_tokens(req.messages, system_blocks=req.system_blocks, tools=req.tools)
        prev_fp = st["prev_fp"]
        prev_count = int(st["prev_msg_count"])  # type: ignore[arg-type]
        prev_prompt = int(st["prev_prompt_tokens"])  # type: ignore[arg-type]
        ts = int(st["ts"]) + 5_000  # type: ignore[arg-type]
        st["ts"] = ts

        cache_read = 0
        cache_write = 0
        if req.cache_retention != "none":
            if prev_fp is not None and len(req.messages) >= prev_count:
                curr_prefix_fp = compute_prefix_fingerprint(req, prefix_message_count=prev_count)
                if curr_prefix_fp == prev_fp:
                    cache_read = min(prev_prompt, prompt_tokens)
            if cache_read == 0:
                cache_write = prompt_tokens

        uncached = max(0, prompt_tokens - cache_read - cache_write)
        st["prev_fp"] = compute_prefix_fingerprint(req, prefix_message_count=len(req.messages))
        st["prev_msg_count"] = len(req.messages)
        st["prev_prompt_tokens"] = prompt_tokens

        usage = compute_usage(
            input_tokens=uncached,
            output_tokens=60,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_spec=active_model.cost,
        )
        return ts, usage

    def _handler(req: LLMRequest, call_idx: int) -> AssistantMessage:
        active_model = req.model if req.model.cost.input > 0 else model
        ts, usage = _compute_sim_usage(req, active_model)
        sys_text = req.system_blocks[0].text if req.system_blocks else ""
        if sys_text in (SUMMARIZATION_SYSTEM_PROMPT, CODING_SUMMARIZATION_SYSTEM_PROMPT):
            return AssistantMessage(
                content=(TextContent(text=f"## Goal\n{task.title}\n## Next Steps\nContinue the fix and run tests."),),
                provider=active_model.provider,
                model=active_model.model_id,
                api=active_model.api,
                usage=usage,
                timestamp=ts,
            )

        # Isolated subagent simulated turns (reads candidate files, returns compact brief)
        if "Explorer subagent" in sys_text or "Reviewer & Verifier subagent" in sys_text:
            ck = req.cache_key or "sub"
            idx = sub_step_idx.get(ck, 0)
            sub_step_idx[ck] = idx + 1
            sub_files = [*test_files[:1], *target_files]
            if idx < len(sub_files):
                return AssistantMessage(
                    content=(ToolCallContent(id=f"sub_{call_idx}", name="read", arguments={"path": sub_files[idx]}),),
                    provider=active_model.provider,
                    model=active_model.model_id,
                    api=active_model.api,
                    usage=usage,
                    stop_reason="tool_use",
                    timestamp=ts,
                )
            return AssistantMessage(
                content=(TextContent(text=f"Explorer brief: root cause located in {edit_file or 'target module'}."),),
                provider=active_model.provider,
                model=active_model.model_id,
                api=active_model.api,
                usage=usage,
                stop_reason="stop",
                timestamp=ts,
            )

        idx = coord_step_idx["n"]
        coord_step_idx["n"] = idx + 1
        if idx < len(steps):
            tool_name, args = steps[idx]
            return AssistantMessage(
                content=(ToolCallContent(id=f"sim_{call_idx}", name=tool_name, arguments=args),),
                provider=active_model.provider,
                model=active_model.model_id,
                api=active_model.api,
                usage=usage,
                stop_reason="tool_use",
                timestamp=ts,
            )

        return AssistantMessage(
            content=(TextContent(text=f"Completed fix for {task.id} and verified tests pass."),),
            provider=active_model.provider,
            model=active_model.model_id,
            api=active_model.api,
            usage=usage,
            stop_reason="stop",
            timestamp=ts,
        )

    return FauxProvider(handler=_handler)


def _classify_failure(
    *,
    passed: bool,
    timed_out: bool,
    budget_reason: str | None,
    error_str: str | None,
) -> FailureCategory:
    if passed:
        return "none"
    if timed_out:
        return "timeout"
    if budget_reason == "stuck_loop":
        return "stuck_loop"
    if budget_reason is not None:
        return "budget_exceeded"
    if error_str:
        return "runtime_error"
    return "test_failed"


def _resolve_docker_workdir(docker_image: str | None, requested: str) -> str:
    """Resolve container mount/workdir: 'auto' selects /app for SWE-bench Pro and /testbed otherwise."""
    if requested != "auto":
        return requested
    if docker_image and "swe-bench_pro" in docker_image.lower():
        return "/app"
    return "/testbed"


def _build_eval_sandbox(
    workspace: Path,
    task: EvalTask,
    *,
    simulate: bool,
    use_task_docker: bool,
    docker_workdir: str,
    docker_memory: str,
    docker_image_override: str | None = None,
) -> SandboxBackend | None:
    """
    Bind BashTool to the task's container image (L2 DockerSandbox) for SWE-bench Pro / FeatureBench
    runs so agent-side tests execute in the exact same runtime environment as final verification.
    """
    effective_img = docker_image_override or task.docker_image
    if simulate or not use_task_docker or not effective_img:
        return None
    mount_dir = _resolve_docker_workdir(effective_img, docker_workdir)
    overlay = image_has_baked_repo(effective_img, mount_dir)
    cfg = SandboxConfig(
        mode="docker",
        docker_image=effective_img,
        allow_network=False,
        memory_limit=docker_memory,
        cpu_limit="2.0",
        pids_limit=512,
        readonly_rootfs=False,
        mount_dir=mount_dir,
        overlay_patch_mode=overlay,
    )
    return create_sandbox(workspace, cfg)


def _system_prompt_for_eval(sandbox: SandboxBackend | None, docker_workdir: str) -> str:
    if isinstance(sandbox, DockerSandbox):
        return (
            "You are stratum, a precise coding agent working in a local repository. "
            "Use tools to inspect files before editing, keep changes minimal and verified, "
            "and explain concrete results concisely. "
            f"Shell commands execute inside an isolated Linux Docker container with the repository "
            f"mounted at {docker_workdir}; use standard POSIX shell commands and avoid interactive pagers."
        )
    return DEFAULT_SYSTEM_PROMPT


async def run_single_eval(
    task: EvalTask,
    cfg: AblationConfig,
    *,
    model: ModelSpec,
    simulate: bool = False,
    api_key: str | None = None,
    max_turns: int | None = None,
    task_timeout_sec: float = 180.0,
    repo_cache_dir: Path | None = None,
    isolation_mode: IsolationMode = "archive",
    scout_model: ModelSpec | None = None,
    use_task_docker: bool = True,
    docker_workdir: str = "auto",
    docker_memory: str = "4g",
    docker_image_override: str | None = None,
    trace_dir: Path | None = None,
) -> TaskRunMetrics:
    started = time.perf_counter()
    effective_img = docker_image_override or task.docker_image
    resolved_wd = _resolve_docker_workdir(effective_img, docker_workdir)
    with prepare_task_workspace(
        task,
        config_name=cfg.name,
        repo_cache_dir=repo_cache_dir,
        isolation_mode=isolation_mode,
        docker_image=effective_img if (use_task_docker and not simulate) else None,
        docker_workdir=resolved_wd,
    ) as workspace:
        registry: ProviderRegistry
        run_model = model
        resolved_scout: ModelSpec | None = scout_model

        if simulate:
            base_cost = (
                model.cost
                if model.cost.input > 0
                else ModelCost(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
            )
            run_model = ModelSpec(
                provider="faux",
                model_id=f"sim-{model.model_id}",
                api="faux",
                context_window=model.context_window,
                max_output_tokens=model.max_output_tokens,
                cost=base_cost,
                supports_cache_control=True,
            )
            if cfg.enable_multi_agent and cfg.heterogeneous_routing:
                real_scout = scout_model or default_scout_model_for(model)
                scout_cost = (
                    real_scout.cost
                    if real_scout.cost.input > 0 and real_scout.key != model.key
                    else ModelCost(
                        input=base_cost.input * 0.25,
                        output=base_cost.output * 0.25,
                        cache_read=base_cost.cache_read * 0.25,
                        cache_write=base_cost.cache_write * 0.25,
                    )
                )
                resolved_scout = ModelSpec(
                    provider="faux",
                    model_id=f"sim-scout-{real_scout.model_id}",
                    api="faux",
                    context_window=real_scout.context_window,
                    max_output_tokens=real_scout.max_output_tokens,
                    cost=scout_cost,
                    supports_cache_control=True,
                )
            registry = ProviderRegistry()
            registry.register("faux", _build_simulated_provider(task, cfg, run_model))
        else:
            registry = DEFAULT_REGISTRY

        session_mgr = SessionManager.in_memory(str(workspace))
        effective_img = docker_image_override or task.docker_image
        resolved_workdir = _resolve_docker_workdir(effective_img, docker_workdir)
        task_sandbox = _build_eval_sandbox(
            workspace,
            task,
            simulate=simulate,
            use_task_docker=use_task_docker,
            docker_workdir=resolved_workdir,
            docker_memory=docker_memory,
            docker_image_override=docker_image_override,
        )
        trace_file: Path | None = None
        if trace_dir is not None:
            safe_id = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in task.id)[:96]
            trace_file = trace_dir / f"{safe_id}__{cfg.name}.trace.jsonl"
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            if trace_file.exists():
                trace_file.unlink()
        trace_recorder = TraceRecorder(path=trace_file)

        role_models: dict[SubagentRole, ModelSpec] | None = None
        if cfg.enable_multi_agent and resolved_scout is not None:
            role_models = {"explorer": resolved_scout, "reviewer": resolved_scout}

        window = cfg.compaction_settings.max_context_tokens
        guard = WindowGuard(window - cfg.compaction_settings.reserve_tokens) if window and not cfg.compaction_settings.guard_window else None
        recall = cfg.enable_session_recall
        if recall is None:
            recall = cfg.masking_policy.enabled or cfg.include_semantic_tools
        assembled = build_coding_agent(
            CodingAgentConfig(
                cwd=workspace,
                model=run_model,
                session=session_mgr,
                system_prompt=_system_prompt_for_eval(task_sandbox, resolved_workdir),
                registry=registry,
                api_key=api_key,
                cache_retention=cfg.prefix_config.cache_retention,
                include_semantic_tools=cfg.include_semantic_tools,
                enable_diagnostics=cfg.enable_diagnostics,
                enable_session_recall=recall,
                hooks=[*cfg.legacy_hooks(), *([guard] if guard else [])],
                enable_multi_agent=cfg.enable_multi_agent,
                sandbox=task_sandbox,
                context_policy=cfg.context_policy,
                compaction_settings=cfg.compaction_settings,
                prefix_config=cfg.prefix_config,
                inject_repo_map=cfg.inject_repo_map,
                max_turns=max_turns,
                checkpoint_manager=CheckpointManager(workspace),
                subagent_role_models=role_models,
                auto_heterogeneous_routing=cfg.heterogeneous_routing,
                trace=trace_recorder,
            )
        )
        agent = assembled.session
        orchestrator = assembled.orchestrator

        error_str: str | None = None
        timed_out = False
        budget_reason: str | None = None
        cancel_event = asyncio.Event()

        async def _drive_agent() -> None:
            nonlocal budget_reason
            stream = agent.prompt(task.prompt, cancel_event=cancel_event)
            async for ev in stream:
                if isinstance(ev, BudgetExceededEvent):
                    budget_reason = ev.reason
            await stream.result()

        try:
            await asyncio.wait_for(_drive_agent(), timeout=task_timeout_sec)
        except TimeoutError:
            timed_out = True
            cancel_event.set()
            error_str = f"Task timed out after {task_timeout_sec:.0f}s"
        except Exception as exc:
            error_str = str(exc)
        finally:
            await agent.aclose()

        model_patch = await asyncio.to_thread(extract_model_patch, workspace)

        # Standard SWE-bench / FeatureBench protocol: apply hidden evaluation tests AFTER agent finishes
        test_patch_ok = True
        if task.test_patch and (task.test_patch_stage == "post" or task.reverse_test_patch):
            test_patch_ok, patch_err = await asyncio.to_thread(
                apply_post_test_patch,
                workspace,
                task.test_patch,
                reverse=task.reverse_test_patch,
            )
            if not test_patch_ok and not error_str:
                error_str = f"Failed to apply post-stage test_patch: {patch_err}"

        if test_patch_ok:
            verify_docker_img = effective_img if (use_task_docker and not simulate) else None
            if verify_docker_img and task.verify_command.startswith("pytest"):
                verify_cmd = f"PYTHONPATH={resolved_workdir}/lib:{resolved_workdir}/src:{resolved_workdir} {task.verify_command}"
            else:
                verify_cmd = task.verify_command
            passed, _verify_out = await asyncio.to_thread(
                verify_workspace,
                workspace,
                verify_cmd,
                docker_image=verify_docker_img,
                docker_workdir=resolved_workdir,
            )
        else:
            passed = False

        duration = time.perf_counter() - started

        branch = session_mgr.get_branch()
        assistant_msgs = [
            e.message
            for e in branch
            if isinstance(e, MessageEntry) and isinstance(e.message, AssistantMessage)
        ]
        tool_calls = sum(len(m.tool_calls) for m in assistant_msgs)
        peak_prompt = max((m.usage.prompt_tokens for m in assistant_msgs), default=0)
        usage = agent.cumulative_usage()
        main_usage = Usage.combine([message.usage for message in assistant_msgs])
        summaries = [entry for entry in branch if isinstance(entry, CompactionEntry)]
        discarded = agent.background_compaction.discarded_usage
        summary_usage = Usage.combine([entry.usage for entry in summaries if entry.usage is not None] + discarded)
        summary_prompts = [tokens for entry in summaries for tokens in entry.details.get("summary_prompt_tokens", [])]
        summary_outputs = [tokens for entry in summaries for tokens in entry.details.get("summary_output_tokens", [])]
        summary_prompts.extend(usage.prompt_tokens for usage in discarded)
        summary_outputs.extend(usage.output_tokens for usage in discarded)
        calls = [call for message in assistant_msgs for call in message.tool_calls]
        reads = [str(call.arguments["path"]) for call in calls if call.name == "read" and "path" in call.arguments]
        recall_results = [
            entry.message for entry in branch
            if isinstance(entry, MessageEntry) and isinstance(entry.message, ToolResultMessage)
            and entry.message.tool_name == "session_recall"
        ]
        effective_window = window or run_model.context_window
        cache_rep = agent.cache_report()
        unexpected_missed = sum(m.missed_tokens for m in cache_rep.misses if m.reason == "prefix_mutated")

        sub_totals = orchestrator.totals() if orchestrator is not None else {}
        sub_runs = int(sub_totals.get("runs", 0))
        sub_tokens = int(sub_totals.get("total_tokens", 0))
        sub_cost = float(sub_totals.get("total_cost_usd", 0.0))

        if not passed and error_str is None and assistant_msgs and assistant_msgs[-1].stop_reason == "error":
            error_str = assistant_msgs[-1].error_message or "LLM provider returned stop_reason=error"

        failure_category = _classify_failure(
            passed=passed,
            timed_out=timed_out,
            budget_reason=budget_reason,
            error_str=error_str,
        )
        trace_recorder.record_event(
            "session",
            "harness",
            "eval_outcome",
            status="ok" if passed else ("budget_exceeded" if budget_reason else "error"),
            error=error_str,
            attributes={
                "task_id": task.id,
                "config_name": cfg.name,
                "passed": passed,
                "failure_category": failure_category,
                "timed_out": timed_out,
                "turns": len(assistant_msgs),
            },
        )
        trace_summary = trace_recorder.summary()

        return TaskRunMetrics(
            task_id=task.id,
            config_name=cfg.name,
            passed=passed,
            turns=len(assistant_msgs),
            tool_calls=tool_calls,
            peak_prompt_tokens=peak_prompt,
            total_prompt_tokens=main_usage.prompt_tokens,
            cache_read_tokens=main_usage.cache_read_tokens,
            cache_hit_rate=cache_rep.overall_hit_rate,
            missed_tokens=cache_rep.missed_tokens,
            missed_cost_usd=cache_rep.missed_cost_usd,
            epoch_collapses=cache_rep.epoch_resets,
            compactions=len(summaries),
            main_cost_usd=main_usage.cost.total,
            summary_cost_usd=summary_usage.cost.total,
            summary_calls=len(summary_prompts),
            summary_prompt_tokens=summary_usage.prompt_tokens,
            peak_summary_prompt_tokens=max(summary_prompts, default=0),
            peak_summary_output_tokens=max(summary_outputs, default=0),
            peak_total_tokens=max((message.usage.total_tokens for message in assistant_msgs), default=0),
            over_window_total=sum(message.usage.total_tokens > effective_window for message in assistant_msgs),
            over_window_summary_total=sum(
                prompt + output > effective_window for prompt, output in zip(summary_prompts, summary_outputs, strict=True)
            ),
            context_window=effective_window,
            over_window_requests=sum(message.usage.prompt_tokens > effective_window for message in assistant_msgs),
            over_window_summaries=sum(tokens > effective_window for tokens in summary_prompts),
            trimmed_requests=guard.trimmed_requests if guard else 0,
            repeated_reads=len(reads) - len(set(reads)),
            recall_calls=sum(call.name == "session_recall" for call in calls),
            recall_hits=sum(not result.is_error and result.details.get("matches", 1) > 0 for result in recall_results),
            # Total cost ALWAYS includes subagent spend for honest single-vs-multi comparisons
            total_cost_usd=usage.cost.total + sub_cost,
            duration_sec=duration,
            error=error_str,
            failure_category=failure_category,
            unexpected_missed_tokens=unexpected_missed,
            subagent_runs=sub_runs,
            subagent_tokens=sub_tokens,
            subagent_cost_usd=sub_cost,
            model_patch=model_patch,
            trace_path=str(trace_file) if trace_file is not None else None,
            suspected_blame=trace_summary.suspected_blame,
        )


def _load_resume_metrics(
    output_dir: Path | None,
    *,
    retry_categories: set[str] | None = None,
) -> dict[tuple[str, str], TaskRunMetrics]:
    """Load previously completed runs from `<output_dir>/latest.json` for `--resume`."""
    if output_dir is None:
        return {}
    json_path = output_dir / "latest.json"
    if not json_path.exists():
        return {}
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rows = payload.get("runs", [])
    except Exception:
        return {}
    skip_retry = retry_categories if retry_categories is not None else {"runtime_error"}
    loaded: dict[tuple[str, str], TaskRunMetrics] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        if not item.get("passed") and item.get("failure_category") in skip_retry:
            continue
        # Legacy reports before stop_reason="error" attribution recorded 0-token API errors as test_failed
        if (
            "runtime_error" in skip_retry
            and not item.get("passed")
            and int(item.get("total_prompt_tokens", 0)) == 0
            and int(item.get("turns", 0)) <= 1
        ):
            continue
        try:
            m = TaskRunMetrics(
                task_id=str(item["task_id"]),
                config_name=str(item["config_name"]),
                passed=bool(item["passed"]),
                turns=int(item["turns"]),
                tool_calls=int(item["tool_calls"]),
                peak_prompt_tokens=int(item["peak_prompt_tokens"]),
                total_prompt_tokens=int(item["total_prompt_tokens"]),
                cache_read_tokens=int(item["cache_read_tokens"]),
                cache_hit_rate=float(item["cache_hit_rate"]),
                missed_tokens=int(item["missed_tokens"]),
                missed_cost_usd=float(item["missed_cost_usd"]),
                epoch_collapses=int(item["epoch_collapses"]),
                compactions=int(item["compactions"]),
                main_cost_usd=float(item.get("main_cost_usd", 0)),
                summary_cost_usd=float(item.get("summary_cost_usd", 0)),
                summary_calls=int(item.get("summary_calls", 0)),
                summary_prompt_tokens=int(item.get("summary_prompt_tokens", 0)),
                peak_summary_prompt_tokens=int(item.get("peak_summary_prompt_tokens", 0)),
                peak_summary_output_tokens=int(item.get("peak_summary_output_tokens", 0)),
                peak_total_tokens=int(item.get("peak_total_tokens", 0)),
                over_window_total=int(item.get("over_window_total", 0)),
                over_window_summary_total=int(item.get("over_window_summary_total", 0)),
                context_window=int(item.get("context_window", 0)),
                over_window_requests=int(item.get("over_window_requests", 0)),
                over_window_summaries=int(item.get("over_window_summaries", 0)),
                trimmed_requests=int(item.get("trimmed_requests", 0)),
                repeated_reads=int(item.get("repeated_reads", 0)),
                recall_calls=int(item.get("recall_calls", 0)),
                recall_hits=int(item.get("recall_hits", 0)),
                total_cost_usd=float(item["total_cost_usd"]),
                duration_sec=float(item["duration_sec"]),
                error=item.get("error"),
                failure_category=item.get("failure_category", "none"),
                unexpected_missed_tokens=int(item.get("unexpected_missed_tokens", 0)),
                subagent_runs=int(item.get("subagent_runs", 0)),
                subagent_tokens=int(item.get("subagent_tokens", 0)),
                subagent_cost_usd=float(item.get("subagent_cost_usd", 0.0)),
                model_patch=str(item.get("model_patch", "")),
                trace_path=str(item["trace_path"]) if item.get("trace_path") is not None else None,
                suspected_blame=str(item["suspected_blame"]) if item.get("suspected_blame") is not None else None,
            )
            loaded[(m.task_id, m.config_name)] = m
        except (KeyError, TypeError, ValueError):
            continue
    return loaded


async def run_ablation_suite(
    *,
    config_names: list[str],
    tasks: list[EvalTask],
    model: ModelSpec,
    simulate: bool = False,
    api_key: str | None = None,
    max_turns: int | None = None,
    task_timeout_sec: float = 180.0,
    verbose: bool = False,
    concurrency: int = 1,
    output_dir: Path | None = None,
    repo_cache_dir: Path | None = None,
    isolation_mode: IsolationMode = "archive",
    scout_model: ModelSpec | None = None,
    predictions_out: Path | None = None,
    use_task_docker: bool = True,
    docker_workdir: str = "auto",
    docker_memory: str = "4g",
    docker_image_override: str | None = None,
    resume: bool = False,
    retry_categories: set[str] | None = None,
) -> list[TaskRunMetrics]:
    jobs: list[tuple[int, str, EvalTask]] = []
    idx = 0
    for cfg_name in config_names:
        for task in tasks:
            idx += 1
            jobs.append((idx, cfg_name, task))

    total = len(jobs)
    sem = asyncio.Semaphore(max(1, concurrency))
    ordered: list[TaskRunMetrics | None] = [None] * total
    mode_label = "simulated-prefix-cache" if simulate else "live-api"

    resumed_map = (
        _load_resume_metrics(output_dir, retry_categories=retry_categories) if resume else {}
    )
    for slot, (_job_idx, cfg_name, task) in enumerate(jobs):
        prev = resumed_map.get((task.id, cfg_name))
        if prev is not None:
            ordered[slot] = prev
    if resumed_map and verbose:
        reused = sum(1 for m in ordered if m is not None)
        print(f"Resumed {reused}/{total} completed runs from {output_dir / 'latest.json' if output_dir else 'cache'}.", flush=True)

    async def _run_job(slot: int, job_idx: int, cfg_name: str, task: EvalTask) -> None:
        if ordered[slot] is not None:
            return
        cfg = ABLATION_CONFIGS[cfg_name]
        async with sem:
            if verbose:
                print(f"[{job_idx}/{total}] Running {task.id} ({cfg_name})...", flush=True)
            t0 = time.perf_counter()
            try:
                metrics = await run_single_eval(
                    task,
                    cfg,
                    model=model,
                    simulate=simulate,
                    api_key=api_key,
                    max_turns=max_turns,
                    task_timeout_sec=task_timeout_sec,
                    repo_cache_dir=repo_cache_dir,
                    isolation_mode=isolation_mode,
                    scout_model=scout_model,
                    use_task_docker=use_task_docker,
                    docker_workdir=docker_workdir,
                    docker_memory=docker_memory,
                    docker_image_override=docker_image_override,
                    trace_dir=(output_dir / "traces") if output_dir is not None else None,
                )
            except Exception as exc:
                metrics = TaskRunMetrics(
                    task_id=task.id,
                    config_name=cfg_name,
                    passed=False,
                    turns=0,
                    tool_calls=0,
                    peak_prompt_tokens=0,
                    total_prompt_tokens=0,
                    cache_read_tokens=0,
                    cache_hit_rate=0.0,
                    missed_tokens=0,
                    missed_cost_usd=0.0,
                    epoch_collapses=0,
                    compactions=0,
                    total_cost_usd=0.0,
                    duration_sec=time.perf_counter() - t0,
                    error=f"{type(exc).__name__}: {exc}",
                    failure_category="runtime_error",
                )
            ordered[slot] = metrics
            done_rows = [m for m in ordered if m is not None]
            if output_dir is not None:
                save_report(
                    done_rows,
                    output_dir=output_dir,
                    mode_label=mode_label,
                    model_key=model.key,
                )
            if predictions_out is not None:
                save_predictions_jsonl(
                    done_rows,
                    output_path=predictions_out,
                    model_key=model.key,
                )
            if verbose:
                status = "PASS" if metrics.passed else f"FAIL({metrics.failure_category})"
                err_suffix = f" err={metrics.error}" if metrics.error else ""
                print(
                    f"  [{job_idx}/{total}] {task.id} ({cfg_name}) -> {status} turns={metrics.turns} "
                    f"prompt={metrics.total_prompt_tokens} hit={metrics.cache_hit_rate * 100:.1f}% "
                    f"epochs={metrics.epoch_collapses} cost=${metrics.total_cost_usd:.5f} "
                    f"({metrics.duration_sec:.1f}s){err_suffix}",
                    flush=True,
                )

    await asyncio.gather(*(_run_job(slot, job_idx, cfg_name, task) for slot, (job_idx, cfg_name, task) in enumerate(jobs)))
    return [m for m in ordered if m is not None]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.runner", description="Run stratum ablation evaluation suite")
    parser.add_argument("--model", default="anthropic/claude-sonnet-4-5", help="Model spec for pricing and live API")
    parser.add_argument(
        "--scout-model",
        default=None,
        help="Optional explicit model spec for explorer/reviewer roles in multi_agent_hetero",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_CONTEXT_ABLATION),
        choices=list(ABLATION_CONFIGS.keys()),
        help="Ablation configurations to compare",
    )
    parser.add_argument("--tasks-file", default=None, help="JSON or JSONL (including SWE-bench) evaluation tasks file")
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task IDs to run")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks to run from tasks file")
    parser.add_argument("--max-turns", type=int, help="Optional turn limit per task (default: unlimited)")
    parser.add_argument("--task-timeout", type=float, default=180.0, help="Per-task timeout in seconds")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of eval tasks to run in parallel")
    parser.add_argument("--repo-cache-dir", default=".stratum/eval_repos", help="Local bare-mirror cache for Git/SWE-bench repos")
    parser.add_argument(
        "--isolation",
        choices=["archive", "worktree"],
        default="archive",
        help="Git repo checkout mode: 'archive' (anti-leakage fresh git init) or 'worktree' (fast detached worktree)",
    )
    parser.add_argument("--predictions-out", default=None, help="Optional path to emit SWE-bench predictions.jsonl")
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="Disable per-task DockerSandbox execution even when tasks specify docker_image",
    )
    parser.add_argument(
        "--docker-workdir",
        default="auto",
        help="Container mount/workdir path ('auto' uses /app for SWE-bench Pro and /testbed for FeatureBench)",
    )
    parser.add_argument(
        "--docker-memory",
        default="4g",
        help="Memory limit per task DockerSandbox container (default 4g)",
    )
    parser.add_argument(
        "--docker-image-override",
        default=None,
        help="Optional local Docker image override for all tasks (e.g. stratum-featurebench-py313:latest)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-task progress logs")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed runs in <output-dir>/latest.json (skipping already finished runs)",
    )
    parser.add_argument(
        "--retry-failures",
        nargs="+",
        default=["runtime_error"],
        choices=["runtime_error", "timeout", "budget_exceeded", "stuck_loop", "test_failed"],
        help="Failure categories to re-run when --resume is set (default: runtime_error)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run offline prefix-cache-aware simulation exercising real tools and pytest verification",
    )
    parser.add_argument("--output-dir", default="evals/results", help="Directory for Markdown/JSON reports")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = resolve_model(args.model)
    scout_model = resolve_model(args.scout_model) if args.scout_model else None
    tasks = load_tasks(Path(args.tasks_file) if args.tasks_file else None)
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [t for t in tasks if t.id in wanted]
    if args.limit is not None and args.limit > 0:
        tasks = tasks[: args.limit]

    results = asyncio.run(
        run_ablation_suite(
            config_names=args.configs,
            tasks=tasks,
            model=model,
            simulate=args.simulate,
            max_turns=args.max_turns,
            task_timeout_sec=args.task_timeout,
            verbose=not args.quiet,
            concurrency=args.concurrency,
            output_dir=Path(args.output_dir),
            repo_cache_dir=Path(args.repo_cache_dir),
            isolation_mode=args.isolation,
            scout_model=scout_model,
            predictions_out=Path(args.predictions_out) if args.predictions_out else None,
            use_task_docker=not args.no_docker,
            docker_workdir=args.docker_workdir,
            docker_memory=args.docker_memory,
            docker_image_override=args.docker_image_override,
            resume=args.resume,
            retry_categories=set(args.retry_failures),
        )
    )
    mode_label = "simulated-prefix-cache" if args.simulate else "live-api"
    md_path, json_path = save_report(
        results,
        output_dir=Path(args.output_dir),
        mode_label=mode_label,
        model_key=model.key,
    )
    print(render_markdown_report(results, mode_label=mode_label, model_key=model.key))
    print(f"Saved report: {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
