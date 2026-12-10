"""Dataset builders for modern large-scale coding agent evaluation:

1. `fetch`: Download stratified subsets of SWE-bench Pro (default/hard), FeatureBench (full/lite),
   SWE-bench Live (verified/lite), SWE-EVO, or SWE-bench Verified/Lite via HuggingFace Datasets Server.
2. `mine-git-prs`: Mine real multi-file bug-fix commits from any local Git repository into reproducible JSONL tasks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from .tasks import task_from_dict
from .workspace import apply_patch, prepare_task_workspace, verify_workspace

# Preset -> (hf_dataset_id, hf_config, hf_split)
BENCHMARK_PRESETS: dict[str, tuple[str, str, str]] = {
    "pro": ("ScaleAI/SWE-bench_Pro", "default", "test"),
    "pro-hard": ("ScaleAI/SWE-bench_Pro", "hard", "test"),
    "featurebench": ("LiberCoders/FeatureBench", "default", "full"),
    "featurebench-lite": ("LiberCoders/FeatureBench", "default", "lite"),
    "live": ("SWE-bench-Live/SWE-bench-Live", "default", "verified"),
    "live-lite": ("SWE-bench-Live/SWE-bench-Live", "default", "lite"),
    "swe-evo": ("Fsoft-AIC/SWE-EVO", "default", "test"),
    "verified": ("princeton-nlp/SWE-bench_Verified", "default", "test"),
    "lite": ("princeton-nlp/SWE-bench_Lite", "default", "test"),
}

SWEBENCH_DATASETS: dict[str, str] = {k: v[0] for k, v in BENCHMARK_PRESETS.items()}

_LANG_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "tsx": "typescript",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "java": "java",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
}


def _norm_lang(raw: str) -> str:
    cleaned = raw.strip().lower()
    return _LANG_ALIASES.get(cleaned, cleaned)


def _http_get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any],
    max_attempts: int = 4,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(1.0 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(1.0 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def fetch_benchmark_rows(
    *,
    preset: str = "pro",
    config: str | None = None,
    hf_split: str | None = None,
    limit: int = 50,
    repos: list[str] | None = None,
    langs: list[str] | None = None,
    stratified: bool = True,
    max_scan: int | None = None,
    timeout_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch coding-agent benchmark rows from HuggingFace Datasets Server with retries & stratification."""
    if preset in BENCHMARK_PRESETS:
        dataset_name, default_cfg, default_split = BENCHMARK_PRESETS[preset]
    else:
        dataset_name, default_cfg, default_split = preset, "default", "test"

    cfg_name = config or default_cfg
    split_name = hf_split or default_split

    base_url = "https://datasets-server.huggingface.co/rows"
    wanted_repos = {r.strip().lower() for r in (repos or []) if r.strip()}
    wanted_langs = {_norm_lang(lang) for lang in (langs or []) if lang.strip()}

    all_rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    scan_cap = max_scan if max_scan is not None else (800 if (stratified or wanted_repos or wanted_langs) else max(limit, 100))

    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        while offset < scan_cap:
            length = min(page_size, scan_cap - offset)
            resp = _http_get_with_retry(
                client,
                base_url,
                params={
                    "dataset": dataset_name,
                    "config": cfg_name,
                    "split": split_name,
                    "offset": offset,
                    "length": length,
                },
            )
            payload = resp.json()
            batch = payload.get("rows", [])
            if not batch:
                break
            for item in batch:
                row = item.get("row", item)
                if not isinstance(row, dict):
                    continue
                if wanted_repos and str(row.get("repo", "")).lower() not in wanted_repos:
                    continue
                if wanted_langs:
                    row_lang = _norm_lang(str(row.get("repo_language") or row.get("language") or ""))
                    if row_lang not in wanted_langs:
                        continue
                enriched = dict(row)
                enriched.setdefault("benchmark", preset)
                all_rows.append(enriched)
            if len(batch) < length:
                break
            offset += length

    if limit <= 0 or len(all_rows) <= limit:
        return all_rows

    if not stratified:
        return all_rows[:limit]

    # Round-robin stratified sample across (language, repo) buckets for balanced polyglot & repo coverage
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        lang = _norm_lang(str(row.get("repo_language") or row.get("language") or "any"))
        repo = str(row.get("repo", "unknown"))
        by_bucket[f"{lang}::{repo}"].append(row)

    selected: list[dict[str, Any]] = []
    bucket_keys = sorted(by_bucket.keys())
    idx = 0
    while len(selected) < limit and bucket_keys:
        next_keys: list[str] = []
        for bk in bucket_keys:
            bucket = by_bucket[bk]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
            if idx + 1 < len(bucket):
                next_keys.append(bk)
        bucket_keys = next_keys
        idx += 1
    return selected


def fetch_swebench_rows(
    *,
    split: str = "verified",
    limit: int = 50,
    repos: list[str] | None = None,
    stratified: bool = True,
    timeout_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper around `fetch_benchmark_rows`."""
    return fetch_benchmark_rows(
        preset=split,
        limit=limit,
        repos=repos,
        stratified=stratified,
        timeout_sec=timeout_sec,
    )


def _git_text(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def _is_test_path(path: str) -> bool:
    norm = path.replace("\\", "/").lower()
    name = norm.rsplit("/", 1)[-1]
    return (
        norm.startswith("tests/")
        or "/tests/" in norm
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def mine_git_pr_tasks(
    repo_path: Path,
    *,
    limit: int = 20,
    max_commits_scan: int = 400,
    test_patch_stage: str = "pre",
    verify: bool = False,
) -> list[dict[str, Any]]:
    """
    Mine real multi-file Python bug-fix/feature commits from a local Git repository.
    Selects non-merge commits touching both production `.py` files and `tests/` `.py` files,
    extracting `base_commit`, `test_patch`, `gold_patch`, and targeted `pytest` verification.
    """
    repo_root = repo_path.resolve()
    log_out = _git_text(
        ["log", "--no-merges", f"-n{max_commits_scan}", "--format=%H\t%s"],
        cwd=repo_root,
    )
    tasks: list[dict[str, Any]] = []
    repo_slug = repo_root.name

    for line in log_out.splitlines():
        if len(tasks) >= limit:
            break
        sha, _, subject = line.partition("\t")
        sha = sha.strip()
        subject = subject.strip()
        if not sha:
            continue

        parents = _git_text(["rev-list", "--parents", "-n1", sha], cwd=repo_root).strip().split()
        if len(parents) < 2:
            continue
        base_commit = parents[1]

        changed = [
            p.strip()
            for p in _git_text(["diff", "--name-only", base_commit, sha], cwd=repo_root).splitlines()
            if p.strip()
        ]
        py_files = [p for p in changed if p.endswith(".py")]
        test_files = [p for p in py_files if _is_test_path(p)]
        src_files = [p for p in py_files if not _is_test_path(p)]

        if not test_files or not src_files or len(src_files) > 8 or len(test_files) > 5:
            continue

        test_patch = _git_text(["diff", base_commit, sha, "--", *test_files], cwd=repo_root)
        gold_patch = _git_text(["diff", base_commit, sha, "--", *src_files], cwd=repo_root)
        if not test_patch.strip() or not gold_patch.strip():
            continue

        commit_body = _git_text(["log", "-1", "--format=%B", sha], cwd=repo_root).strip()
        verify_cmd = "pytest -q " + " ".join(test_files)
        task_id = f"{repo_slug}_{sha[:10]}"
        prompt = (
            f"Repository: {repo_slug}\n"
            f"Task summary: {subject}\n\n"
            f"Context from issue/commit description:\n{commit_body}\n\n"
            f"Tests in {', '.join(test_files)} define the expected behavior. "
            "Investigate the codebase, implement a minimal fix in the source modules, and verify tests pass."
        )
        item: dict[str, Any] = {
            "id": task_id,
            "title": f"{repo_slug}: {subject}",
            "prompt": prompt,
            "git_repo": str(repo_root),
            "base_commit": base_commit,
            "test_patch": test_patch,
            "test_patch_stage": test_patch_stage,
            "gold_patch": gold_patch,
            "verify_command": verify_cmd,
            "tags": ["git-pr", repo_slug],
        }

        if verify:
            eval_task = task_from_dict({**item, "test_patch_stage": "pre"})
            try:
                with prepare_task_workspace(eval_task, config_name="mine_verify", isolation_mode="archive") as ws:
                    failed_before, _ = verify_workspace(ws, eval_task.verify_command)
                    if failed_before:
                        continue
                    ok_apply, _ = apply_patch(ws, gold_patch)
                    if not ok_apply:
                        continue
                    passed_after, _ = verify_workspace(ws, eval_task.verify_command)
                    if not passed_after:
                        continue
            except Exception:
                continue

        tasks.append(item)

    return tasks


def write_jsonl(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


def _add_fetch_args(p: argparse.ArgumentParser, *, default_preset: str) -> None:
    p.add_argument(
        "--preset",
        "--split",
        dest="preset",
        default=default_preset,
        help=(
            "Benchmark preset (" + ", ".join(BENCHMARK_PRESETS.keys()) + ") "
            "or a raw HuggingFace dataset id (e.g. ScaleAI/SWE-bench_Pro)"
        ),
    )
    p.add_argument("--config", default=None, help="Optional HF dataset config override (e.g. 'default', 'hard')")
    p.add_argument("--hf-split", default=None, help="Optional HF split override (e.g. 'test', 'lite', 'full')")
    p.add_argument("--limit", type=int, default=50, help="Number of instances to save")
    p.add_argument("--repos", nargs="*", default=None, help="Optional filter e.g. django/django NodeBB/NodeBB")
    p.add_argument(
        "--langs",
        nargs="*",
        default=None,
        help="Optional language filter for polyglot datasets (e.g. python go ts js)",
    )
    p.add_argument("--no-stratified", action="store_true", help="Disable round-robin repo/language stratification")
    p.add_argument("--output", default=None, help="Output JSONL path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.datasets",
        description="Build modern large-scale real-repo datasets for stratum evaluation",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser(
        "fetch",
        help="Fetch stratified SWE-bench Pro, FeatureBench, SWE-bench Live, SWE-EVO, or SWE-bench Verified/Lite",
    )
    _add_fetch_args(p_fetch, default_preset="pro")

    p_swe = sub.add_parser("fetch-swebench", help="Alias for `fetch` (backward compatible)")
    _add_fetch_args(p_swe, default_preset="verified")

    p_mine = sub.add_parser("mine-git-prs", help="Mine reproducible multi-file bugfix tasks from a local Git repo")
    p_mine.add_argument("--repo", required=True, help="Path to local Git repository")
    p_mine.add_argument("--limit", type=int, default=20, help="Max tasks to mine")
    p_mine.add_argument("--max-scan", type=int, default=400, help="Max git commits to scan")
    p_mine.add_argument(
        "--test-patch-stage",
        choices=["pre", "post"],
        default="pre",
        help="Whether evaluation applies test_patch before ('pre') or after ('post') agent runs",
    )
    p_mine.add_argument(
        "--verify",
        action="store_true",
        help="Verify each mined commit fails at base+test_patch and passes after gold_patch",
    )
    p_mine.add_argument("--output", required=True, help="Output JSONL file path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd in ("fetch", "fetch-swebench"):
        rows = fetch_benchmark_rows(
            preset=args.preset,
            config=args.config,
            hf_split=args.hf_split,
            limit=args.limit,
            repos=args.repos,
            langs=args.langs,
            stratified=not args.no_stratified,
        )
        default_name = f"{args.preset.replace('/', '_')}_{len(rows)}.jsonl"
        out_path = Path(args.output) if args.output else Path("evals/datasets") / default_name
        out = write_jsonl(rows, out_path)
        repos_summary: dict[str, int] = defaultdict(int)
        langs_summary: dict[str, int] = defaultdict(int)
        for r in rows:
            repos_summary[str(r.get("repo", "unknown"))] += 1
            lang = str(r.get("repo_language") or r.get("language") or "").strip()
            if lang:
                langs_summary[_norm_lang(lang)] += 1
        print(f"Saved {len(rows)} '{args.preset}' tasks to {out}")
        if langs_summary:
            lang_line = ", ".join(f"{k}={v}" for k, v in sorted(langs_summary.items()))
            print(f"  Languages: {lang_line}")
        for repo, count in sorted(repos_summary.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {repo}: {count}")
        return 0

    if args.cmd == "mine-git-prs":
        rows = mine_git_pr_tasks(
            Path(args.repo),
            limit=args.limit,
            max_commits_scan=args.max_scan,
            test_patch_stage=args.test_patch_stage,
            verify=args.verify,
        )
        out = write_jsonl(rows, Path(args.output))
        print(f"Mined {len(rows)} reproducible Git PR tasks from {args.repo} -> {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
