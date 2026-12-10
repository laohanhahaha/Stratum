"""Isolated workspace materialization for inline, local-directory, and Git/SWE-bench eval tasks."""

from __future__ import annotations

import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from .tasks import EvalTask

IsolationMode = Literal["archive", "worktree"]

_DIFF_PATH_RE = re.compile(r"^(?:---|\+\+\+)\s+[ab]/(.+)$", re.MULTILINE)
_BAKED_REPO_CACHE: dict[tuple[str, str], bool] = {}


def image_has_baked_repo(docker_image: str | None, docker_workdir: str) -> bool:
    """
    Return True if `docker_image` exists locally and already contains a git repository at
    `docker_workdir` (e.g. official SWE-bench Pro / FeatureBench images with pre-installed
    `node_modules`, git submodules, or compiled artifacts inside `/app` or `/testbed`).
    """
    if not docker_image:
        return False
    key = (docker_image, docker_workdir)
    cached = _BAKED_REPO_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        inspect = subprocess.run(
            ["docker", "image", "inspect", docker_image],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10.0,
            check=False,
        )
        if inspect.returncode != 0:
            _BAKED_REPO_CACHE[key] = False
            return False
        probe = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                docker_image,
                "sh",
                "-c",
                f"test -d '{docker_workdir}/.git'",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20.0,
            check=False,
        )
        result = probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        result = False
    _BAKED_REPO_CACHE[key] = result
    return result


def _archive_from_docker_image(
    docker_image: str,
    docker_workdir: str,
    base_commit: str,
) -> bytes | None:
    """Export `base_commit` snapshot directly from a local Docker image (offline, zero git history)."""
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                docker_image,
                "git",
                "-C",
                docker_workdir,
                "archive",
                "--format=tar",
                base_commit,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def _force_remove_readonly(func, path: str, _exc: BaseException) -> None:
    """Windows-safe rmtree error handler for read-only .git object files."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    input_bytes: bytes | None = None,
    timeout: float = 180.0,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        input=input_bytes,
        stdin=None if input_bytes is not None else subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {stderr or stdout}")
    return proc


def normalize_git_url(git_repo: str) -> str:
    """Resolve `owner/repo` shorthand to GitHub HTTPS URL while preserving local paths and full URLs."""
    candidate = Path(git_repo)
    if candidate.exists():
        return str(candidate.resolve())
    if "://" in git_repo or git_repo.startswith("git@"):
        return git_repo
    if git_repo.count("/") == 1 and not git_repo.startswith("."):
        return f"https://github.com/{git_repo}.git"
    return git_repo


def ensure_cached_repo(
    git_repo: str,
    *,
    base_commit: str | None = None,
    repo_cache_dir: Path,
) -> Path:
    """
    Return a local Git repository containing `base_commit`.
    Local paths are used directly (zero copy); remote URLs are cloned once as bare mirrors.
    """
    local_candidate = Path(git_repo)
    if local_candidate.exists():
        return local_candidate.resolve()

    url = normalize_git_url(git_repo)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", git_repo.strip().removesuffix(".git"))
    mirror_dir = repo_cache_dir / f"{slug}.git"
    repo_cache_dir.mkdir(parents=True, exist_ok=True)

    if not mirror_dir.exists():
        if base_commit:
            # Fast shallow bare fetch of the exact base_commit (avoids downloading multi-GB history)
            _run_git(["init", "--bare", "-q", str(mirror_dir)], timeout=60.0)
            _run_git(["remote", "add", "origin", url], cwd=mirror_dir, timeout=30.0)
            shallow = _run_git(
                ["fetch", "--depth", "1", "origin", base_commit],
                cwd=mirror_dir,
                timeout=300.0,
                check=False,
            )
            if shallow.returncode != 0:
                shutil.rmtree(mirror_dir, onexc=_force_remove_readonly)
                _run_git(["clone", "--mirror", url, str(mirror_dir)], timeout=600.0)
        else:
            _run_git(["clone", "--mirror", url, str(mirror_dir)], timeout=600.0)

    if base_commit:
        check = _run_git(["cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=mirror_dir, check=False)
        if check.returncode != 0:
            _run_git(["fetch", "--depth", "1", "origin", base_commit], cwd=mirror_dir, timeout=300.0, check=False)
            check2 = _run_git(["cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=mirror_dir, check=False)
            if check2.returncode != 0:
                _run_git(["fetch", "--all", "--tags"], cwd=mirror_dir, timeout=300.0, check=False)
            _run_git(["cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=mirror_dir, check=True)

    return mirror_dir


def _win_long_path(path: Path) -> Path:
    """Prefix Windows absolute paths with `\\\\?\\` to bypass the 260-char MAX_PATH limit."""
    resolved = path.resolve()
    if sys.platform != "win32":
        return resolved
    raw = str(resolved)
    if raw.startswith("\\\\?\\"):
        return resolved
    return Path("\\\\?\\" + raw)


def _extract_tar_safely(archive_bytes: bytes, dest: Path) -> None:
    """Extract a git archive tarball with Windows long-path support and tolerance for OS-invalid fixtures."""
    target = _win_long_path(dest)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        try:
            tf.extractall(path=target, filter="data")
            return
        except OSError:
            pass
        # Fallback: extract member-by-member so one Windows-invalid filename cannot abort the repo
        for member in tf.getmembers():
            try:
                tf.extract(member, path=target, filter="data")
            except OSError:
                continue


def _init_clean_git_repo(workspace: Path) -> None:
    _run_git(["init", "-q"], cwd=workspace)
    _run_git(["config", "user.email", "eval@stratum.local"], cwd=workspace)
    _run_git(["config", "user.name", "stratum-eval"], cwd=workspace)
    _run_git(["config", "core.autocrlf", "false"], cwd=workspace)
    _run_git(["config", "core.longpaths", "true"], cwd=workspace)
    _run_git(["add", "-A"], cwd=workspace)
    _run_git(["commit", "-q", "--allow-empty", "-m", "base"], cwd=workspace)
    _run_git(["tag", "-f", "stratum_base"], cwd=workspace)


def apply_patch(workspace: Path, patch_text: str, *, reverse: bool = False) -> tuple[bool, str]:
    """Apply a unified diff to `workspace` via `git apply` (tolerant of Windows CRLF/LF differences)."""
    if not patch_text.strip():
        return True, ""
    payload = patch_text.encode("utf-8")
    rev = ["-R"] if reverse else []
    attempts = (
        ["apply", *rev, "--whitespace=nowarn", "-"],
        ["apply", *rev, "--ignore-whitespace", "--whitespace=nowarn", "-"],
        ["apply", *rev, "--3way", "--ignore-whitespace", "--whitespace=nowarn", "-"],
    )
    last_err = ""
    for args in attempts:
        proc = _run_git(args, cwd=workspace, input_bytes=payload, check=False)
        if proc.returncode == 0:
            return True, ""
        last_err = proc.stderr.decode("utf-8", errors="replace").strip()
    return False, last_err


def patch_touched_paths(patch_text: str) -> list[str]:
    """Extract unique workspace-relative paths referenced by a unified diff."""
    paths: list[str] = []
    seen: set[str] = set()
    for m in _DIFF_PATH_RE.finditer(patch_text):
        rel = m.group(1).strip()
        if rel and rel != "/dev/null" and rel not in seen:
            seen.add(rel)
            paths.append(rel)
    return paths


def apply_post_test_patch(
    workspace: Path,
    test_patch: str,
    *,
    reverse: bool = False,
) -> tuple[bool, str]:
    """
    Apply hidden evaluation tests AFTER the agent finishes (SWE-bench forward or FeatureBench reverse).
    Any agent edits to files touched by `test_patch` are reverted first so tests cannot be gamed.
    """
    if not test_patch.strip():
        return True, ""
    for rel in patch_touched_paths(test_patch):
        _run_git(["checkout", "HEAD", "--", rel], cwd=workspace, check=False)
        target = workspace / rel
        if target.exists():
            in_head = _run_git(["cat-file", "-e", f"HEAD:{rel}"], cwd=workspace, check=False)
            if in_head.returncode != 0:
                target.unlink(missing_ok=True)
    return apply_patch(workspace, test_patch, reverse=reverse)


def extract_model_patch(workspace: Path) -> str:
    """Capture the agent's full unified diff against HEAD (including new untracked files)."""
    return _extract_diff_against(workspace, "HEAD")


def extract_base_overlay_patch(workspace: Path) -> str:
    """Capture full diff against initial `stratum_base` (or HEAD) for container overlay execution."""
    if not (workspace / ".git").exists():
        return ""
    has_base = _run_git(["rev-parse", "--verify", "--quiet", "stratum_base"], cwd=workspace, check=False)
    ref = "stratum_base" if has_base.returncode == 0 else "HEAD"
    return _extract_diff_against(workspace, ref)


def _extract_diff_against(workspace: Path, ref: str) -> str:
    if not (workspace / ".git").exists():
        return ""
    # Mark untracked non-ignored files with intent-to-add so they appear in `git diff`
    untracked = _run_git(["ls-files", "--others", "--exclude-standard"], cwd=workspace, check=False)
    files = [
        line.strip()
        for line in untracked.stdout.decode("utf-8", errors="replace").splitlines()
        if line.strip() and not line.strip().startswith(".stratum/")
    ]
    if files:
        _run_git(["add", "-N", "--", *files], cwd=workspace, check=False)
    diff = _run_git(["diff", ref], cwd=workspace, check=False)
    return diff.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")


@contextmanager
def prepare_task_workspace(
    task: EvalTask,
    *,
    config_name: str = "eval",
    repo_cache_dir: Path | None = None,
    isolation_mode: IsolationMode = "archive",
    docker_image: str | None = None,
    docker_workdir: str = "/app",
) -> Iterator[Path]:
    """
    Create an isolated workspace for `task` and guarantee cleanup on exit.

    For Git/SWE-bench tasks:
    - `isolation_mode="archive"` (default): exports the exact `base_commit` tree via `git archive`
      (preferring the local task Docker image when it already contains `<docker_workdir>/.git`,
      falling back to cached GitHub mirror) and initializes a fresh single-commit repo so the
      agent physically cannot peek at future commits via `git log` / `git show`.
    - `isolation_mode="worktree"`: attaches a detached `git worktree` directly from the cached repo
      for instant checkout on trusted local benchmarks.
    """
    # Keep workspace root short to avoid Windows MAX_PATH issues on deep monorepos
    tmp_root = Path(tempfile.gettempdir()) / f"sw_{uuid.uuid4().hex[:8]}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    worktree_source: Path | None = None

    try:
        if task.git_repo and task.base_commit:
            effective_img = docker_image or task.docker_image
            archive_bytes: bytes | None = None
            if (
                isolation_mode == "archive"
                and effective_img
                and image_has_baked_repo(effective_img, docker_workdir)
            ):
                archive_bytes = _archive_from_docker_image(
                    effective_img, docker_workdir, task.base_commit
                )

            if archive_bytes is not None:
                _extract_tar_safely(archive_bytes, tmp_root)
                _init_clean_git_repo(tmp_root)
            else:
                cache_dir = repo_cache_dir or (Path.cwd() / ".stratum" / "eval_repos")
                source_repo = ensure_cached_repo(
                    task.git_repo,
                    base_commit=task.base_commit,
                    repo_cache_dir=cache_dir,
                )
                if isolation_mode == "worktree":
                    worktree_source = source_repo
                    # git worktree add requires a non-existent or empty directory
                    tmp_root.rmdir()
                    _run_git(
                        ["worktree", "add", "--detach", str(tmp_root), task.base_commit],
                        cwd=source_repo,
                    )
                else:
                    archive = _run_git(
                        ["archive", "--format=tar", task.base_commit],
                        cwd=source_repo,
                        timeout=180.0,
                    )
                    _extract_tar_safely(archive.stdout, tmp_root)
                    _init_clean_git_repo(tmp_root)

            if task.setup_patch:
                ok, err = apply_patch(tmp_root, task.setup_patch)
                if not ok:
                    raise RuntimeError(f"Failed to apply setup_patch for {task.id}: {err}")
                _run_git(["add", "-A"], cwd=tmp_root)
                _run_git(["commit", "-q", "--allow-empty", "-m", "apply setup_patch"], cwd=tmp_root)

            if task.test_patch and (task.test_patch_stage == "pre" or task.reverse_test_patch):
                ok, err = apply_patch(tmp_root, task.test_patch)
                if not ok and task.reverse_test_patch:
                    # In FeatureBench, setup_patch may already modify/delete the same test file;
                    # ensure the hidden grading test files are absent before the agent runs.
                    for rel in patch_touched_paths(task.test_patch):
                        (tmp_root / rel).unlink(missing_ok=True)
                    ok = True
                if not ok:
                    raise RuntimeError(f"Failed to apply pre-stage test_patch for {task.id}: {err}")
                _run_git(["add", "-A"], cwd=tmp_root)
                _run_git(["commit", "-q", "--allow-empty", "-m", "apply test_patch"], cwd=tmp_root)
        elif task.repo_path:
            shutil.copytree(task.repo_path, tmp_root, dirs_exist_ok=True)
            if not (tmp_root / ".git").exists():
                _init_clean_git_repo(tmp_root)
        else:
            task.materialize(tmp_root)

        yield tmp_root
    finally:
        if worktree_source is not None:
            _run_git(["worktree", "remove", "--force", str(tmp_root)], cwd=worktree_source, check=False)
            _run_git(["worktree", "prune"], cwd=worktree_source, check=False)
        if tmp_root.exists():
            shutil.rmtree(_win_long_path(tmp_root), onexc=_force_remove_readonly)


def verify_workspace(
    workspace: Path,
    command: str,
    *,
    docker_image: str | None = None,
    docker_workdir: str = "/testbed",
    timeout_sec: float = 120.0,
    overlay_patch: bool | None = None,
) -> tuple[bool, str]:
    """
    Run task verification command locally (via current venv pytest) or inside `docker_image`.
    When `docker_image` has a baked-in repo at `docker_workdir` (auto-detected unless
    `overlay_patch` is explicitly passed), overlays only the workspace diff onto the container's
    repo so pre-installed `node_modules`, git submodules, and build caches stay intact.
    Returns `(passed, combined_output_tail)`.
    """
    if docker_image:
        use_overlay = (
            overlay_patch
            if overlay_patch is not None
            else image_has_baked_repo(docker_image, docker_workdir)
        )
        if use_overlay:
            overlay_dir = (workspace / ".stratum").resolve()
            overlay_dir.mkdir(parents=True, exist_ok=True)
            patch_text = extract_base_overlay_patch(workspace)
            (overlay_dir / "_verify.patch").write_text(patch_text, encoding="utf-8", newline="\n")
            wrapped = (
                "if [ -s /tmp/.stratum_overlay/_verify.patch ]; then "
                "git apply --whitespace=nowarn /tmp/.stratum_overlay/_verify.patch || "
                "git apply --ignore-whitespace --whitespace=nowarn /tmp/.stratum_overlay/_verify.patch; "
                f"fi && ({command})"
            )
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{overlay_dir}:/tmp/.stratum_overlay:ro",
                "-w",
                docker_workdir,
                docker_image,
                "sh",
                "-c",
                wrapped,
            ]
        else:
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{workspace.resolve()}:{docker_workdir}:rw",
                "-w",
                docker_workdir,
                docker_image,
                "sh",
                "-c",
                command,
            ]
    else:
        parts = command.split()
        cmd = [sys.executable, "-m", "pytest", *parts[1:]] if parts and parts[0] == "pytest" else parts

    try:
        proc = subprocess.run(
            cmd,
            cwd=None if docker_image else str(workspace),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Verification timed out after {timeout_sec:.0f}s"
    except OSError as exc:
        return False, f"Verification failed to launch: {exc}"

    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, combined[-1200:]
