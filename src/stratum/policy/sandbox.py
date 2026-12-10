"""Pluggable execution sandboxes for BashTool: process-hardened local sandbox and Docker OS container sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import os
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

SandboxMode = Literal["local", "docker", "auto"]

DEFAULT_ALLOWED_ENV_VARS: tuple[str, ...] = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TZ",
    "SHELL",
    "VIRTUAL_ENV",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
)

DEFAULT_SECRET_ENV_PATTERNS: tuple[str, ...] = (
    "*_KEY",
    "*_TOKEN",
    "*_SECRET",
    "*PASSWORD*",
    "*CREDENTIAL*",
    "AWS_*",
    "OPENAI_*",
    "ANTHROPIC_*",
    "DEEPSEEK_*",
    "GEMINI_*",
    "GOOGLE_API_*",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "AZURE_*",
)


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    mode: SandboxMode = "local"
    docker_image: str = "python:3.12-slim"
    allow_network: bool = False
    memory_limit: str = "512m"
    cpu_limit: str = "1.0"
    pids_limit: int = 128
    readonly_rootfs: bool = True
    mount_dir: str = "/workspace"
    overlay_patch_mode: bool = False
    sanitize_env: bool = True
    allowed_env_vars: tuple[str, ...] = DEFAULT_ALLOWED_ENV_VARS
    secret_env_patterns: tuple[str, ...] = DEFAULT_SECRET_ENV_PATTERNS


@dataclass(frozen=True, slots=True)
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False
    backend: str = "local"
    isolated: bool = False


class SandboxBackend(Protocol):
    """Protocol implemented by local and container command execution sandboxes."""

    name: str
    isolated: bool

    async def execute(
        self,
        command: str,
        *,
        timeout: float = 30.0,
        cancel_event: asyncio.Event | None = None,
    ) -> SandboxExecResult: ...


def sanitize_environment(
    cwd: Path,
    *,
    config: SandboxConfig,
    source_env: dict[str, str] | None = None,
    prepend_venv_bin: bool = True,
) -> dict[str, str]:
    """
    Build a minimal, secret-free environment for child shell processes.
    - Strips host API keys/tokens matching `secret_env_patterns`
    - Keeps only safe runtime variables from `allowed_env_vars`
    - Redirects TEMP/TMP/TMPDIR into `<cwd>/.stratum/tmp`
    """
    raw = dict(os.environ) if source_env is None else dict(source_env)
    allowed_upper = {k.upper() for k in config.allowed_env_vars}

    def _is_secret(key: str) -> bool:
        upper = key.upper()
        return any(fnmatch.fnmatch(upper, pat.upper()) for pat in config.secret_env_patterns)

    if config.sanitize_env:
        env: dict[str, str] = {}
        for k, v in raw.items():
            if _is_secret(k):
                continue
            if k.upper() in allowed_upper:
                env[k] = v
    else:
        env = {k: v for k, v in raw.items() if not _is_secret(k)}

    # Keep temporary files confined inside the workspace
    tmp_dir = (cwd / ".stratum" / "tmp").resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    env.setdefault("PYTHONIOENCODING", "utf-8")

    if prepend_venv_bin:
        bin_dir = str(Path(sys.executable).parent)
        path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
        existing_path = env.get(path_key, "")
        if bin_dir not in existing_path.split(os.pathsep):
            env[path_key] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir

    return env


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Terminate the spawned shell and any descendant processes cleanly on Windows and POSIX."""
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(proc.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=5.0)
        except Exception:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()


async def _communicate_with_controls(
    proc: asyncio.subprocess.Process,
    *,
    timeout: float,
    cancel_event: asyncio.Event | None,
    on_abort: object | None = None,
) -> tuple[bytes, bytes, bool, bool]:
    """Wait for process completion while honoring both wall-clock timeout and shared cancel_event."""
    comm_task: asyncio.Task[tuple[bytes, bytes]] = asyncio.create_task(proc.communicate())
    cancel_task: asyncio.Task[bool] | None = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )

    wait_set: set[asyncio.Task[object]] = {comm_task}
    if cancel_task is not None:
        wait_set.add(cancel_task)

    timed_out = False
    cancelled = False
    try:
        done, _ = await asyncio.wait(wait_set, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            timed_out = True
        elif cancel_task is not None and cancel_task in done and comm_task not in done:
            cancelled = True

        if timed_out or cancelled:
            await _kill_process_tree(proc)
            if callable(on_abort):
                res = on_abort()
                if asyncio.iscoroutine(res):
                    await res
            try:
                stdout_b, stderr_b = await asyncio.wait_for(comm_task, timeout=3.0)
            except Exception:
                comm_task.cancel()
                stdout_b, stderr_b = b"", b""
            return stdout_b, stderr_b, timed_out, cancelled

        stdout_b, stderr_b = await comm_task
        return stdout_b, stderr_b, False, False
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()


class LocalRestrictedSandbox:
    """
    L1 Zero-dependency process sandbox:
    - Secret-stripped environment allowlist
    - Workspace-confined TEMP/TMP directory
    - Whole process-tree termination on timeout or shared cancel_event
    """

    name = "local"
    isolated = False

    def __init__(self, cwd: Path, config: SandboxConfig | None = None) -> None:
        self.cwd = cwd.resolve()
        self.config = config or SandboxConfig(mode="local")

    async def execute(
        self,
        command: str,
        *,
        timeout: float = 30.0,
        cancel_event: asyncio.Event | None = None,
    ) -> SandboxExecResult:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxExecResult(
                exit_code=-1,
                stdout="",
                stderr="Command cancelled before start.",
                cancelled=True,
                backend=self.name,
                isolated=self.isolated,
            )

        env = sanitize_environment(self.cwd, config=self.config, prepend_venv_bin=True)
        spawn_kwargs: dict[str, object] = {}
        if sys.platform != "win32":
            spawn_kwargs["start_new_session"] = True

        proc = await asyncio.create_subprocess_shell(
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.cwd),
            env=env,
            **spawn_kwargs,  # type: ignore[arg-type]
        )

        stdout_b, stderr_b, timed_out, cancelled = await _communicate_with_controls(
            proc,
            timeout=timeout,
            cancel_event=cancel_event,
        )
        return SandboxExecResult(
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            cancelled=cancelled,
            backend=self.name,
            isolated=self.isolated,
        )


class DockerSandbox:
    """
    L2 OS-level container sandbox:
    - Mounts ONLY the workspace at `/workspace` (host filesystem outside cwd is physically invisible)
    - Disables networking by default (`--network=none`)
    - Drops all Linux capabilities (`--cap-drop=ALL --security-opt=no-new-privileges:true`)
    - Enforces memory, CPU, PID limits, and read-only rootfs with bounded `/tmp` tmpfs
    """

    name = "docker"
    isolated = True

    def __init__(self, cwd: Path, config: SandboxConfig | None = None) -> None:
        self.cwd = cwd.resolve()
        self.config = config or SandboxConfig(mode="docker")

    def _export_overlay_patch(self) -> Path:
        """Write current workspace diff (against stratum_base or HEAD) to .stratum/_overlay.patch."""
        overlay_dir = self.cwd / ".stratum"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        patch_file = overlay_dir / "_overlay.patch"
        if not (self.cwd / ".git").exists():
            patch_file.write_bytes(b"")
            return patch_file

        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(self.cwd),
            capture_output=True,
            check=False,
        )
        new_files = [
            line.strip()
            for line in untracked.stdout.decode("utf-8", errors="replace").splitlines()
            if line.strip() and not line.strip().startswith(".stratum/")
        ]
        if new_files:
            subprocess.run(
                ["git", "add", "-N", "--", *new_files],
                cwd=str(self.cwd),
                capture_output=True,
                check=False,
            )

        base_ref = "HEAD"
        has_base = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "stratum_base"],
            cwd=str(self.cwd),
            capture_output=True,
            check=False,
        )
        if has_base.returncode == 0:
            base_ref = "stratum_base"

        diff = subprocess.run(
            ["git", "diff", base_ref],
            cwd=str(self.cwd),
            capture_output=True,
            check=False,
        )
        patch_text = diff.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        patch_file.write_text(patch_text, encoding="utf-8", newline="\n")
        return patch_file

    def build_docker_args(self, command: str, *, container_name: str) -> list[str]:
        cfg = self.config
        args = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--init",
            "--name",
            container_name,
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            f"--memory={cfg.memory_limit}",
            f"--cpus={cfg.cpu_limit}",
            f"--pids-limit={cfg.pids_limit}",
        ]
        if not cfg.allow_network:
            args.append("--network=none")
        if cfg.readonly_rootfs:
            args.extend(["--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m"])
        if cfg.overlay_patch_mode:
            overlay_dir = (self.cwd / ".stratum").resolve()
            overlay_dir.mkdir(parents=True, exist_ok=True)
            args.extend(
                [
                    "-v",
                    f"{overlay_dir}:/tmp/.stratum_overlay:ro",
                    "-w",
                    cfg.mount_dir,
                ]
            )
            effective_cmd = (
                "if [ -s /tmp/.stratum_overlay/_overlay.patch ]; then "
                "git apply --whitespace=nowarn /tmp/.stratum_overlay/_overlay.patch || "
                "git apply --ignore-whitespace --whitespace=nowarn /tmp/.stratum_overlay/_overlay.patch; "
                f"fi && ({command})"
            )
        else:
            args.extend(
                [
                    "-v",
                    f"{self.cwd}:{cfg.mount_dir}:rw",
                    "-w",
                    cfg.mount_dir,
                ]
            )
            effective_cmd = command
        if cfg.readonly_rootfs:
            args.extend(["-e", "HOME=/tmp", "-e", "TMPDIR=/tmp"])
        args.extend(
            [
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                cfg.docker_image,
                "sh",
                "-c",
                effective_cmd,
            ]
        )
        return args

    async def _force_remove_container(self, container_name: str) -> None:
        try:
            rm = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(rm.wait(), timeout=5.0)
        except Exception:
            pass

    async def execute(
        self,
        command: str,
        *,
        timeout: float = 30.0,
        cancel_event: asyncio.Event | None = None,
    ) -> SandboxExecResult:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxExecResult(
                exit_code=-1,
                stdout="",
                stderr="Command cancelled before container start.",
                cancelled=True,
                backend=self.name,
                isolated=self.isolated,
            )

        if self.config.overlay_patch_mode:
            self._export_overlay_patch()

        cid = f"stratum_sbx_{uuid.uuid4().hex[:10]}"
        docker_args = self.build_docker_args(command, container_name=cid)
        proc = await asyncio.create_subprocess_exec(
            *docker_args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout_b, stderr_b, timed_out, cancelled = await _communicate_with_controls(
            proc,
            timeout=timeout,
            cancel_event=cancel_event,
            on_abort=lambda: self._force_remove_container(cid),
        )
        return SandboxExecResult(
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            cancelled=cancelled,
            backend=self.name,
            isolated=self.isolated,
        )


def is_docker_available(*, timeout: float = 2.0) -> bool:
    """Return True if the `docker` CLI is installed and the daemon responds to `docker info`."""
    if shutil.which("docker") is None:
        return False
    try:
        completed = subprocess.run(
            ["docker", "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return completed.returncode == 0
    except Exception:
        return False


def create_sandbox(cwd: str | Path, config: SandboxConfig | None = None) -> SandboxBackend:
    """
    Create a sandbox backend according to `config.mode`:
    - 'local': LocalRestrictedSandbox (zero-dependency env sanitization + process-tree kill)
    - 'docker': Fail-closed DockerSandbox (raises RuntimeError if Docker daemon is unavailable)
    - 'auto': DockerSandbox when Docker daemon is running, else falls back explicitly to LocalRestrictedSandbox
    """
    cfg = config or SandboxConfig()
    root = Path(cwd).resolve()
    if cfg.mode == "local":
        return LocalRestrictedSandbox(root, cfg)
    if cfg.mode == "docker":
        if not is_docker_available():
            raise RuntimeError(
                "Docker sandbox mode requested, but Docker CLI/daemon is unavailable. "
                "Start Docker or switch sandbox mode to 'local' or 'auto'."
            )
        return DockerSandbox(root, cfg)
    # mode == "auto"
    if is_docker_available():
        return DockerSandbox(root, cfg)
    return LocalRestrictedSandbox(root, cfg)
