"""Tests for L1 LocalRestrictedSandbox and L2 DockerSandbox backends."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from stratum.policy import (
    DockerSandbox,
    LocalRestrictedSandbox,
    SandboxConfig,
    create_sandbox,
    sanitize_environment,
)
from stratum.policy import sandbox as sandbox_mod
from stratum.tools import BashTool


def test_sanitize_environment_strips_secrets_and_confines_tmp(tmp_path: Path) -> None:
    fake_env = {
        "PATH": "/usr/bin",
        "OPENAI_API_KEY": "sk-secret-openai",
        "DEEPSEEK_API_KEY": "sk-secret-deepseek",
        "AWS_SECRET_ACCESS_KEY": "aws-super-secret",
        "MY_CUSTOM_TOKEN": "tok-123",
        "DB_PASSWORD": "pw",
        "UNRELATED_VAR": "should-be-dropped-by-allowlist",
        "LANG": "en_US.UTF-8",
    }
    clean = sanitize_environment(tmp_path, config=SandboxConfig(mode="local"), source_env=fake_env)

    assert "OPENAI_API_KEY" not in clean
    assert "DEEPSEEK_API_KEY" not in clean
    assert "AWS_SECRET_ACCESS_KEY" not in clean
    assert "MY_CUSTOM_TOKEN" not in clean
    assert "DB_PASSWORD" not in clean
    assert "UNRELATED_VAR" not in clean
    assert clean["LANG"] == "en_US.UTF-8"

    expected_tmp = str((tmp_path / ".stratum" / "tmp").resolve())
    assert clean["TEMP"] == expected_tmp
    assert clean["TMP"] == expected_tmp
    assert clean["TMPDIR"] == expected_tmp


@pytest.mark.asyncio
async def test_bash_tool_local_sandbox_blocks_secret_env_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak-me")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-never-leak-ds")

    tool = BashTool(tmp_path, sandbox=LocalRestrictedSandbox(tmp_path))
    py = f'"{sys.executable}"'
    res = await tool.execute(
        {
            "command": (
                f'{py} -c "import os; print(os.environ.get(\'OPENAI_API_KEY\', \'MISSING\'), '
                f'os.environ.get(\'DEEPSEEK_API_KEY\', \'MISSING\'))"'
            )
        }
    )

    assert not res.is_error
    text = res.content[0].text
    assert "sk-never-leak-me" not in text
    assert "sk-never-leak-ds" not in text
    assert "MISSING MISSING" in text
    assert res.details["sandbox"] == "local"
    assert res.details["isolated"] is False


@pytest.mark.asyncio
async def test_local_sandbox_honors_cancel_event(tmp_path: Path) -> None:
    sandbox = LocalRestrictedSandbox(tmp_path)
    cancel = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.sleep(0.25)
        cancel.set()

    t0 = time.monotonic()
    py = f'"{sys.executable}"'
    cancel_task = asyncio.create_task(_trigger_cancel())
    res = await sandbox.execute(f'{py} -c "import time; time.sleep(30)"', timeout=20.0, cancel_event=cancel)
    await cancel_task
    elapsed = time.monotonic() - t0

    assert res.cancelled is True
    assert res.timed_out is False
    assert elapsed < 5.0


def test_docker_sandbox_args_enforce_workspace_isolation_and_hardening(tmp_path: Path) -> None:
    cfg = SandboxConfig(
        mode="docker",
        docker_image="python:3.12-slim",
        allow_network=False,
        memory_limit="256m",
        cpu_limit="0.5",
        pids_limit=64,
        readonly_rootfs=True,
    )
    sbx = DockerSandbox(tmp_path, cfg)
    args = sbx.build_docker_args("pytest -q", container_name="stratum_sbx_test1")

    assert args[:4] == ["docker", "run", "--rm", "-i"]
    assert "--network=none" in args
    assert "--cap-drop=ALL" in args
    assert "--security-opt=no-new-privileges:true" in args
    assert "--read-only" in args
    assert "--memory=256m" in args
    assert "--cpus=0.5" in args
    assert "--pids-limit=64" in args
    assert f"{tmp_path.resolve()}:/workspace:rw" in args
    assert args[-3:] == ["sh", "-c", "pytest -q"]


def test_docker_sandbox_overlay_patch_mode_preserves_container_workdir(tmp_path: Path) -> None:
    cfg = SandboxConfig(
        mode="docker",
        docker_image="ghcr.io/scaleapi/swe-bench_pro-v2:demo",
        allow_network=False,
        readonly_rootfs=False,
        mount_dir="/app",
        overlay_patch_mode=True,
    )
    sbx = DockerSandbox(tmp_path, cfg)
    args = sbx.build_docker_args("go test ./scanner", container_name="stratum_sbx_overlay")

    assert f"{tmp_path.resolve()}:/app:rw" not in args
    assert f"{(tmp_path / '.stratum').resolve()}:/tmp/.stratum_overlay:ro" in args
    assert args[args.index("-w") + 1] == "/app"
    assert args[-3:-1] == ["sh", "-c"]
    assert "_overlay.patch" in args[-1]
    assert "(go test ./scanner)" in args[-1]


def test_create_sandbox_fail_closed_for_docker_and_explicit_fallback_for_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox_mod, "is_docker_available", lambda: False)

    with pytest.raises(RuntimeError, match="Docker sandbox mode requested"):
        create_sandbox(tmp_path, SandboxConfig(mode="docker"))

    auto_sbx = create_sandbox(tmp_path, SandboxConfig(mode="auto"))
    assert auto_sbx.name == "local"
    assert auto_sbx.isolated is False

    monkeypatch.setattr(sandbox_mod, "is_docker_available", lambda: True)
    docker_sbx = create_sandbox(tmp_path, SandboxConfig(mode="auto"))
    assert docker_sbx.name == "docker"
    assert docker_sbx.isolated is True
