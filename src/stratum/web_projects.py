"""Project admission for the loopback UI. A socket stays bound to one root."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from pathlib import Path

from stratum.web_workspace import WorkspaceError


def scope_for(root: Path) -> str:
    return hashlib.sha256(str(root).encode()).hexdigest()[:16]


def check_directory(path: Path) -> None:
    try:
        if path.resolve(strict=True) != path or not path.is_dir():
            raise WorkspaceError("文件夹已移动或指向其他位置。请重新选择。")
        with os.scandir(path):
            pass
    except (OSError, RuntimeError) as exc:
        raise WorkspaceError("项目文件夹不存在或无法访问。请重新选择。") from exc


def directory(root: Path, folder: str) -> Path:
    if (
        not isinstance(folder, str)
        or Path(folder).anchor
        or any(
            part.startswith(".") or ":" in part or part.endswith((" ", "."))
            for part in Path(folder).parts
        )
    ):
        raise ValueError("Invalid path")
    path = root / folder
    if path.resolve() != path or not path.is_dir():
        raise ValueError("Invalid directory")
    return path


# Tk needs its own main thread. Run it in an isolated interpreter so it can't
# import Python modules from the project or block the WS event loop.
_PICKER = """
import sys
import tkinter as tk
from tkinter import filedialog
window = tk.Tk()
window.withdraw()
window.attributes('-topmost', True)
try:
    path = filedialog.askdirectory(parent=window, title='Stratum · 选择受信任的项目文件夹',
                                   initialdir=sys.argv[1], mustexist=True)
    if path:
        sys.stdout.buffer.write(path.encode('utf-8'))
finally:
    window.destroy()
"""


async def pick_directory(root: Path) -> Path | None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _PICKER,
        str(root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=180)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise WorkspaceError("无法打开系统选择器。请使用子目录或通过 --workspace 添加项目。")
    return Path(output.decode("utf8")).resolve(strict=True) if output else None


class Projects:
    def __init__(self, root: Path, extra: tuple[Path, ...] = ()):
        self.default = root.resolve(strict=True)
        self.roots: dict[str, Path] = {}
        self.picker = asyncio.Lock()
        for path in (self.default, *extra):
            self.add(path.resolve(strict=True))

    def add(self, path: Path) -> str:
        check_directory(path)
        scope = scope_for(path)
        self.roots[scope] = path
        return scope

    def items(self) -> list[dict[str, str]]:
        return [
            dict(scope=scope, path=str(path), name=path.name or str(path))
            for scope, path in self.roots.items()
        ]

    def lookup(self, scope: str) -> Path:
        path = self.roots.get(scope) if scope else self.default
        if path is None:
            raise WorkspaceError("该项目未在当前服务中打开。请重新选择。")
        check_directory(path)
        return path

    async def choose(self, root: Path, folder: str | None) -> str | None:
        if folder is None:
            if self.picker.locked():
                raise WorkspaceError("已有文件夹选择窗口打开。")
            async with self.picker:
                try:
                    path = await pick_directory(root)
                except TimeoutError as exc:
                    raise WorkspaceError("选择超时。请重试。") from exc
            if path is None:
                return None
        else:
            try:
                path = directory(root, folder)
            except (ValueError, OSError) as exc:
                raise WorkspaceError("请选择当前项目中的有效子目录。") from exc
        return self.add(path)
