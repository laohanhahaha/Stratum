"""Security, integrity, path confinement, and secret-hygiene helpers for centralized resources."""

from __future__ import annotations

import fnmatch
import hashlib
import re
from pathlib import Path
from typing import Any

_SECRET_KEY_TOKENS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "private_key",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "client_secret",
    "authorization",
    "credentials",
)
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{16,}"),
)
_FORBIDDEN_PACKAGE_FILES: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_ed25519",
    "*credentials*.json",
    "*secret*",
)
# Keys allowed because they hold env-var NAMES or policy flags, never credential values.
_SAFE_METADATA_KEYS: frozenset[str] = frozenset({"auth_env", "required_env", "env_vars"})


def is_secret_key(key: str) -> bool:
    lowered = key.strip().lower().replace("-", "_")
    if lowered in _SAFE_METADATA_KEYS:
        return False
    if lowered == "token":
        return True
    return any(tok in lowered for tok in _SECRET_KEY_TOKENS)


def contains_secret_value(text: str) -> bool:
    return any(pat.search(text) for pat in _SECRET_VALUE_PATTERNS)


def assert_no_secrets(data: Any, *, context: str = "resource") -> None:
    """Recursively reject secret keys or literal credential values from persisted metadata."""
    if isinstance(data, dict):
        for raw_key, value in data.items():
            key = str(raw_key)
            if is_secret_key(key):
                if value not in (None, "", [], {}):
                    raise ValueError(
                        f"Refused to store potential credential field '{key}' in {context}. "
                        "Use host secret channels or 'auth_env' variable names only."
                    )
                continue
            if key.strip().lower() in _SAFE_METADATA_KEYS:
                if isinstance(value, (list, tuple)):
                    for item in value:
                        if isinstance(item, str) and contains_secret_value(item):
                            raise ValueError(f"Refused to store credential value in '{key}' of {context}.")
                continue
            assert_no_secrets(value, context=f"{context}.{key}")
    elif isinstance(data, (list, tuple)):
        for idx, item in enumerate(data):
            assert_no_secrets(item, context=f"{context}[{idx}]")
    elif isinstance(data, str) and contains_secret_value(data):
        raise ValueError(
            f"Detected credential-like secret value in {context}. Secrets must never be saved in manifests, lockfiles, or exports."
        )


def confine_path(root: Path, relative_target: str | Path) -> Path:
    """Resolve `relative_target` strictly inside `root`, rejecting traversal and symlinks."""
    resolved_root = root.resolve()
    raw = Path(relative_target)
    if raw.is_absolute() or raw.anchor:
        raise PermissionError(f"Absolute path '{relative_target}' is not allowed.")
    candidate = resolved_root / raw
    # Reject any symlink component along the relative chain before resolving.
    cur = resolved_root
    for part in raw.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise PermissionError(f"Path traversal '..' rejected: '{relative_target}'.")
        cur = cur / part
        if cur.is_symlink():
            raise PermissionError(f"Symlink component rejected inside package: '{relative_target}'.")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise PermissionError(f"Path '{relative_target}' escapes root '{resolved_root}'.") from exc
    return resolved


def validate_package_directory(directory: Path, *, allow_python_files: bool = False) -> None:
    """Verify directory boundary safety, absence of symlinks, secret files, and disallowed code."""
    root = directory.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Package directory does not exist: {directory}")
    if directory.is_symlink():
        raise PermissionError(f"Package root cannot be a symlink: {directory}")
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            raise PermissionError(f"Symlink not permitted inside package: {entry.relative_to(root).as_posix()}")
        rel = entry.relative_to(root)
        try:
            entry.resolve().relative_to(root)
        except ValueError as exc:
            raise PermissionError(f"Entry escapes package boundary: {rel.as_posix()}") from exc
        if entry.is_file():
            name_lower = entry.name.lower()
            for pat in _FORBIDDEN_PACKAGE_FILES:
                if fnmatch.fnmatch(name_lower, pat):
                    raise PermissionError(f"Sensitive/secret file forbidden in package: {rel.as_posix()}")
            if not allow_python_files and entry.suffix.lower() == ".py":
                raise PermissionError(f"Executable Python file forbidden in package: {rel.as_posix()}")


def compute_directory_sha256(directory: Path) -> str:
    """Compute a deterministic SHA-256 digest over all files in `directory` (symlinks rejected)."""
    root = directory.resolve()
    hasher = hashlib.sha256()
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            raise PermissionError(f"Symlink not permitted when hashing package: {entry}")
        if entry.is_file():
            rel = entry.relative_to(root).as_posix().encode("utf-8")
            hasher.update(rel)
            hasher.update(b"\0")
            hasher.update(entry.read_bytes())
            hasher.update(b"\0")
    return hasher.hexdigest()


def compute_file_sha256(path: Path) -> str:
    if path.is_symlink():
        raise PermissionError(f"Symlink not permitted when hashing file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()
