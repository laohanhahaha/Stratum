"""Zero-dependency SemVer parsing and version constraint evaluation for Stratum resources."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)(?:\.(?P<minor>0|[1-9]\d*)(?:\.(?P<patch>0|[1-9]\d*))?)?"
    r"(?:-(?P<pre>[0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_CLAUSE_RE = re.compile(r"^(?P<op>==|!=|>=|<=|>|<|\^|~|=)?\s*(?P<ver>[^\s,]+)$")


@dataclass(frozen=True, slots=True)
class SemVer:
    major: int
    minor: int = 0
    patch: int = 0
    prerelease: tuple[int | str, ...] = ()

    def _sort_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
        # Release versions sort higher than prerelease versions with the same major.minor.patch.
        pre_key = tuple((0, part) if isinstance(part, int) else (1, part) for part in self.prerelease)
        return (self.major, self.minor, self.patch, 0 if self.prerelease else 1, pre_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() >= other._sort_key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return f"{base}-{'.'.join(str(p) for p in self.prerelease)}"
        return base


def parse_semver(raw: str) -> SemVer:
    """Parse a SemVer string (supporting shorthand like '1' or '1.2' for constraints)."""
    cleaned = raw.strip()
    match = _SEMVER_RE.fullmatch(cleaned)
    if match is None:
        raise ValueError(f"Invalid semantic version: {raw!r}")
    major = int(match.group("major"))
    minor = int(match.group("minor")) if match.group("minor") is not None else 0
    patch = int(match.group("patch")) if match.group("patch") is not None else 0
    pre_raw = match.group("pre")
    prerelease: tuple[int | str, ...] = ()
    if pre_raw:
        parts: list[int | str] = []
        for token in pre_raw.split("."):
            if not token:
                raise ValueError(f"Invalid prerelease in semantic version: {raw!r}")
            parts.append(int(token) if token.isdigit() else token)
        prerelease = tuple(parts)
    return SemVer(major=major, minor=minor, patch=patch, prerelease=prerelease)


def _eval_clause(ver: SemVer, clause: str) -> bool:
    stripped = clause.strip()
    if not stripped or stripped == "*":
        return True
    match = _CLAUSE_RE.fullmatch(stripped)
    if match is None:
        raise ValueError(f"Invalid version constraint clause: {clause!r}")
    op = match.group("op") or "=="
    target_raw = match.group("ver")
    if target_raw == "*":
        return True
    target = parse_semver(target_raw)
    if op in ("==", "="):
        return ver == target
    if op == "!=":
        return ver != target
    if op == ">=":
        return ver >= target
    if op == "<=":
        return ver <= target
    if op == ">":
        return ver > target
    if op == "<":
        return ver < target
    if op == "^":
        if target.major > 0:
            upper = SemVer(target.major + 1, 0, 0)
        elif target.minor > 0:
            upper = SemVer(0, target.minor + 1, 0)
        else:
            upper = SemVer(0, 0, target.patch + 1)
        return target <= ver < upper
    if op == "~":
        upper = SemVer(target.major, target.minor + 1, 0)
        return target <= ver < upper
    raise ValueError(f"Unsupported version operator: {op!r}")


def validate_constraint(constraint: str | None) -> None:
    """Validate syntax of a comma-separated version constraint string."""
    if constraint is None or not constraint.strip() or constraint.strip() == "*":
        return
    probe = SemVer(0, 0, 0)
    for clause in constraint.split(","):
        if clause.strip():
            _eval_clause(probe, clause)


def satisfies(version: str | SemVer | None, constraint: str | None) -> bool:
    """Return True when `version` satisfies all comma-separated clauses in `constraint`."""
    if constraint is None or not constraint.strip() or constraint.strip() == "*":
        return True
    if version is None:
        return False
    parsed = version if isinstance(version, SemVer) else parse_semver(version)
    return all(_eval_clause(parsed, clause) for clause in constraint.split(",") if clause.strip())


def satisfies_all(version: str | SemVer | None, constraints: Sequence[str | None]) -> bool:
    """Return True when `version` satisfies every constraint in `constraints`."""
    return all(satisfies(version, c) for c in constraints)
