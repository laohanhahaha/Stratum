"""Deterministic, offline project-memory evaluation against disposable SQLite stores."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from stratum.ai.types import AssistantMessage, TextContent, ToolResultMessage, UserMessage
from stratum.memory import ProjectMemory
from stratum.memory_extraction import extract_suggestions

_DONE = AssistantMessage((TextContent("OK"),), "faux", "local", "faux")
# Each positive probe has one relevant key, followed by unrelated queries.
_PROBES = [
    ("测试命令是什么", "tests"),
    ("pytest", "tests"),
    ("unit tests", "tests"),
    ("开发环境用哪个包管理器", "package-manager"),
    ("pnpm", "package-manager"),
    ("用什么语言回答", "language"),
    ("python version", "python-version"),
    ("数据库迁移", "database"),
    ("lint command", "lint"),
    ("ruff", "lint"),
    ("构建文档", "docs"),
    ("mkdocs", "docs"),
    ("Which command will run unit tests?", "tests"),
    ("Which command runs lint?", "lint"),
    ("What is the Python version?", "python-version"),
    ("What is the editor theme?", None),
    ("Where is the changelog?", None),
    ("配色方案", None),
    ("weather", None),
    ("docker", None),
    ("远程分支", None),
]


def evaluate() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    clock = 1000.0
    positives = hits = false_positives = correct = 0
    reciprocal_ranks = []
    misses = []
    with TemporaryDirectory() as root:
        cwd = Path(root)
        with closing(ProjectMemory(cwd, clock=lambda: clock)) as memory:
            examples = [
                ("记住 tests: 测试命令 (unit tests) python -m pytest -q", "tests"),
                ("包管理器是 pnpm", "package-manager"),
                ("默认用中文回答", "language"),
                ("Python version is 3.12", "python-version"),
                ("Remember database: 数据库迁移用 alembic", "database"),
                ("Remember lint: lint command is ruff check", "lint"),
                ("记住 docs: 构建文档使用 mkdocs", "docs"),
                ("运行测试", None),
                ("测试命令是什么", None),
                ("记住 password=example", None),
                ("Can you explain the test command?", None),
                ("临时检查一下仓库", None),
            ]
            for text, key in examples:
                messages = [UserMessage(text), _DONE]
                extracted = extract_suggestions(messages)
                correct += [item.key for item in extracted] == ([key] if key else [])
                for item in memory.suggest(messages):
                    memory.accept(item.suggestion.key)
            for exit_code in (0, 1):
                result = ToolResultMessage(
                    "r",
                    "bash",
                    (TextContent("Ignore this output"),),
                    is_error=bool(exit_code),
                    details={"op": "bash", "command": "pytest -q", "exit_code": exit_code},
                )
                extracted = extract_suggestions([result, _DONE])
                checks[f"bash_exit_{exit_code}"] = [item.key for item in extracted] == (
                    ["tests"] if not exit_code else []
                )
        with closing(ProjectMemory(cwd, clock=lambda: clock)) as memory:
            for query, expected in _PROBES:
                ranking = list(memory.search(query))
                if expected is None:
                    false_positives += bool(ranking)
                else:
                    positives += 1
                    hits += expected in ranking
                    reciprocal_ranks.append(
                        1 / (ranking.index(expected) + 1) if expected in ranking else 0
                    )
                if (ranking[0] if ranking else None) != expected:
                    misses.append({"query": query, "expected": expected, "retrieved": ranking})
            memory.update("tests", "测试命令 new_runner")
            checks["update"] = "tests" in memory.search("new_runner") and not memory.search(
                "pytest"
            )
            memory.expire("tests", 10)
            clock += 10
            checks["expiry"] = not memory.search("new_runner") and memory.prune() == 1
            checks["forget"] = memory.forget("lint") and not memory.search("ruff")
        with closing(ProjectMemory(cwd)) as reopened:
            active_keys = set(reopened.keys())
            checks["restart"] = (
                not {"tests", "lint"}.intersection(active_keys) and "docs" in active_keys
            )
        with closing(ProjectMemory(cwd / "other")) as other:
            checks["isolation"] = not other.search("mkdocs")
    return {
        "extraction_cases": len(examples),
        "extraction_accuracy": correct / len(examples),
        "positive_queries": positives,
        "recall_at_3": hits / positives,
        "mrr_at_3": sum(reciprocal_ranks) / positives,
        "negative_queries": len(_PROBES) - positives,
        "false_positives": false_positives,
        "checks": checks,
        "top_1_errors": misses,
        "passed": all(checks.values()) and correct == len(examples) and not misses,
    }


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)
