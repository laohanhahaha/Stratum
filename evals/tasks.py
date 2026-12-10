"""Self-contained multi-file Python bug-fix evaluation tasks + JSON/JSONL/SWE-bench task loader."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

TestPatchStage = Literal["pre", "post"]


@dataclass(frozen=True, slots=True)
class EvalTask:
    id: str
    title: str
    prompt: str
    files: dict[str, str] = field(default_factory=dict)
    verify_command: str = "pytest -q"
    # Optional reference patch used only in `--simulate` dry-run verification mode
    reference_edits: tuple[tuple[str, str, str], ...] = ()
    # Optional external repo path for user-supplied OSS tasks
    repo_path: str | None = None
    # Optional Git / SWE-bench task fields (checked out via cached bare repo + archive/worktree)
    git_repo: str | None = None
    base_commit: str | None = None
    # Optional patch applied BEFORE the agent runs (e.g. FeatureBench feature-masking patch)
    setup_patch: str | None = None
    test_patch: str | None = None
    test_patch_stage: TestPatchStage = "post"
    # When True (FeatureBench), `test_patch` deletes tests before the agent runs and is applied
    # in reverse (`git apply -R`) after the agent finishes to restore hidden grading tests.
    reverse_test_patch: bool = False
    gold_patch: str | None = None
    docker_image: str | None = None
    fail_to_pass: tuple[str, ...] = field(default_factory=tuple)
    pass_to_pass: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)

    def materialize(self, workspace: Path) -> None:
        workspace.mkdir(parents=True, exist_ok=True)
        for rel_path, content in self.files.items():
            dest = workspace / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")


BUILTIN_TASKS: tuple[EvalTask, ...] = (
    EvalTask(
        id="pricing_discount_order",
        title="Fix coupon discount applied after tax instead of before tax",
        prompt=(
            "Tests in tests/test_checkout.py are failing. Discounts should be applied to the subtotal "
            "before tax is calculated, and total must never be negative. Find and fix the bug."
        ),
        files={
            "shop/__init__.py": "",
            "shop/models.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class LineItem:\n"
                "    sku: str\n"
                "    unit_price: float\n"
                "    qty: int\n\n"
                "    def subtotal(self) -> float:\n"
                "        return self.unit_price * self.qty\n"
            ),
            "shop/tax.py": (
                "def compute_tax(amount: float, rate: float) -> float:\n"
                "    return round(max(0.0, amount) * rate, 2)\n"
            ),
            "shop/checkout.py": (
                "from shop.models import LineItem\n"
                "from shop.tax import compute_tax\n\n"
                "def calculate_total(items: list[LineItem], *, discount: float = 0.0, tax_rate: float = 0.1) -> float:\n"
                "    subtotal = sum(i.subtotal() for i in items)\n"
                "    tax = compute_tax(subtotal, tax_rate)\n"
                "    return round(subtotal + tax - discount, 2)\n"
            ),
            "tests/test_checkout.py": (
                "from shop.checkout import calculate_total\n"
                "from shop.models import LineItem\n\n"
                "def test_discount_before_tax() -> None:\n"
                "    items = [LineItem('book', 100.0, 1)]\n"
                "    assert calculate_total(items, discount=20.0, tax_rate=0.1) == 88.0\n\n"
                "def test_discount_exceeds_subtotal_clamped_to_zero() -> None:\n"
                "    items = [LineItem('pen', 5.0, 1)]\n"
                "    assert calculate_total(items, discount=20.0, tax_rate=0.1) == 0.0\n"
            ),
        },
        reference_edits=(
            (
                "shop/checkout.py",
                "    subtotal = sum(i.subtotal() for i in items)\n"
                "    tax = compute_tax(subtotal, tax_rate)\n"
                "    return round(subtotal + tax - discount, 2)",
                "    subtotal = sum(i.subtotal() for i in items)\n"
                "    discounted = max(0.0, subtotal - discount)\n"
                "    tax = compute_tax(discounted, tax_rate)\n"
                "    return round(discounted + tax, 2)",
            ),
        ),
        tags=("multi-file", "logic-bug"),
    ),
    EvalTask(
        id="lru_eviction_order",
        title="Fix LRU cache not refreshing recency on get()",
        prompt=(
            "tests/test_cache.py fails because reading a key via get() does not mark it as recently used "
            "before capacity eviction. Fix the cache implementation."
        ),
        files={
            "cachelib/__init__.py": "",
            "cachelib/lru.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        self.capacity = capacity\n"
                "        self._data: OrderedDict[str, int] = OrderedDict()\n\n"
                "    def get(self, key: str) -> int | None:\n"
                "        if key not in self._data:\n"
                "            return None\n"
                "        return self._data[key]\n\n"
                "    def put(self, key: str, value: int) -> None:\n"
                "        if key in self._data:\n"
                "            self._data.move_to_end(key)\n"
                "        self._data[key] = value\n"
                "        while len(self._data) > self.capacity:\n"
                "            self._data.popitem(last=False)\n"
            ),
            "cachelib/service.py": (
                "from cachelib.lru import LRUCache\n\n"
                "def warm_cache(pairs: list[tuple[str, int]], capacity: int) -> LRUCache:\n"
                "    c = LRUCache(capacity)\n"
                "    for k, v in pairs:\n"
                "        c.put(k, v)\n"
                "    return c\n"
            ),
            "tests/test_cache.py": (
                "from cachelib.service import warm_cache\n\n"
                "def test_get_refreshes_recency() -> None:\n"
                "    c = warm_cache([('a', 1), ('b', 2)], capacity=2)\n"
                "    assert c.get('a') == 1\n"
                "    c.put('c', 3)\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 1\n"
                "    assert c.get('c') == 3\n"
            ),
        },
        reference_edits=(
            (
                "cachelib/lru.py",
                "    def get(self, key: str) -> int | None:\n"
                "        if key not in self._data:\n"
                "            return None\n"
                "        return self._data[key]",
                "    def get(self, key: str) -> int | None:\n"
                "        if key not in self._data:\n"
                "            return None\n"
                "        self._data.move_to_end(key)\n"
                "        return self._data[key]",
            ),
        ),
        tags=("data-structure", "state-bug"),
    ),
    EvalTask(
        id="config_deep_merge_mutation",
        title="Fix deep_merge mutating caller's base config dictionary",
        prompt=(
            "tests/test_config.py is failing because merge_configs mutates nested dictionaries in the "
            "default base config. Fix deep_merge so input dicts are never mutated."
        ),
        files={
            "cfg/__init__.py": "",
            "cfg/merge.py": (
                "from typing import Any\n\n"
                "def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
                "    result = dict(base)\n"
                "    for k, v in override.items():\n"
                "        if k in result and isinstance(result[k], dict) and isinstance(v, dict):\n"
                "            result[k].update(v)\n"
                "        else:\n"
                "            result[k] = v\n"
                "    return result\n"
            ),
            "cfg/loader.py": (
                "from typing import Any\n"
                "from cfg.merge import deep_merge\n\n"
                "DEFAULTS: dict[str, Any] = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\n\n"
                "def load_config(overrides: dict[str, Any]) -> dict[str, Any]:\n"
                "    return deep_merge(DEFAULTS, overrides)\n"
            ),
            "tests/test_config.py": (
                "from cfg.loader import DEFAULTS, load_config\n\n"
                "def test_merge_does_not_mutate_defaults() -> None:\n"
                "    cfg1 = load_config({'db': {'port': 6432}})\n"
                "    cfg2 = load_config({})\n"
                "    assert cfg1['db']['port'] == 6432\n"
                "    assert cfg2['db']['port'] == 5432\n"
                "    assert DEFAULTS['db']['port'] == 5432\n"
            ),
        },
        reference_edits=(
            (
                "cfg/merge.py",
                "from typing import Any\n\n"
                "def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
                "    result = dict(base)\n"
                "    for k, v in override.items():\n"
                "        if k in result and isinstance(result[k], dict) and isinstance(v, dict):\n"
                "            result[k].update(v)\n"
                "        else:\n"
                "            result[k] = v\n"
                "    return result",
                "import copy\n"
                "from typing import Any\n\n"
                "def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
                "    result = copy.deepcopy(base)\n"
                "    for k, v in override.items():\n"
                "        if k in result and isinstance(result[k], dict) and isinstance(v, dict):\n"
                "            result[k] = deep_merge(result[k], v)\n"
                "        else:\n"
                "            result[k] = copy.deepcopy(v)\n"
                "    return result",
            ),
        ),
        tags=("mutation-bug", "recursion"),
    ),
    EvalTask(
        id="dag_cycle_detection",
        title="Fix topological sort failing to raise ValueError on cyclic graphs",
        prompt=(
            "tests/test_dag.py fails: topo_sort silently returns a partial node list when the graph "
            "contains a cycle instead of raising ValueError. Fix topo_sort."
        ),
        files={
            "graph/__init__.py": "",
            "graph/dag.py": (
                "from collections import deque\n\n"
                "def topo_sort(edges: dict[str, list[str]]) -> list[str]:\n"
                "    indegree: dict[str, int] = {u: 0 for u in edges}\n"
                "    for u, nbrs in edges.items():\n"
                "        for v in nbrs:\n"
                "            indegree.setdefault(v, 0)\n"
                "            indegree[v] += 1\n"
                "    q = deque(sorted(u for u, d in indegree.items() if d == 0))\n"
                "    order: list[str] = []\n"
                "    while q:\n"
                "        u = q.popleft()\n"
                "        order.append(u)\n"
                "        for v in edges.get(u, []):\n"
                "            indegree[v] -= 1\n"
                "            if indegree[v] == 0:\n"
                "                q.append(v)\n"
                "    return order\n"
            ),
            "tests/test_dag.py": (
                "import pytest\n"
                "from graph.dag import topo_sort\n\n"
                "def test_valid_dag() -> None:\n"
                "    order = topo_sort({'a': ['b'], 'b': ['c'], 'c': []})\n"
                "    assert order == ['a', 'b', 'c']\n\n"
                "def test_cycle_raises() -> None:\n"
                "    with pytest.raises(ValueError, match='cycle'):\n"
                "        topo_sort({'a': ['b'], 'b': ['a']})\n"
            ),
        },
        reference_edits=(
            (
                "graph/dag.py",
                "    return order",
                "    if len(order) != len(indegree):\n"
                "        raise ValueError('Graph contains a cycle')\n"
                "    return order",
            ),
        ),
        tags=("graph", "validation"),
    ),
)


def _parse_string_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return tuple(str(x) for x in parsed if str(x).strip())
            except json.JSONDecodeError:
                pass
        return (stripped,)
    if isinstance(raw, (list, tuple)):
        return tuple(str(x) for x in raw if str(x).strip())
    return ()


def _infer_swebench_verify_command(fail_to_pass: tuple[str, ...]) -> str:
    if not fail_to_pass:
        return "pytest -q"
    # Pytest-style node ids (e.g. tests/test_foo.py::test_bar[param]) can be passed directly
    if all("::" in t or t.endswith(".py") for t in fail_to_pass):
        targets = " ".join(shlex.quote(t) for t in fail_to_pass[:20])
        return f"pytest -q {targets}"
    return "pytest -q"


def _regex_escape_js(text: str) -> str:
    return re.sub(r"([.*+?^${}()|\[\]\\/])", r"\\\1", text)


def _go_test_packages_from_patch(test_patch: str | None) -> list[str]:
    """Extract unique Go package directories containing modified `*_test.go` files."""
    if not test_patch:
        return []
    pkgs: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"^\+\+\+ b/(.+_test\.go)$", test_patch, flags=re.MULTILINE):
        rel = match.group(1).strip()
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        pkg = f"./{parent}" if parent else "."
        if pkg not in seen:
            seen.add(pkg)
            pkgs.append(pkg)
    return pkgs


def _js_test_files_from_patch(test_patch: str | None) -> list[str]:
    if not test_patch:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"^\+\+\+ b/(.+\.(?:test|spec)\.[jt]sx?|.+[-_]test\.[jt]sx?|.+Test\.[jt]sx?)$",
        test_patch,
        flags=re.MULTILINE,
    ):
        rel = match.group(1).strip()
        if rel and rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def _js_test_files_from_f2p(fail_to_pass: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in fail_to_pass:
        head = raw.split(" | ")[0].split("::")[0].strip()
        if head.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")) and head not in seen:
            seen.add(head)
            out.append(head)
    return out


def _extract_test_cmd(item: dict[str, Any], fail_to_pass: tuple[str, ...]) -> str:
    explicit = item.get("verify_command")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    test_cmds = item.get("test_cmds")
    if isinstance(test_cmds, str) and test_cmds.strip():
        return test_cmds.strip()
    if isinstance(test_cmds, list):
        cleaned = [str(c).strip() for c in test_cmds if str(c).strip()]
        if cleaned:
            return " && ".join(cleaned)

    lang = str(item.get("repo_language") or item.get("language") or "").strip().lower()
    repo = str(item.get("repo") or "").strip().lower()
    raw_test_patch = str(item.get("test_patch") or "")
    selected_files = _parse_string_list(item.get("selected_test_files_to_run"))

    # Python: prefer exact fail_to_pass pytest node IDs when present (avoids unrelated optional-dep tests)
    py_prefix = "PYTHONPATH=/app/lib " if repo == "ansible/ansible" else ""
    if (
        lang in ("", "py", "python")
        and fail_to_pass
        and all(".py::" in t for t in fail_to_pass)
    ):
        return f"{py_prefix}pytest -q " + " ".join(shlex.quote(t) for t in fail_to_pass[:20])
    if selected_files and all(f.endswith(".py") for f in selected_files):
        return f"{py_prefix}pytest -q " + " ".join(shlex.quote(f) for f in selected_files[:12])

    if lang in ("go", "golang"):
        pkgs = _go_test_packages_from_patch(raw_test_patch) or ["./..."]
        pkg_arg = " ".join(pkgs[:8])
        # Extract unique top-level Go test function names (strip subtest `/...` suffixes)
        top_tests: list[str] = []
        seen_tests: set[str] = set()
        for raw_t in fail_to_pass[:24]:
            base = raw_t.split("::")[-1].split("/")[0].strip()
            if base and base not in seen_tests:
                seen_tests.add(base)
                top_tests.append(base)
        if top_tests:
            pattern = "|".join(re.escape(t) for t in top_tests)
            return f"go test -v -run '^({pattern})$' {pkg_arg}"
        return f"go test -v {pkg_arg}"

    if lang in ("js", "javascript", "ts", "typescript"):
        js_files = [
            f
            for f in selected_files
            if f.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"))
        ]
        if "nodebb" in repo:
            # Group fail_to_pass by spec file; NodeBB requires redis-server + databasemock.js
            by_file: dict[str, list[str]] = {}
            for raw_f2p in fail_to_pass[:20]:
                if " | " in raw_f2p:
                    parts = [p.strip() for p in raw_f2p.split(" | ")]
                    if parts[0].endswith(".js"):
                        by_file.setdefault(parts[0], []).append(parts[-1])
            if by_file:
                runs: list[str] = []
                for spec_file, titles in by_file.items():
                    if "socket.io" in spec_file and titles:
                        grep_pat = "|".join(_regex_escape_js(s) for s in titles)
                        runs.append(
                            f"npx mocha --exit --grep {shlex.quote(grep_pat)} test/mocks/databasemock.js {spec_file}"
                        )
                    else:
                        runs.append(f"npx mocha --exit test/mocks/databasemock.js {spec_file}")
                return "redis-server --daemonize yes && " + " && ".join(runs)
            specs = [f for f in js_files if "/mocks/" not in f] or js_files
            if specs:
                return "redis-server --daemonize yes && npx mocha --exit test/mocks/databasemock.js " + " ".join(specs[:8])
            return "redis-server --daemonize yes && npx mocha --exit"
        if "element-web" in repo:
            target_specs = _js_test_files_from_f2p(fail_to_pass) or _js_test_files_from_patch(raw_test_patch) or js_files
            if target_specs:
                return "npx jest --runInBand " + " ".join(shlex.quote(f) for f in target_specs[:8])
            return "npx jest --runInBand"
        if "protonmail/webclients" in repo:
            patch_specs = _js_test_files_from_patch(raw_test_patch)
            target_specs = patch_specs or js_files
            # Monorepo: applications/<app>/... runs jest from applications/<app>
            app_prefixes = [f.split("/", 2)[:2] for f in target_specs if f.startswith("applications/")]
            if app_prefixes:
                app_dir = "/".join(app_prefixes[0])
                rel_specs = [
                    f[len(app_dir) + 1 :] for f in target_specs if f.startswith(app_dir + "/")
                ]
                if rel_specs:
                    return f"cd {app_dir} && npx jest --runInBand " + " ".join(shlex.quote(f) for f in rel_specs[:8])
            if target_specs:
                return "npx jest --runInBand " + " ".join(shlex.quote(f) for f in target_specs[:8])
            return "npx jest --runInBand"
        if js_files:
            return "npm test -- " + " ".join(js_files[:8])
        return "npm test"

    return _infer_swebench_verify_command(fail_to_pass)


def task_from_dict(item: dict[str, Any]) -> EvalTask:
    """Parse native stratum EvalTask dicts or SWE-bench / Pro / FeatureBench / Live / SWE-EVO rows."""
    if "instance_id" in item and "problem_statement" in item:
        instance_id = str(item["instance_id"])
        repo = str(item.get("repo", ""))
        fail_to_pass = _parse_string_list(item.get("FAIL_TO_PASS") or item.get("fail_to_pass"))
        pass_to_pass = _parse_string_list(item.get("PASS_TO_PASS") or item.get("pass_to_pass"))
        problem = str(item["problem_statement"]).strip()

        sections = [f"Repository: {repo}", f"Issue ({instance_id}):\n\n{problem}"]
        # SWE-bench Pro provides explicit requirements and interface contracts
        requirements = str(item.get("requirements") or "").strip()
        if requirements:
            sections.append(f"Requirements:\n{requirements}")
        interface = str(item.get("interface") or "").strip()
        if interface:
            sections.append(f"Expected Interface:\n{interface}")
        sections.append(
            "Investigate the codebase, implement a minimal fix/feature satisfying all requirements, "
            "and verify with tests."
        )

        prompt = str(item.get("prompt") or "\n\n".join(sections))
        verify_cmd = _extract_test_cmd(item, fail_to_pass)
        stage_raw = str(item.get("test_patch_stage", "post"))
        stage: TestPatchStage = "pre" if stage_raw == "pre" else "post"

        docker_img_raw = item.get("docker_image") or item.get("image_name") or item.get("image")
        docker_image = str(docker_img_raw).strip() if docker_img_raw else None

        raw_tags = list(item.get("tags", ()))
        if not raw_tags:
            raw_tags.append(str(item.get("benchmark") or "swebench"))
            if repo:
                raw_tags.append(repo.replace("/", "_"))
            lang = str(item.get("repo_language") or item.get("language") or "").strip().lower()
            if lang:
                raw_tags.append(lang)

        # Detect FeatureBench mask-and-restore protocol (test_patch deletes grading test file)
        bench_name = str(item.get("benchmark") or "").lower()
        raw_test_patch = str(item["test_patch"]) if item.get("test_patch") else None
        raw_patch = str(item["patch"]) if item.get("patch") else None
        is_featurebench = bool(
            item.get("reverse_test_patch")
            or bench_name.startswith("featurebench")
            or (raw_test_patch is not None and "deleted file mode" in raw_test_patch and "+++ /dev/null" in raw_test_patch)
        )

        return EvalTask(
            id=instance_id,
            title=str(item.get("title") or f"{repo} ({instance_id})"),
            prompt=prompt,
            files=dict(item.get("files", {})),
            verify_command=verify_cmd,
            repo_path=item.get("repo_path"),
            git_repo=str(item.get("git_repo") or repo) or None,
            base_commit=str(item["base_commit"]) if item.get("base_commit") else None,
            setup_patch=(
                str(item["setup_patch"])
                if item.get("setup_patch")
                else (raw_patch if is_featurebench else None)
            ),
            test_patch=raw_test_patch,
            test_patch_stage=stage,
            reverse_test_patch=is_featurebench,
            gold_patch=(
                None
                if is_featurebench
                else (raw_patch or (str(item["gold_patch"]) if item.get("gold_patch") else None))
            ),
            docker_image=docker_image,
            fail_to_pass=fail_to_pass,
            pass_to_pass=pass_to_pass,
            tags=tuple(raw_tags),
        )

    stage_raw = str(item.get("test_patch_stage", "post"))
    stage = "pre" if stage_raw == "pre" else "post"
    ref_edits_raw = item.get("reference_edits", ())
    ref_edits = tuple(
        (str(e[0]), str(e[1]), str(e[2]))
        for e in ref_edits_raw
        if isinstance(e, (list, tuple)) and len(e) == 3
    )
    return EvalTask(
        id=str(item["id"]),
        title=str(item.get("title", item["id"])),
        prompt=str(item["prompt"]),
        files=dict(item.get("files", {})),
        verify_command=str(item.get("verify_command", "pytest -q")),
        reference_edits=ref_edits,
        repo_path=item.get("repo_path"),
        git_repo=item.get("git_repo"),
        base_commit=item.get("base_commit"),
        test_patch=item.get("test_patch"),
        test_patch_stage=stage,
        gold_patch=item.get("gold_patch"),
        docker_image=item.get("docker_image"),
        fail_to_pass=_parse_string_list(item.get("fail_to_pass")),
        pass_to_pass=_parse_string_list(item.get("pass_to_pass")),
        tags=tuple(item.get("tags", ())),
    )


def load_tasks(custom_file: Path | None = None) -> list[EvalTask]:
    """Load built-in tasks, or custom JSON array / JSONL (including SWE-bench format) task files."""
    if custom_file is None:
        return list(BUILTIN_TASKS)
    raw_text = custom_file.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if custom_file.suffix.lower() == ".jsonl" or not raw_text.startswith("["):
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        items = parsed if isinstance(parsed, list) else [parsed]
    return [task_from_dict(item) for item in items if isinstance(item, dict)]
