"""Tests for Milestone 3: Tree-sitter AST parsing, PageRank RepoMap, semantic tools, and post-edit diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from stratum.codeintel import (
    build_repo_map,
    parse_python_source,
    parse_source,
    supported_languages,
)
from stratum.tools import create_default_tools


def test_tree_sitter_ast_parser_extracts_symbols_and_refs() -> None:
    src = """
class TokenBudget:
    def __init__(self, limit: int) -> None:
        self.limit = limit

    def fits(self, count: int) -> bool:
        return count <= self.limit

def allocate(limit: int) -> TokenBudget:
    return TokenBudget(limit)
""".lstrip()

    res = parse_python_source(src, "budget.py")
    assert res.backend == "tree-sitter"
    qualnames = [d.qualname for d in res.definitions]
    assert qualnames == ["TokenBudget", "TokenBudget.__init__", "TokenBudget.fits", "allocate"]
    ref_names = {r.name for r in res.references}
    assert "TokenBudget" in ref_names


def test_pagerank_repomap_ranks_core_module_highest_and_respects_budget(tmp_path: Path) -> None:
    # Core module referenced by 4 callers
    (tmp_path / "core.py").write_text(
        "class Engine:\n    def run(self) -> int:\n        return 1\n\ndef helper() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    for i in range(4):
        (tmp_path / f"caller_{i}.py").write_text(
            f"from core import Engine, helper\n\ndef task_{i}() -> int:\n    return Engine().run() + helper()\n",
            encoding="utf-8",
        )
    # Isolated leaf module with no incoming references
    (tmp_path / "isolated_leaf.py").write_text(
        "def lonely() -> None:\n    pass\n",
        encoding="utf-8",
    )

    res = build_repo_map(tmp_path, max_tokens=1_000)
    assert res.files_indexed == 6
    assert res.estimated_tokens <= 1_000
    assert res.ranked_files[0].path == "core.py"
    assert res.ranked_files[0].score > res.ranked_files[-1].score

    # Tight budget must still strictly respect max_tokens
    tight = build_repo_map(tmp_path, max_tokens=80)
    assert tight.estimated_tokens <= 80

    # Personalization focus_files boosts isolated_leaf.py
    focused = build_repo_map(tmp_path, max_tokens=1_000, focus_files=["isolated_leaf.py"])
    leaf_default = next(f.score for f in res.ranked_files if f.path == "isolated_leaf.py")
    leaf_focused = next(f.score for f in focused.ranked_files if f.path == "isolated_leaf.py")
    assert leaf_focused > leaf_default


@pytest.mark.asyncio
async def test_semantic_tools_and_post_edit_diagnostics(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        "class PaymentService:\n    def charge(self, amount: int) -> int:\n        return amount\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "from service import PaymentService\n\ndef handle() -> int:\n    return PaymentService().charge(10)\n",
        encoding="utf-8",
    )

    tools = {t.name: t for t in create_default_tools(tmp_path, include_semantic=True, enable_diagnostics=True)}

    outline = await tools["symbol_outline"].execute({"path": "service.py"})
    assert not outline.is_error
    assert "class PaymentService" in outline.content[0].text
    assert "def charge" in outline.content[0].text

    refs = await tools["find_references"].execute({"symbol": "PaymentService"})
    assert not refs.is_error
    assert "service.py" in refs.content[0].text
    assert "api.py" in refs.content[0].text

    rmap = await tools["repo_map"].execute({"max_tokens": 600})
    assert not rmap.is_error
    assert "service.py" in rmap.content[0].text

    # Write a file with a syntax error -> post-edit diagnostics must attach <diagnostics>
    bad_write = await tools["write"].execute({"path": "broken.py", "content": "def broken(:\n    pass\n"})
    assert not bad_write.is_error
    assert "<diagnostics>" in bad_write.content[0].text
    assert "SYNTAX" in bad_write.content[0].text
    assert bad_write.details["diagnostics_count"] >= 1

    # Edit to introduce an unused import -> ruff diagnostics should report F401
    lint_edit = await tools["write"].execute({"path": "unused.py", "content": "import os\n\nx = 1\n"})
    assert "<diagnostics>" in lint_edit.content[0].text
    assert "F401" in lint_edit.content[0].text


def test_multilanguage_ast_parsers_ts_go_rust_java_cpp() -> None:
    langs = set(supported_languages())
    assert {"python", "typescript", "tsx", "javascript", "go", "rust", "java", "c", "cpp"}.issubset(langs)

    # TypeScript
    ts_res = parse_source(
        """
export interface RequestConfig { timeout: number }
export class HttpClient {
  send(cfg: RequestConfig): void {}
}
export const createClient = (cfg: RequestConfig) => new HttpClient();
""".lstrip(),
        "src/client.ts",
    )
    assert ts_res is not None and ts_res.backend == "tree-sitter" and ts_res.language == "typescript"
    assert [d.qualname for d in ts_res.definitions] == [
        "RequestConfig",
        "HttpClient",
        "HttpClient.send",
        "createClient",
    ]

    # Go
    go_res = parse_source(
        """
package srv
type Router struct { port int }
func (r *Router) Serve() error { return nil }
func NewRouter() *Router { return &Router{} }
""".lstrip(),
        "pkg/router.go",
    )
    assert go_res is not None and go_res.language == "go"
    assert [d.qualname for d in go_res.definitions] == ["Router", "Router.Serve", "NewRouter"]
    assert go_res.definitions[0].kind == "struct"
    assert go_res.definitions[1].kind == "method"

    # Rust
    rs_res = parse_source(
        """
pub struct Cache {}
pub trait Store { fn get(&self); }
impl Cache { pub fn put(&mut self) {} }
pub fn init_cache() -> Cache { Cache {} }
""".lstrip(),
        "src/cache.rs",
    )
    assert rs_res is not None and rs_res.language == "rust"
    assert [d.qualname for d in rs_res.definitions] == [
        "Cache",
        "Store",
        "Store.get",
        "Cache.put",
        "init_cache",
    ]

    # Java
    java_res = parse_source(
        """
public interface Service { void execute(); }
public class OrderService { public void placeOrder() {} }
""".lstrip(),
        "OrderService.java",
    )
    assert java_res is not None and java_res.language == "java"
    assert [d.qualname for d in java_res.definitions] == [
        "Service",
        "Service.execute",
        "OrderService",
        "OrderService.placeOrder",
    ]

    # C++
    cpp_res = parse_source(
        """
class Worker { public: int step(); };
int Worker::step() { return 1; }
int main() { Worker w; return w.step(); }
""".lstrip(),
        "src/worker.cpp",
    )
    assert cpp_res is not None and cpp_res.language == "cpp"
    assert [d.qualname for d in cpp_res.definitions] == ["Worker", "Worker.step", "main"]


@pytest.mark.asyncio
async def test_polyglot_repomap_and_multilanguage_post_edit_diagnostics(tmp_path: Path) -> None:
    # TypeScript core module referenced by 3 callers
    (tmp_path / "types.ts").write_text(
        "export interface SessionState { id: string }\nexport class SessionStore { load(): void {} }\n",
        encoding="utf-8",
    )
    for i in range(3):
        (tmp_path / f"view_{i}.tsx").write_text(
            f"import {{ SessionStore, SessionState }} from './types';\nexport const View{i} = (s: SessionState) => new SessionStore().load();\n",
            encoding="utf-8",
        )
    # Go module
    (tmp_path / "server.go").write_text(
        "package main\ntype Gateway struct{}\nfunc (g *Gateway) Listen() {}\n",
        encoding="utf-8",
    )

    rmap = build_repo_map(tmp_path, max_tokens=1_200)
    assert rmap.files_indexed == 5
    assert rmap.ranked_files[0].path == "types.ts"
    assert "SessionStore" in rmap.text
    assert "server.go" in rmap.text

    tools = {t.name: t for t in create_default_tools(tmp_path, include_semantic=True, enable_diagnostics=True)}

    refs = await tools["find_references"].execute({"symbol": "SessionStore"})
    assert not refs.is_error
    assert "types.ts" in refs.content[0].text
    assert "view_0.tsx" in refs.content[0].text

    outline = await tools["symbol_outline"].execute({"path": "server.go"})
    assert not outline.is_error
    assert "Gateway" in outline.content[0].text
    assert "Listen" in outline.content[0].text

    # Writing a syntactically broken TypeScript file triggers zero-latency Tree-sitter diagnostics
    bad_ts = await tools["write"].execute({"path": "broken.ts", "content": "export function broken( {\n  return 1;\n}\n"})
    assert not bad_ts.is_error
    assert "<diagnostics>" in bad_ts.content[0].text
    assert "SYNTAX" in bad_ts.content[0].text
    assert "tree-sitter-typescript" in bad_ts.content[0].text

    # Writing a syntactically broken Go file triggers Tree-sitter Go diagnostics
    bad_go = await tools["write"].execute({"path": "broken.go", "content": "package main\nfunc broken( {\n}\n"})
    assert not bad_go.is_error
    assert "<diagnostics>" in bad_go.content[0].text
    assert "tree-sitter-go" in bad_go.content[0].text


@pytest.mark.asyncio
async def test_diff_scoped_diagnostics_ignores_legacy_lint_but_catches_new_errors(tmp_path: Path) -> None:
    legacy = (
        "import os\n"  # pre-existing F401 unused import on line 1
        "import sys\n\n"  # pre-existing F401 on line 2
        + "\n".join(f"CONST_{i} = {i}" for i in range(12))
        + "\n\ndef compute(x: int) -> int:\n    return x + 1\n"
    )
    (tmp_path / "legacy.py").write_text(legacy, encoding="utf-8")
    tools = {t.name: t for t in create_default_tools(tmp_path, include_semantic=True, enable_diagnostics=True)}

    # Clean edit far from legacy unused imports -> zero noisy diagnostics
    clean_edit = await tools["edit"].execute(
        {"path": "legacy.py", "old_text": "    return x + 1", "new_text": "    return x + 2"}
    )
    assert not clean_edit.is_error
    assert clean_edit.details["diagnostics_count"] == 0
    assert "<diagnostics>" not in clean_edit.content[0].text

    # Edit introducing a new undefined name on the edited line -> caught immediately
    bad_edit = await tools["edit"].execute(
        {"path": "legacy.py", "old_text": "    return x + 2", "new_text": "    return missing_var + 2"}
    )
    assert not bad_edit.is_error
    assert bad_edit.details["diagnostics_count"] >= 1
    assert "F821" in bad_edit.content[0].text
    assert "F401" not in bad_edit.content[0].text


def test_large_repo_keyword_prioritized_repomap_and_ast_cache(tmp_path: Path) -> None:
    # 15 alphabetically earlier unrelated modules
    for i in range(15):
        (tmp_path / f"aaa_noise_{i:02d}.py").write_text(
            f"def noise_{i}() -> int:\n    return {i}\n",
            encoding="utf-8",
        )
    # Target module deep in alphabetically late directory (would be missed by naive max_files=5)
    target_dir = tmp_path / "zzz_polys" / "matrices"
    target_dir.mkdir(parents=True)
    (target_dir / "domainmatrix.py").write_text(
        "class DomainMatrix:\n    def nullspace(self) -> list[int]:\n        return []\n",
        encoding="utf-8",
    )

    rmap = build_repo_map(
        tmp_path,
        max_tokens=800,
        max_files=5,
        query_hints=["Implement DomainMatrix nullspace in zzz_polys/matrices"],
    )
    assert rmap.files_indexed == 5
    assert rmap.ranked_files[0].path == "zzz_polys/matrices/domainmatrix.py"
    assert "DomainMatrix" in rmap.text

    # Re-indexing unchanged files hits the mtime/size AST parse cache
    from stratum.codeintel import repo_map as rm_mod

    cache_before = len(rm_mod._PARSE_CACHE)
    rmap2 = build_repo_map(
        tmp_path,
        max_tokens=800,
        max_files=5,
        query_hints=["Implement DomainMatrix nullspace in zzz_polys/matrices"],
    )
    assert rmap2.text == rmap.text
    assert len(rm_mod._PARSE_CACHE) == cache_before
