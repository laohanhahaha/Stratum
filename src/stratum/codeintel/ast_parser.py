"""Multi-language Tree-sitter AST symbol definition, reference, and syntax-error extractor.

Supports Python (with stdlib AST fallback), TypeScript, TSX, JavaScript/JSX, Go, Rust, Java,
C, and C++ through a unified extension-dispatched parser registry.
"""

from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

SymbolKind = Literal["class", "function", "method", "interface", "struct", "trait", "enum", "type"]

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_LANGUAGE.keys())

_GRAMMAR_LOADERS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "javascript": ("tree_sitter_javascript", "language"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "java": ("tree_sitter_java", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
}

_PARSER_CACHE: dict[str, Any] = {}


@dataclass(frozen=True, slots=True)
class SymbolDef:
    name: str
    qualname: str
    kind: SymbolKind
    path: str
    start_line: int
    end_line: int
    signature: str


@dataclass(frozen=True, slots=True)
class SymbolRef:
    name: str
    path: str
    line: int


@dataclass(frozen=True, slots=True)
class FileParseResult:
    path: str
    definitions: tuple[SymbolDef, ...]
    references: tuple[SymbolRef, ...]
    backend: Literal["tree-sitter", "stdlib-ast"]
    language: str = "python"


def detect_language(path: str | Path) -> str | None:
    """Detect normalized language identifier from file extension."""
    suffix = Path(path).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix)


def _get_tree_sitter_parser(language: str) -> Any | None:
    if language in _PARSER_CACHE:
        return _PARSER_CACHE[language]
    loader_info = _GRAMMAR_LOADERS.get(language)
    if loader_info is None:
        _PARSER_CACHE[language] = None
        return None
    mod_name, attr_name = loader_info
    try:
        from tree_sitter import Language, Parser

        mod = importlib.import_module(mod_name)
        lang_fn = getattr(mod, attr_name)
        parser = Parser(Language(lang_fn()))
        _PARSER_CACHE[language] = parser
        return parser
    except Exception:
        _PARSER_CACHE[language] = None
        return None


def supported_languages() -> tuple[str, ...]:
    """Return all languages with an active parser in the current environment."""
    available: list[str] = []
    for lang in _GRAMMAR_LOADERS:
        if lang == "python" or _get_tree_sitter_parser(lang) is not None:
            available.append(lang)
    return tuple(available)


def _extract_signature(source_lines: list[str], start_line: int) -> str:
    if 1 <= start_line <= len(source_lines):
        line = source_lines[start_line - 1].strip()
        if len(line) > 140:
            return line[:137] + "..."
        return line
    return ""


def _node_text(raw_bytes: bytes, node: Any) -> str:
    return raw_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_c_declarator_name(node: Any, raw_bytes: bytes) -> tuple[str, Any] | None:
    """Recursively unwrap C/C++ declarators (`pointer_declarator`, `function_declarator`, etc.)."""
    cur = node
    depth = 0
    while cur is not None and depth < 12:
        depth += 1
        ntype = cur.type
        if ntype in ("identifier", "field_identifier", "destructor_name", "operator_name"):
            return _node_text(raw_bytes, cur), cur
        if ntype == "qualified_identifier":
            # e.g. Engine::run -> capture full qualified name and terminal identifier
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                return _node_text(raw_bytes, cur), name_node
            return _node_text(raw_bytes, cur), cur
        inner = cur.child_by_field_name("declarator")
        if inner is not None:
            cur = inner
            continue
        break
    return None


def _extract_go_receiver_type(method_node: Any, raw_bytes: bytes) -> str | None:
    receiver = method_node.child_by_field_name("receiver")
    if receiver is None:
        return None
    # Walk inside receiver parameter_list to find the first type_identifier
    stack = [receiver]
    while stack:
        cur = stack.pop()
        if cur.type == "type_identifier":
            return _node_text(raw_bytes, cur)
        stack.extend(reversed(cur.children))
    return None


# Identifier node types treated as potential cross-file symbol references
_REF_NODE_TYPES: frozenset[str] = frozenset(
    {
        "identifier",
        "type_identifier",
        "property_identifier",
        "field_identifier",
        "shorthand_property_identifier",
    }
)


def _parse_with_tree_sitter(source: str, rel_path: str, language: str) -> FileParseResult | None:
    parser = _get_tree_sitter_parser(language)
    if parser is None:
        return None

    raw_bytes = source.encode("utf-8")
    tree = parser.parse(raw_bytes)
    source_lines = source.splitlines()

    defs: list[SymbolDef] = []
    refs: list[SymbolRef] = []
    def_name_nodes: set[tuple[int, int]] = set()

    def _add_def(
        *,
        name: str,
        name_node: Any | None,
        kind: SymbolKind,
        node: Any,
        scope_stack: list[str],
        explicit_qualname: str | None = None,
    ) -> None:
        if not name:
            return
        if name_node is not None:
            def_name_nodes.add((name_node.start_byte, name_node.end_byte))
        qualname = explicit_qualname or ".".join([*scope_stack, name])
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        defs.append(
            SymbolDef(
                name=name,
                qualname=qualname,
                kind=kind,
                path=rel_path,
                start_line=start_line,
                end_line=end_line,
                signature=_extract_signature(source_lines, start_line),
            )
        )

    def _walk(node: Any, scope_stack: list[str]) -> None:
        ntype = node.type

        # --- Python ---
        if language == "python":
            if ntype == "class_definition":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    cname = _node_text(raw_bytes, name_node)
                    _add_def(name=cname, name_node=name_node, kind="class", node=node, scope_stack=scope_stack)
                    scope_stack.append(cname)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype == "function_definition":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    fname = _node_text(raw_bytes, name_node)
                    kind: SymbolKind = "method" if scope_stack else "function"
                    _add_def(name=fname, name_node=name_node, kind=kind, node=node, scope_stack=scope_stack)

        # --- TypeScript / TSX / JavaScript ---
        elif language in ("typescript", "tsx", "javascript"):
            if ntype in ("class_declaration", "abstract_class_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    cname = _node_text(raw_bytes, name_node)
                    _add_def(name=cname, name_node=name_node, kind="class", node=node, scope_stack=scope_stack)
                    scope_stack.append(cname)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype == "interface_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    iname = _node_text(raw_bytes, name_node)
                    _add_def(name=iname, name_node=name_node, kind="interface", node=node, scope_stack=scope_stack)
            elif ntype == "type_alias_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    tname = _node_text(raw_bytes, name_node)
                    _add_def(name=tname, name_node=name_node, kind="type", node=node, scope_stack=scope_stack)
            elif ntype == "enum_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    ename = _node_text(raw_bytes, name_node)
                    _add_def(name=ename, name_node=name_node, kind="enum", node=node, scope_stack=scope_stack)
            elif ntype in ("function_declaration", "generator_function_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    fname = _node_text(raw_bytes, name_node)
                    _add_def(name=fname, name_node=name_node, kind="function", node=node, scope_stack=scope_stack)
            elif ntype == "method_definition":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    mname = _node_text(raw_bytes, name_node)
                    _add_def(name=mname, name_node=name_node, kind="method", node=node, scope_stack=scope_stack)
            elif ntype == "variable_declarator" and not scope_stack:
                name_node = node.child_by_field_name("name")
                val_node = node.child_by_field_name("value")
                if (
                    name_node is not None
                    and name_node.type == "identifier"
                    and val_node is not None
                    and val_node.type in ("arrow_function", "function_expression", "function")
                ):
                    fname = _node_text(raw_bytes, name_node)
                    _add_def(name=fname, name_node=name_node, kind="function", node=node, scope_stack=scope_stack)

        # --- Go ---
        elif language == "go":
            if ntype == "type_spec":
                name_node = node.child_by_field_name("name")
                type_node = node.child_by_field_name("type")
                if name_node is not None:
                    tname = _node_text(raw_bytes, name_node)
                    tkind: SymbolKind = "type"
                    if type_node is not None:
                        if type_node.type == "struct_type":
                            tkind = "struct"
                        elif type_node.type == "interface_type":
                            tkind = "interface"
                    _add_def(name=tname, name_node=name_node, kind=tkind, node=node, scope_stack=scope_stack)
            elif ntype == "function_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    fname = _node_text(raw_bytes, name_node)
                    _add_def(name=fname, name_node=name_node, kind="function", node=node, scope_stack=scope_stack)
            elif ntype == "method_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    mname = _node_text(raw_bytes, name_node)
                    recv = _extract_go_receiver_type(node, raw_bytes)
                    qual = f"{recv}.{mname}" if recv else mname
                    _add_def(
                        name=mname,
                        name_node=name_node,
                        kind="method",
                        node=node,
                        scope_stack=scope_stack,
                        explicit_qualname=qual,
                    )

        # --- Rust ---
        elif language == "rust":
            if ntype == "struct_item":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    sname = _node_text(raw_bytes, name_node)
                    _add_def(name=sname, name_node=name_node, kind="struct", node=node, scope_stack=scope_stack)
            elif ntype == "enum_item":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    ename = _node_text(raw_bytes, name_node)
                    _add_def(name=ename, name_node=name_node, kind="enum", node=node, scope_stack=scope_stack)
            elif ntype == "trait_item":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    tname = _node_text(raw_bytes, name_node)
                    _add_def(name=tname, name_node=name_node, kind="trait", node=node, scope_stack=scope_stack)
                    scope_stack.append(tname)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype == "impl_item":
                type_node = node.child_by_field_name("type")
                impl_name = _node_text(raw_bytes, type_node).split("<", 1)[0].strip() if type_node is not None else ""
                if impl_name:
                    scope_stack.append(impl_name)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype in ("function_item", "function_signature_item"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    fname = _node_text(raw_bytes, name_node)
                    fkind: SymbolKind = "method" if scope_stack else "function"
                    _add_def(name=fname, name_node=name_node, kind=fkind, node=node, scope_stack=scope_stack)

        # --- Java ---
        elif language == "java":
            if ntype in ("class_declaration", "interface_declaration", "enum_declaration", "record_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    cname = _node_text(raw_bytes, name_node)
                    jkind: SymbolKind = (
                        "interface"
                        if ntype == "interface_declaration"
                        else ("enum" if ntype == "enum_declaration" else "class")
                    )
                    _add_def(name=cname, name_node=name_node, kind=jkind, node=node, scope_stack=scope_stack)
                    scope_stack.append(cname)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype in ("method_declaration", "constructor_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    mname = _node_text(raw_bytes, name_node)
                    _add_def(name=mname, name_node=name_node, kind="method", node=node, scope_stack=scope_stack)

        # --- C / C++ ---
        elif language in ("c", "cpp"):
            if ntype in ("struct_specifier", "class_specifier", "enum_specifier"):
                name_node = node.child_by_field_name("name")
                body_node = node.child_by_field_name("body")
                if name_node is not None and body_node is not None:
                    cname = _node_text(raw_bytes, name_node)
                    ckind: SymbolKind = (
                        "class"
                        if ntype == "class_specifier"
                        else ("enum" if ntype == "enum_specifier" else "struct")
                    )
                    _add_def(name=cname, name_node=name_node, kind=ckind, node=node, scope_stack=scope_stack)
                    scope_stack.append(cname)
                    for child in node.children:
                        _walk(child, scope_stack)
                    scope_stack.pop()
                    return
            elif ntype == "function_definition":
                decl = node.child_by_field_name("declarator")
                extracted = _extract_c_declarator_name(decl, raw_bytes) if decl is not None else None
                if extracted is not None:
                    raw_name, name_node = extracted
                    short_name = raw_name.rsplit("::", 1)[-1]
                    qual = raw_name.replace("::", ".") if "::" in raw_name else None
                    fkind = "method" if (scope_stack or "::" in raw_name) else "function"
                    _add_def(
                        name=short_name,
                        name_node=name_node,
                        kind=fkind,
                        node=node,
                        scope_stack=scope_stack,
                        explicit_qualname=qual,
                    )

        # Collect identifier references (skipping definition name positions)
        if ntype in _REF_NODE_TYPES:
            key = (node.start_byte, node.end_byte)
            if key not in def_name_nodes:
                ident = _node_text(raw_bytes, node)
                if ident and not ident.startswith("__"):
                    refs.append(SymbolRef(name=ident, path=rel_path, line=node.start_point[0] + 1))

        for child in node.children:
            _walk(child, scope_stack)

    _walk(tree.root_node, [])
    return FileParseResult(
        path=rel_path,
        definitions=tuple(defs),
        references=tuple(refs),
        backend="tree-sitter",
        language=language,
    )


def _parse_with_stdlib_ast(source: str, rel_path: str) -> FileParseResult:
    source_lines = source.splitlines()
    defs: list[SymbolDef] = []
    refs: list[SymbolRef] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return FileParseResult(
            path=rel_path,
            definitions=(),
            references=(),
            backend="stdlib-ast",
            language="python",
        )

    def _visit(node: ast.AST, class_stack: list[str]) -> None:
        if isinstance(node, ast.ClassDef):
            qualname = ".".join([*class_stack, node.name])
            defs.append(
                SymbolDef(
                    name=node.name,
                    qualname=qualname,
                    kind="class",
                    path=rel_path,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=_extract_signature(source_lines, node.lineno),
                )
            )
            class_stack.append(node.name)
            for child in ast.iter_child_nodes(node):
                _visit(child, class_stack)
            class_stack.pop()
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind: SymbolKind = "method" if class_stack else "function"
            qualname = ".".join([*class_stack, node.name])
            defs.append(
                SymbolDef(
                    name=node.name,
                    qualname=qualname,
                    kind=kind,
                    path=rel_path,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=_extract_signature(source_lines, node.lineno),
                )
            )
        elif isinstance(node, ast.Name) and not node.id.startswith("__"):
            refs.append(SymbolRef(name=node.id, path=rel_path, line=node.lineno))
        elif isinstance(node, ast.Attribute) and not node.attr.startswith("__"):
            refs.append(SymbolRef(name=node.attr, path=rel_path, line=node.lineno))
        for child in ast.iter_child_nodes(node):
            _visit(child, class_stack)

    _visit(tree, [])
    return FileParseResult(
        path=rel_path,
        definitions=tuple(defs),
        references=tuple(refs),
        backend="stdlib-ast",
        language="python",
    )


def parse_source(
    source: str,
    rel_path: str,
    *,
    language: str | None = None,
) -> FileParseResult | None:
    """Parse source code in any supported language into symbol definitions and references."""
    lang = language or detect_language(rel_path)
    if lang is None:
        return None
    ts_res = _parse_with_tree_sitter(source, rel_path, lang)
    if ts_res is not None:
        return ts_res
    if lang == "python":
        return _parse_with_stdlib_ast(source, rel_path)
    return None


def parse_source_file(abs_path: Path, rel_path: str) -> FileParseResult | None:
    """Read and parse a source file in any supported language."""
    lang = detect_language(rel_path) or detect_language(abs_path)
    if lang is None:
        return None
    try:
        source = abs_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return parse_source(source, rel_path, language=lang)


def check_syntax_errors(
    source: str,
    rel_path: str,
    *,
    language: str | None = None,
    max_errors: int = 10,
) -> list[tuple[int, int, str]]:
    """
    Zero-latency multi-language syntax check using Tree-sitter ERROR/MISSING nodes.
    Returns list of `(line_1based, col_1based, message)`.
    """
    lang = language or detect_language(rel_path)
    if lang is None:
        return []
    parser = _get_tree_sitter_parser(lang)
    if parser is None:
        return []

    raw_bytes = source.encode("utf-8")
    tree = parser.parse(raw_bytes)
    if not tree.root_node.has_error:
        return []

    errors: list[tuple[int, int, str]] = []

    def _collect(node: Any) -> None:
        if len(errors) >= max_errors:
            return
        if node.type == "ERROR":
            line = node.start_point[0] + 1
            col = node.start_point[1] + 1
            snippet = _node_text(raw_bytes, node).strip().splitlines()
            preview = snippet[0][:60] if snippet else ""
            msg = f"Syntax error near `{preview}`" if preview else "Syntax error"
            errors.append((line, col, msg))
            return
        if node.is_missing:
            line = node.start_point[0] + 1
            col = node.start_point[1] + 1
            errors.append((line, col, f"Missing expected `{node.type}`"))
            return
        if node.has_error:
            for child in node.children:
                _collect(child)

    _collect(tree.root_node)
    return errors


# Backward-compatible Python-specific entry points
def parse_python_source(source: str, rel_path: str) -> FileParseResult:
    """Parse Python source into symbol definitions and identifier references."""
    res = parse_source(source, rel_path, language="python")
    assert res is not None
    return res


def parse_python_file(abs_path: Path, rel_path: str) -> FileParseResult | None:
    """Read and parse a Python file."""
    try:
        source = abs_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return parse_python_source(source, rel_path)
