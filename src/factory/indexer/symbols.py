"""Symbol and entrypoint extraction using Python AST with regex fallback for other languages."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from factory.models import EntrypointInfo, SymbolInfo, SymbolKind

_ROUTE_DECORATOR_KEYWORDS = ("route", "get", "post", "put", "delete", "patch", "command", "group", "option")
_JS_TS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\(([^)]*)\)"
)
_JS_TS_CLASS_RE = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)")
_JS_TS_ROUTE_RE = re.compile(
    r"\b(?:app|router|server)\.(get|post|put|delete|patch|use)\s*\(\s*['\"]([^'\"]+)['\"]"
)
_GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(([^)]*)\)")
_RUST_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")


def _format_py_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{node.name}({', '.join(args)})"


def _decorator_names(decorators: list[ast.expr]) -> list[str]:
    names: list[str] = []
    for dec in decorators:
        try:
            names.append(ast.unparse(dec))
        except Exception:
            pass
    return names


def _extract_python(text: str, rel_path: str) -> tuple[list[SymbolInfo], list[EntrypointInfo]]:
    symbols: list[SymbolInfo] = []
    entrypoints: list[EntrypointInfo] = []
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return symbols, entrypoints

    exported_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exported_names.add(elt.value)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            is_exported = (node.name in exported_names) or not node.name.startswith("_")
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind=SymbolKind.CLASS,
                    file_path=rel_path,
                    start_line=node.lineno,
                    end_line=end_line,
                    signature=f"class {node.name}",
                    exported=is_exported,
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(item, "end_lineno", item.lineno) or item.lineno
                    symbols.append(
                        SymbolInfo(
                            name=f"{node.name}.{item.name}",
                            kind=SymbolKind.METHOD,
                            file_path=rel_path,
                            start_line=item.lineno,
                            end_line=m_end,
                            signature=_format_py_signature(item),
                            parent=node.name,
                            exported=is_exported and not item.name.startswith("_"),
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            decs = _decorator_names(node.decorator_list)
            kind = SymbolKind.FUNCTION
            for d in decs:
                low = d.lower()
                if any(k in low for k in ("route", "get(", "post(", "put(", "delete(", "patch(")):
                    kind = SymbolKind.ROUTE
                    entrypoints.append(
                        EntrypointInfo(
                            name=node.name,
                            kind="http_route",
                            file_path=rel_path,
                            line=node.lineno,
                            detail=d,
                        )
                    )
                elif any(k in low for k in ("command", "group")):
                    kind = SymbolKind.COMMAND
                    entrypoints.append(
                        EntrypointInfo(
                            name=node.name,
                            kind="cli",
                            file_path=rel_path,
                            line=node.lineno,
                            detail=d,
                        )
                    )
            is_exported = (node.name in exported_names) or not node.name.startswith("_")
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind=kind,
                    file_path=rel_path,
                    start_line=node.lineno,
                    end_line=end_line,
                    signature=_format_py_signature(node),
                    exported=is_exported,
                )
            )
            if node.name in exported_names:
                entrypoints.append(
                    EntrypointInfo(
                        name=node.name,
                        kind="module_export",
                        file_path=rel_path,
                        line=node.lineno,
                        detail=f"Exported in {rel_path}",
                    )
                )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    symbols.append(
                        SymbolInfo(
                            name=target.id,
                            kind=SymbolKind.CONSTANT,
                            file_path=rel_path,
                            start_line=node.lineno,
                            end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                            exported=not target.id.startswith("_"),
                        )
                    )

    return symbols, entrypoints


def _extract_regex_fallback(
    text: str, rel_path: str, ext: str
) -> tuple[list[SymbolInfo], list[EntrypointInfo]]:
    symbols: list[SymbolInfo] = []
    entrypoints: list[EntrypointInfo] = []
    lines = text.splitlines()

    for lineno, line in enumerate(lines, start=1):
        if ext in (".ts", ".tsx", ".js", ".jsx"):
            if m := _JS_TS_CLASS_RE.match(line):
                symbols.append(
                    SymbolInfo(
                        name=m.group(1),
                        kind=SymbolKind.CLASS,
                        file_path=rel_path,
                        start_line=lineno,
                        end_line=lineno,
                        exported="export" in line,
                    )
                )
            elif m := _JS_TS_FUNC_RE.match(line):
                symbols.append(
                    SymbolInfo(
                        name=m.group(1),
                        kind=SymbolKind.FUNCTION,
                        file_path=rel_path,
                        start_line=lineno,
                        end_line=lineno,
                        signature=f"function {m.group(1)}({m.group(2).strip()})",
                        exported="export" in line,
                    )
                )
            if rm := _JS_TS_ROUTE_RE.search(line):
                entrypoints.append(
                    EntrypointInfo(
                        name=f"{rm.group(1).upper()} {rm.group(2)}",
                        kind="http_route",
                        file_path=rel_path,
                        line=lineno,
                        detail=line.strip(),
                    )
                )
        elif ext == ".go":
            if m := _GO_FUNC_RE.match(line):
                name = m.group(1)
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=SymbolKind.FUNCTION,
                        file_path=rel_path,
                        start_line=lineno,
                        end_line=lineno,
                        signature=f"func {name}({m.group(2).strip()})",
                        exported=name[0].isupper(),
                    )
                )
        elif ext == ".rs":
            if m := _RUST_FN_RE.match(line):
                name = m.group(1)
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=SymbolKind.FUNCTION,
                        file_path=rel_path,
                        start_line=lineno,
                        end_line=lineno,
                        signature=f"fn {name}({m.group(2).strip()})",
                        exported="pub " in line,
                    )
                )

    return symbols, entrypoints


def extract_symbols_and_entrypoints(
    file_path: Path, rel_path: str
) -> tuple[list[SymbolInfo], list[EntrypointInfo]]:
    """Extract symbols and entrypoints from a single source file."""
    ext = file_path.suffix.lower()
    if ext not in (".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"):
        return [], []
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if ext == ".py":
        return _extract_python(text, rel_path)
    return _extract_regex_fallback(text, rel_path, ext)
