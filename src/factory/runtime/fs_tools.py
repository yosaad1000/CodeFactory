"""OpenCode-inspired filesystem tools with FileTime guard and 4-strategy cascading edit."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from factory.indexer.walker import DEFAULT_EXCLUDES
from factory.models import SymbolInfo
from factory.runtime.permissions import WritePathGuard
from factory.runtime.tool import ToolContext, ToolDefinition, ToolResult


class FileTimeTracker:
    """Enforces read-before-write (FileTime.assert) and detects concurrent external edits."""

    def __init__(self) -> None:
        self._read_mtimes: dict[Path, int] = {}

    def record_read(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved.is_file():
            self._read_mtimes[resolved] = resolved.stat().st_mtime_ns

    def assert_fresh(self, path: Path) -> str | None:
        """Return None if file was read and unmodified on disk since read, else an error message."""
        resolved = path.resolve()
        if not resolved.exists():
            return f"File does not exist: {path}"
        if resolved not in self._read_mtimes:
            return (
                f"FileTime guard: you must call `read_file` on `{path}` before editing or overwriting it."
            )
        current_mtime = resolved.stat().st_mtime_ns
        if current_mtime != self._read_mtimes[resolved]:
            return (
                f"FileTime conflict: `{path}` changed on disk since you last read it. "
                "Re-read the file before editing."
            )
        return None


def _resolve_in_workspace(workspace_root: Path, rel_or_abs: str) -> Path:
    root = workspace_root.resolve()
    candidate = Path(rel_or_abs)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Access denied outside workspace: {rel_or_abs}") from exc
    return resolved


# ---------------------------------------------------------------------------
# Cascading 4-strategy fuzzy edit (OpenCode edit.ts port)
# ---------------------------------------------------------------------------

def _replace_exact(content: str, old: str, new: str, replace_all: bool) -> str | None:
    count = content.count(old)
    if count == 0:
        return None
    if count > 1 and not replace_all:
        raise ValueError(
            f"Found {count} exact occurrences of old_string; pass more surrounding context or replace_all=True."
        )
    return content.replace(old, new) if replace_all else content.replace(old, new, 1)


def _replace_line_trimmed(content: str, old: str, new: str, replace_all: bool) -> str | None:
    content_lines = content.splitlines(keepends=True)
    old_lines = old.splitlines()
    if not old_lines:
        return None
    while old_lines and not old_lines[-1].strip():
        old_lines.pop()
    if not old_lines:
        return None

    matches: list[tuple[int, int]] = []
    n = len(old_lines)
    for i in range(0, len(content_lines) - n + 1):
        window = content_lines[i : i + n]
        if all(window[j].strip() == old_lines[j].strip() for j in range(n)):
            matches.append((i, i + n))

    if not matches:
        return None
    if len(matches) > 1 and not replace_all:
        raise ValueError(
            f"Found {len(matches)} line-trimmed matches for old_string; provide more context or replace_all=True."
        )

    new_block = new if (not new or new.endswith("\n")) else new + "\n"
    targets = reversed(matches) if replace_all else [matches[0]]
    result_lines = list(content_lines)
    for start, end in targets:
        result_lines[start:end] = [new_block] if new else []
    return "".join(result_lines)


def _dedent_lines(lines: list[str]) -> list[str]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return [ln.rstrip("\r\n") for ln in lines]
    min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty)
    return [ln[min_indent:].rstrip("\r\n") if len(ln) >= min_indent else ln.rstrip("\r\n") for ln in lines]


def _replace_indentation_flexible(content: str, old: str, new: str, replace_all: bool) -> str | None:
    content_lines = content.splitlines(keepends=True)
    old_raw = old.splitlines()
    if not old_raw:
        return None
    old_norm = _dedent_lines(old_raw)
    n = len(old_norm)

    matches: list[tuple[int, int, str]] = []
    for i in range(0, len(content_lines) - n + 1):
        window = content_lines[i : i + n]
        if _dedent_lines(window) == old_norm:
            # Capture leading indentation of first non-empty line in window
            indent = ""
            for ln in window:
                if ln.strip():
                    indent = ln[: len(ln) - len(ln.lstrip(" \t"))]
                    break
            matches.append((i, i + n, indent))

    if not matches:
        return None
    if len(matches) > 1 and not replace_all:
        raise ValueError(
            f"Found {len(matches)} indentation-flexible matches; provide more context or replace_all=True."
        )

    new_norm = _dedent_lines(new.splitlines()) if new else []
    result_lines = list(content_lines)
    targets = reversed(matches) if replace_all else [matches[0]]
    for start, end, indent in targets:
        reindented = [
            (f"{indent}{ln}\n" if ln else "\n") for ln in new_norm
        ]
        result_lines[start:end] = reindented
    return "".join(result_lines)


def _replace_block_anchor(content: str, old: str, new: str, replace_all: bool) -> str | None:
    old_lines = old.splitlines()
    if len(old_lines) < 3:
        return None
    first_anchor = old_lines[0].strip()
    last_anchor = old_lines[-1].strip()
    if not first_anchor or not last_anchor:
        return None

    content_lines = content.splitlines(keepends=True)
    candidates: list[tuple[int, int, float]] = []
    for i in range(len(content_lines)):
        if content_lines[i].strip() != first_anchor:
            continue
        for j in range(i + 2, min(len(content_lines), i + len(old_lines) * 2 + 5)):
            if content_lines[j].strip() != last_anchor:
                continue
            mid_actual = "\n".join(ln.strip() for ln in content_lines[i + 1 : j])
            mid_expected = "\n".join(ln.strip() for ln in old_lines[1:-1])
            ratio = difflib.SequenceMatcher(None, mid_expected, mid_actual).ratio()
            if ratio >= 0.55:
                candidates.append((i, j + 1, ratio))
            break

    if not candidates:
        return None
    if len(candidates) > 1 and not replace_all:
        candidates.sort(key=lambda x: x[2], reverse=True)
        if len(candidates) > 1 and abs(candidates[0][2] - candidates[1][2]) < 0.1:
            raise ValueError("Ambiguous block-anchor matches; provide more surrounding lines.")
        candidates = [candidates[0]]

    new_block = new if (not new or new.endswith("\n")) else new + "\n"
    result_lines = list(content_lines)
    targets = reversed(candidates) if replace_all else [candidates[0]]
    for start, end, _ in targets:
        result_lines[start:end] = [new_block] if new else []
    return "".join(result_lines)


def apply_edit(
    content: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
) -> tuple[str, str]:
    """Apply cascading 4-strategy edit; returns (updated_content, strategy_name)."""
    if not old_string:
        raise ValueError("old_string must not be empty.")
    if old_string == new_string:
        raise ValueError("new_string is identical to old_string.")

    strategies: list[tuple[str, Callable[[str, str, str, bool], str | None]]] = [
        ("exact", _replace_exact),
        ("indentation_flexible", _replace_indentation_flexible),
        ("line_trimmed", _replace_line_trimmed),
        ("block_anchor", _replace_block_anchor),
    ]
    for name, fn in strategies:
        updated = fn(content, old_string, new_string, replace_all)
        if updated is not None:
            return updated, name

    raise ValueError(
        "Could not locate `old_string` in file using exact, line-trimmed, "
        "indentation-flexible, or block-anchor matching."
    )


# ---------------------------------------------------------------------------
# Pydantic tool argument schemas & factory
# ---------------------------------------------------------------------------

class ReadFileArgs(BaseModel):
    path: str = Field(description="Relative or workspace-contained path to read.")
    offset: int = Field(default=1, ge=1, description="1-based start line.")
    limit: int = Field(default=150, ge=1, le=2000, description="Max lines to return.")


class EditFileArgs(BaseModel):
    path: str = Field(description="Path to an existing file (must have been read first).")
    old_string: str = Field(description="Exact or near-exact code block to replace.")
    new_string: str = Field(description="Replacement code block.")
    replace_all: bool = Field(default=False, description="Replace all matching occurrences.")


class WriteFileArgs(BaseModel):
    path: str = Field(description="Path to create or overwrite (existing files must be read first).")
    content: str = Field(description="Complete UTF-8 file contents to write (LF normalized).")


class GrepArgs(BaseModel):
    pattern: str = Field(description="Regular expression or literal pattern to search for.")
    path: str = Field(default=".", description="Relative directory or file path to search within.")
    glob: str | None = Field(default=None, description="Optional filename glob filter, e.g. '*.py'.")
    max_matches: int = Field(default=100, ge=1, le=500)


class GlobArgs(BaseModel):
    pattern: str = Field(description="Glob pattern relative to workspace root, e.g. 'src/**/*.py'.")


class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Relative directory path to list.")
    depth: int = Field(default=2, ge=1, le=5)


class SymbolLookupArgs(BaseModel):
    query: str = Field(description="Symbol name substring or exact identifier to look up.")
    file_path: str | None = Field(default=None, description="Optional file path filter.")


def build_filesystem_tools(
    *,
    file_time: FileTimeTracker,
    write_guard: WritePathGuard,
    symbols: list[SymbolInfo] | None = None,
) -> list[ToolDefinition[Any]]:
    """Build standard read + write/edit tools bound to `file_time` and `write_guard`."""
    symbol_index = symbols or []

    def handle_read_file(args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        target = _resolve_in_workspace(ctx.workspace_root, args.path)
        if not target.is_file():
            return ToolResult(output=f"File not found: {args.path}", is_error=True)
        file_time.record_read(target)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start_idx = max(0, args.offset - 1)
        end_idx = min(total, start_idx + args.limit)
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start_idx + 1, end_idx + 1)]
        header = f"File: {args.path} (lines {start_idx + 1}-{end_idx} of {total})\n"
        return ToolResult(output=header + "\n".join(numbered))

    def handle_edit_file(args: EditFileArgs, ctx: ToolContext) -> ToolResult:
        target = _resolve_in_workspace(ctx.workspace_root, args.path)
        if err := write_guard.check_write_allowed(target):
            return ToolResult(output=err, is_error=True)
        if err := file_time.assert_fresh(target):
            return ToolResult(output=err, is_error=True)
        original = target.read_text(encoding="utf-8")
        updated, strategy = apply_edit(
            original,
            args.old_string,
            args.new_string,
            replace_all=args.replace_all,
        )
        normalized = updated.replace("\r\n", "\n")
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)
        file_time.record_read(target)
        return ToolResult(output=f"Edited `{args.path}` successfully using `{strategy}` match.")

    def handle_write_file(args: WriteFileArgs, ctx: ToolContext) -> ToolResult:
        target = _resolve_in_workspace(ctx.workspace_root, args.path)
        if err := write_guard.check_write_allowed(target):
            return ToolResult(output=err, is_error=True)
        if target.exists():
            if err := file_time.assert_fresh(target):
                return ToolResult(output=err, is_error=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized = args.content.replace("\r\n", "\n")
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)
        file_time.record_read(target)
        return ToolResult(output=f"Wrote `{args.path}` ({len(normalized)} bytes).")

    def handle_grep(args: GrepArgs, ctx: ToolContext) -> ToolResult:
        base = _resolve_in_workspace(ctx.workspace_root, args.path)
        if not base.exists():
            return ToolResult(output=f"Path not found: {args.path}", is_error=True)
        try:
            regex = re.compile(args.pattern)
        except re.error as exc:
            return ToolResult(output=f"Invalid regex `{args.pattern}`: {exc}", is_error=True)

        hits: list[str] = []
        root = ctx.workspace_root.resolve()
        files_to_scan: list[Path] = []
        if base.is_file():
            files_to_scan = [base]
        else:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_EXCLUDES)
                for fn in sorted(filenames):
                    if args.glob and not fnmatch.fnmatch(fn, args.glob):
                        continue
                    files_to_scan.append(Path(dirpath) / fn)

        for fpath in files_to_scan:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fpath.relative_to(root).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.rstrip()}")
                    if len(hits) >= args.max_matches:
                        return ToolResult(output="\n".join(hits))
        if not hits:
            return ToolResult(output="No matches found.")
        return ToolResult(output="\n".join(hits))

    def handle_glob(args: GlobArgs, ctx: ToolContext) -> ToolResult:
        root = ctx.workspace_root.resolve()
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_EXCLUDES)
            for fn in sorted(filenames):
                rel = (Path(dirpath) / fn).relative_to(root).as_posix()
                if fnmatch.fnmatch(rel, args.pattern) or fnmatch.fnmatch(fn, args.pattern):
                    results.append(rel)
        if not results:
            return ToolResult(output="No files matched glob.")
        return ToolResult(output="\n".join(sorted(results)[:500]))

    def handle_list_dir(args: ListDirArgs, ctx: ToolContext) -> ToolResult:
        base = _resolve_in_workspace(ctx.workspace_root, args.path)
        if not base.is_dir():
            return ToolResult(output=f"Not a directory: {args.path}", is_error=True)
        root = ctx.workspace_root.resolve()
        entries: list[str] = []

        def _walk(curr: Path, curr_depth: int) -> None:
            if curr_depth > args.depth:
                return
            for child in sorted(curr.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if child.name in DEFAULT_EXCLUDES:
                    continue
                rel = child.relative_to(root).as_posix()
                suffix = "/" if child.is_dir() else ""
                entries.append(f"{rel}{suffix}")
                if child.is_dir() and curr_depth < args.depth:
                    _walk(child, curr_depth + 1)

        _walk(base, 1)
        return ToolResult(output="\n".join(entries) if entries else "(empty directory)")

    def handle_symbol_lookup(args: SymbolLookupArgs, ctx: ToolContext) -> ToolResult:
        q = args.query.lower()
        matches: list[SymbolInfo] = []
        for sym in symbol_index:
            if args.file_path and sym.file_path != args.file_path.replace("\\", "/"):
                continue
            if q in sym.name.lower():
                matches.append(sym)
        if not matches:
            return ToolResult(output=f"No indexed symbols matching `{args.query}`.")
        lines = [
            f"{s.file_path}:{s.start_line}-{s.end_line} [{s.kind.value}] {s.name}"
            + (f" :: {s.signature}" if s.signature else "")
            for s in matches[:100]
        ]
        return ToolResult(output="\n".join(lines))

    return [
        ToolDefinition("read_file", "Read numbered lines from a file with offset/limit pagination.", ReadFileArgs, handle_read_file),
        ToolDefinition("grep", "Search files using regex or literal pattern.", GrepArgs, handle_grep),
        ToolDefinition("glob", "Find files matching a glob pattern.", GlobArgs, handle_glob),
        ToolDefinition("list_dir", "List directory tree up to a bounded depth.", ListDirArgs, handle_list_dir),
        ToolDefinition("symbol_lookup", "Look up indexed functions, classes, methods, and routes.", SymbolLookupArgs, handle_symbol_lookup),
        ToolDefinition("edit_file", "Edit an existing file using cascading fuzzy replacement (must read_file first).", EditFileArgs, handle_edit_file, mutating=True),
        ToolDefinition("write_file", "Create a new file or overwrite a read file.", WriteFileArgs, handle_write_file, mutating=True),
    ]
