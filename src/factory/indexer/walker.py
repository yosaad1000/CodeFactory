"""Deterministic file enumeration respecting .gitignore and standard exclusions."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_EXCLUDES: frozenset[str] = frozenset(
    {
        "node_modules",
        ".git",
        "dist",
        "build",
        ".venv",
        "venv",
        "__pycache__",
        "target",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
    }
)


def _is_excluded(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    return any(p in DEFAULT_EXCLUDES for p in parts[:-1]) or (parts[0] in DEFAULT_EXCLUDES)


def walk_repo_files(repo_root: Path) -> tuple[list[str], str]:
    """Enumerate repository files deterministically with zero LLM tokens.

    Prefers `rg --files` when ripgrep is installed, falls back to `git ls-files`,
    and finally `os.walk` with DEFAULT_EXCLUDES.
    """
    root = repo_root.resolve()

    if shutil.which("rg"):
        proc = subprocess.run(
            ["rg", "--files", "--hidden"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode in (0, 1):
            files = [
                line.strip().replace("\\", "/")
                for line in proc.stdout.splitlines()
                if line.strip() and not _is_excluded(line.strip())
            ]
            if files:
                return sorted(set(files)), "ripgrep"

    if (root / ".git").exists() and shutil.which("git"):
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            files = [
                line.strip().replace("\\", "/")
                for line in proc.stdout.splitlines()
                if line.strip() and not _is_excluded(line.strip()) and (root / line.strip()).is_file()
            ]
            if files:
                return sorted(set(files)), "git_ls_files"

    collected: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_EXCLUDES)
        for fn in sorted(filenames):
            rel = (Path(dirpath) / fn).relative_to(root).as_posix()
            if not _is_excluded(rel):
                collected.append(rel)
    return sorted(collected), "os_walk"
