"""Zero-LLM detection of languages, runtime, package manager, commands, schemas, and tests."""

from __future__ import annotations

import json
import tomllib
from collections import Counter
from pathlib import Path

from factory.models import EntrypointInfo, RepoIndex, SymbolInfo
from factory.indexer.walker import walk_repo_files
from factory.indexer.symbols import extract_symbols_and_entrypoints

EXT_TO_LANG: dict[str, str] = {
    ".py": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".rb": "Ruby",
}


def _is_test_file(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]
    if "tests" in parts or "test" in parts or "__tests__" in parts:
        return True
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith("_test.go")
        or ".test." in name
        or ".spec." in name
    )


def _is_schema_file(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]
    if any(k in name for k in ("schema", "model", "models", "entity", "entities", "migration")):
        return True
    if p.suffix.lower() in (".sql", ".prisma", ".proto"):
        return True
    return "migrations" in parts or "schemas" in parts


def _detect_python_metadata(repo_root: Path, file_set: set[str], test_files: list[str]) -> dict[str, object]:
    runtime_version = ""
    pkg_manager = "pip"
    install_cmds: list[str] = []
    build_cmds: list[str] = []
    test_cmds: list[str] = []
    test_framework = "pytest"

    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        proj = data.get("project", {}) if isinstance(data, dict) else {}
        if isinstance(proj, dict) and proj.get("requires-python"):
            runtime_version = str(proj["requires-python"])
        if "pytest" in pyproject.read_text(encoding="utf-8", errors="ignore").lower():
            test_framework = "pytest"
    elif test_files:
        uses_unittest = False
        uses_pytest = False
        for tf in test_files[:10]:
            fpath = repo_root / tf
            if fpath.is_file():
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                if "import pytest" in txt or "def test_" in txt:
                    uses_pytest = True
                if "unittest.TestCase" in txt:
                    uses_unittest = True
        if uses_unittest and not uses_pytest:
            test_framework = "unittest"

    if "uv.lock" in file_set:
        pkg_manager = "uv"
        install_cmds.append("uv sync --all-groups")
        test_cmds.append("uv run pytest" if test_framework == "pytest" else "uv run python -m unittest")
    elif "poetry.lock" in file_set:
        pkg_manager = "poetry"
        install_cmds.append("poetry install")
        test_cmds.append("poetry run pytest" if test_framework == "pytest" else "poetry run python -m unittest")
    elif "pyproject.toml" in file_set:
        pkg_manager = "pip"
        install_cmds.append("pip install -e .")
        test_cmds.append("pytest" if test_framework == "pytest" else "python -m unittest")
    elif "requirements.txt" in file_set:
        pkg_manager = "pip"
        install_cmds.append("pip install -r requirements.txt")
        test_cmds.append("pytest" if test_framework == "pytest" else "python -m unittest")

    if not test_cmds:
        test_cmds.append("pytest" if test_framework == "pytest" else "python -m unittest")

    return {
        "runtime_version": runtime_version,
        "package_manager": pkg_manager,
        "install_commands": install_cmds,
        "build_commands": build_cmds,
        "test_commands": test_cmds,
        "test_framework": test_framework,
    }


def _detect_js_metadata(repo_root: Path, file_set: set[str]) -> dict[str, object]:
    pkg_manager = "npm"
    if "bun.lock" in file_set or "bun.lockb" in file_set:
        pkg_manager = "bun"
    elif "pnpm-lock.yaml" in file_set:
        pkg_manager = "pnpm"
    elif "yarn.lock" in file_set:
        pkg_manager = "yarn"

    runtime_version = ""
    test_framework = "unknown"
    install_cmds = [f"{pkg_manager} install"]
    build_cmds: list[str] = []
    test_cmds: list[str] = []

    pkg_json = repo_root / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        engines = data.get("engines", {})
        if isinstance(engines, dict) and engines.get("node"):
            runtime_version = f"node {engines['node']}"
        scripts = data.get("scripts", {})
        if isinstance(scripts, dict):
            if "build" in scripts:
                build_cmds.append(f"{pkg_manager} run build")
            if "test" in scripts:
                test_cmds.append(f"{pkg_manager} test")
                test_script = str(scripts["test"]).lower()
                if "vitest" in test_script:
                    test_framework = "vitest"
                elif "jest" in test_script:
                    test_framework = "jest"
                elif "bun" in test_script:
                    test_framework = "bun:test"

    return {
        "runtime_version": runtime_version,
        "package_manager": pkg_manager,
        "install_commands": install_cmds,
        "build_commands": build_cmds,
        "test_commands": test_cmds or [f"{pkg_manager} test"],
        "test_framework": test_framework,
    }


def index_repository(
    repo_root: Path,
    *,
    repo_source: str,
    base_commit: str,
) -> RepoIndex:
    """Run full deterministic Stage 1 repository indexing with zero LLM tokens."""
    root = repo_root.resolve()
    files, backend = walk_repo_files(root)
    file_set = set(files)

    lang_counts: Counter[str] = Counter()
    for rel in files:
        ext = Path(rel).suffix.lower()
        if ext in EXT_TO_LANG:
            lang_counts[EXT_TO_LANG[ext]] += 1

    languages = [lang for lang, _ in lang_counts.most_common()]
    primary_lang = languages[0] if languages else "unknown"

    test_files = [f for f in files if _is_test_file(f)]
    schema_files = [f for f in files if _is_schema_file(f) and not _is_test_file(f)]

    meta: dict[str, object] = {
        "runtime_version": "",
        "package_manager": "unknown",
        "install_commands": [],
        "build_commands": [],
        "test_commands": [],
        "test_framework": "unknown",
    }
    if primary_lang == "Python" or "pyproject.toml" in file_set or "requirements.txt" in file_set:
        meta = _detect_python_metadata(root, file_set, test_files)
    elif primary_lang in ("TypeScript", "JavaScript") or "package.json" in file_set:
        meta = _detect_js_metadata(root, file_set)
    elif "go.mod" in file_set:
        meta = {
            "runtime_version": "go",
            "package_manager": "go",
            "install_commands": ["go mod download"],
            "build_commands": ["go build ./..."],
            "test_commands": ["go test ./..."],
            "test_framework": "go_test",
        }
    elif "Cargo.toml" in file_set:
        meta = {
            "runtime_version": "rust",
            "package_manager": "cargo",
            "install_commands": ["cargo fetch"],
            "build_commands": ["cargo build"],
            "test_commands": ["cargo test"],
            "test_framework": "cargo_test",
        }

    symbols: list[SymbolInfo] = []
    entrypoints: list[EntrypointInfo] = []
    for rel in files:
        if _is_test_file(rel):
            continue
        fpath = root / rel
        if not fpath.is_file() or fpath.stat().st_size > 512 * 1024:
            continue
        file_syms, file_entries = extract_symbols_and_entrypoints(fpath, rel)
        symbols.extend(file_syms)
        entrypoints.extend(file_entries)

    return RepoIndex(
        repo_source=repo_source,
        base_commit=base_commit,
        languages=languages,
        primary_language=primary_lang,
        runtime_version=str(meta["runtime_version"]),
        package_manager=str(meta["package_manager"]),
        install_commands=list(meta["install_commands"]),  # type: ignore[arg-type]
        build_commands=list(meta["build_commands"]),  # type: ignore[arg-type]
        test_commands=list(meta["test_commands"]),  # type: ignore[arg-type]
        test_framework=str(meta["test_framework"]),
        file_count=len(files),
        files=files,
        schema_files=schema_files,
        test_files=test_files,
        entrypoints=entrypoints,
        symbols=symbols,
        indexer_backend=backend,
    )
