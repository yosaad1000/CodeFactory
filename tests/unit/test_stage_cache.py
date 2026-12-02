"""Unit tests for StageCache, report seeding, and zero-LLM dry-run resume."""

from __future__ import annotations

import subprocess
from pathlib import Path

from factory.cache import StageCache
from factory.config import FactoryConfig
from factory.orchestrator import run_factory_pipeline


def _init_git_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "pkg"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_pkg.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return repo, sha


def test_stage_cache_seed_and_dry_run_makes_zero_llm_calls(tmp_path: Path) -> None:
    repo, sha = _init_git_repo(tmp_path)
    fake_report = tmp_path / "old_report"
    fake_report.mkdir()
    (fake_report / "repo_index.json").write_text(
        f'{{"repo_source": "{repo.as_posix()}", "base_commit": "{sha}"}}',
        encoding="utf-8",
    )

    cache = StageCache(tmp_path / "out" / "cache", str(repo), sha)
    seeded = cache.seed_from_report_dir(fake_report)
    assert seeded == ["01_repo_index"]
    assert cache.exists("01_repo_index")

    logs: list[str] = []
    cfg = FactoryConfig(
        provider="anthropic",
        anthropic_api_key=None,  # proves dry_run makes zero LLM calls
        output_dir=tmp_path / "out",
    )
    report, jpath, mpath = run_factory_pipeline(
        repo_source=str(repo),
        commit_sha=sha,
        num_tasks=1,
        config=cfg,
        run_docker=False,
        dry_run=True,
        progress_cb=logs.append,
    )
    assert report.llm_usage.total_calls == 0
    assert jpath.is_file() and mpath.is_file()
    assert any("01_repo_index: CACHED" in line for line in logs)
