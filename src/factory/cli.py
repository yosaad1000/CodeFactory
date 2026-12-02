"""Typer + Rich CLI for Coding Task Factory."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.table import Table

from factory.cache import StageCache
from factory.config import FactoryConfig, ProviderType
from factory.indexer.detector import index_repository
from factory.orchestrator import run_factory_pipeline
from factory.runtime.git_sandbox import GitSandbox
from factory.validation.gates import validate_harbor_package

app = typer.Typer(
    name="coding-task-factory",
    help="Hybrid agentic pipeline for generating and validating Harbor feature-development tasks.",
    no_args_is_help=True,
)
console = Console()


@app.command("index")
def cmd_index(
    repo: str = typer.Argument(..., help="Git URL or local repository path."),
    commit: Optional[str] = typer.Option(None, "--commit", "-c", help="Pinned commit SHA (defaults to HEAD)."),
    output_dir: Path = typer.Option(Path("output"), "--output-dir", "-o"),
) -> None:
    """Run Stage 1a deterministic zero-LLM indexing on a repository."""
    sandbox = GitSandbox(output_dir / "_sandbox")
    repo_root, sha = sandbox.prepare_repo(repo, commit)
    idx = index_repository(repo_root, repo_source=repo, base_commit=sha)
    cache = StageCache(output_dir / "cache", repo, sha)
    cache_path = cache.save("01_repo_index", idx)

    console.print(f"[green]Indexed[/green] {repo} @ {sha[:12]}")
    console.print(
        f"Language: {idx.primary_language} | Pkg Mgr: {idx.package_manager} | "
        f"Files: {idx.file_count} | Symbols: {len(idx.symbols)} | Tests: {len(idx.test_files)}"
    )
    console.print(f"Cached: {cache_path}")


@app.command("seed-cache")
def cmd_seed_cache(
    report_dir: Path = typer.Argument(..., help="Existing report directory (e.g. output/reports/20261201_154054)."),
    repo: str = typer.Option("sample_repo", "--repo", "-r", help="Target repo source string."),
    commit: Optional[str] = typer.Option(None, "--commit", "-c", help="Pinned commit SHA."),
    output_dir: Path = typer.Option(Path("output"), "--output-dir", "-o"),
) -> None:
    """Import already-succeeded stage JSONs from a prior report dir into StageCache (0 LLM calls)."""
    sandbox = GitSandbox(output_dir / "_sandbox")
    _, sha = sandbox.prepare_repo(repo, commit)
    cache = StageCache(output_dir / "cache", repo, sha)
    seeded = cache.seed_from_report_dir(report_dir)
    console.print(f"[green]Seeded cache[/green] at {cache.cache_dir}: {seeded}")


@app.command("validate")
def cmd_validate(
    package_dir: Path = typer.Argument(..., help="Path to a Harbor task package directory."),
    skip_docker: bool = typer.Option(False, "--skip-docker", help="Run only static hygiene & schema gates."),
) -> None:
    """Run Stage 5 deterministic validation gates on an existing Harbor task package."""
    ev = validate_harbor_package(
        package_dir=package_dir,
        task_id=package_dir.name,
        task_slug=package_dir.name,
        run_docker=not skip_docker,
    )
    table = Table(title=f"Validation Gates: {ev.task_slug}")
    table.add_column("Gate")
    table.add_column("Status")
    table.add_column("Duration")
    table.add_column("Detail")
    for g in ev.gates:
        status = "[green]PASS[/green]" if g.passed else "[red]FAIL[/red]"
        table.add_row(g.name, status, f"{g.duration_sec:.2f}s", g.detail[:120])
    console.print(table)
    if not ev.overall_passed:
        raise typer.Exit(code=1)


@app.command("run")
def cmd_run(
    repo: str = typer.Argument(..., help="Git URL or local repository path."),
    commit: Optional[str] = typer.Option(None, "--commit", "-c", help="Pinned commit SHA."),
    tasks: int = typer.Option(1, "--tasks", "-n", min=1, max=8, help="Number of candidate tasks to plan."),
    output_dir: Path = typer.Option(Path("output"), "--output-dir", "-o"),
    skip_docker: bool = typer.Option(False, "--skip-docker", help="Skip Docker container validation gates."),
    synthesis_mode: Literal["fast", "agent"] = typer.Option("fast", "--synthesis-mode", help="Stage 3 synthesis mode: fast (2 LLM calls) or agent (multi-turn ReAct)."),
    verify_local: bool = typer.Option(False, "--verify-local", help="Run local pytest inside worktrees during fast synthesis (0 extra LLM calls)."),
    provider: ProviderType = typer.Option("anthropic", "--provider", "-p", help="LLM provider: anthropic | gemini | openrouter."),
    anthropic_model: Optional[str] = typer.Option(None, "--anthropic-model", help="Anthropic model (e.g. claude-sonnet-4-6 or claude-haiku-4-5)."),
    gemini_model: Optional[str] = typer.Option(None, "--gemini-model", help="Gemini worker model (default: gemini-4-hydrogen)."),
    max_calls: int = typer.Option(45, "--max-calls", help="Hard cap on LLM API calls per run."),
    max_cost_usd: float = typer.Option(0.75, "--max-cost-usd", help="Hard USD spend cap per run."),
    force_stage: list[str] = typer.Option([], "--force-stage", help="Stage(s) to re-run ignoring cache (index, explorer, planner, critic, oracle, verifier)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect stage cache and print execution plan with 0 LLM calls."),
) -> None:
    """Run the 5-stage Coding Task Factory pipeline with stage-level caching and cost caps."""
    cfg = FactoryConfig.from_env(
        output_dir=output_dir,
        provider=provider,
        anthropic_model=anthropic_model,
        gemini_worker_model=gemini_model,
        max_llm_calls=max_calls,
        max_cost_usd=max_cost_usd,
    )
    report, json_path, md_path = run_factory_pipeline(
        repo_source=repo,
        commit_sha=commit,
        num_tasks=tasks,
        config=cfg,
        run_docker=not skip_docker,
        synthesis_mode=synthesis_mode,
        verify_local_tests=verify_local,
        force_stages=set(force_stage),
        dry_run=dry_run,
        progress_cb=lambda msg: print(msg, flush=True),
    )

    console.print("\n[bold]Pipeline Complete[/bold]")
    console.print(
        f"Requested={report.tasks_requested} | Approved={report.tasks_approved} | "
        f"Synthesized={report.tasks_synthesized} | Validated={report.tasks_validated_passed}"
    )
    console.print(
        f"LLM Usage: provider={report.llm_usage.provider}, model={report.llm_usage.worker_model}, "
        f"calls={report.llm_usage.total_calls}, cache_read={report.llm_usage.cache_read_tokens}, "
        f"est_cost=${report.llm_usage.estimated_cost_usd:.4f}"
    )
    console.print(f"Report JSON: {json_path}")
    console.print(f"Report MD:   {md_path}")


if __name__ == "__main__":
    app()
