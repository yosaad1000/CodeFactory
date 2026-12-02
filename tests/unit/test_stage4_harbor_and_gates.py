"""Unit tests for Milestone 5: Stage 4 Harbor Compiler, Stage 5 Gates, and Evidence Report."""

from __future__ import annotations

import subprocess
from pathlib import Path

from factory.harbor.compiler import compile_harbor_package
from factory.indexer.detector import index_repository
from factory.models import (
    DifficultyLevel,
    EdgeProfile,
    EvidenceReport,
    LLMUsageStats,
    OracleSynthesisResult,
    SurfaceType,
    SynthesisBundle,
    TaskSpec,
    VerifierSynthesisResult,
)
from factory.validation.gates import validate_harbor_package
from factory.validation.reporter import write_evidence_report


def test_compile_harbor_package_and_static_gates(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    (repo / "src" / "mini").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "src" / "mini" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "test_base.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    idx = index_repository(repo, repo_source=str(repo), base_commit=sha)
    spec = TaskSpec(
        task_id="add-value-helper",
        title="Add Value Helper",
        surface=SurfaceType.API_ENDPOINT,
        difficulty=DifficultyLevel.MEDIUM,
        edge_profile=EdgeProfile.INPUT_VALIDATION,
        target_userflow="Core API",
        target_seams=["module_export"],
        layers_touched=["Public API", "Core Logic"],
        summary="Expose double_value(x)",
        behavioral_requirements=["r1", "r2", "r3"],
        edge_cases=["e1", "e2"],
        regression_invariants=["reg1", "reg2"],
        acceptance_criteria=["ac1", "ac2", "ac3"],
        draft_instruction_md="Expose `double_value(x: int) -> int` returning `x * 2` and raising TypeError for non-ints.",
        estimated_files_modified=2,
    )
    bundle = SynthesisBundle(
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        oracle=OracleSynthesisResult(
            task_id=spec.task_id,
            success=True,
            solution_patch=(
                "diff --git a/src/mini/__init__.py b/src/mini/__init__.py\n"
                "--- a/src/mini/__init__.py\n"
                "+++ b/src/mini/__init__.py\n"
                "@@ -1 +1,4 @@\n"
                " VALUE = 1\n"
                "+def double_value(x: int) -> int:\n"
                "+    return x * 2\n"
            ),
            changed_files=["src/mini/__init__.py"],
        ),
        verifier=VerifierSynthesisResult(
            task_id=spec.task_id,
            success=True,
            test_files={
                "tests/test_feature_add_value_helper.py": (
                    "from mini import double_value\n\n"
                    "def test_double():\n"
                    "    assert double_value(4) == 8\n"
                )
            },
            baseline_failed_as_expected=True,
            oracle_passed=True,
        ),
    )

    pkg = compile_harbor_package(
        bundle=bundle,
        repo_root=repo,
        repo_index=idx,
        output_tasks_dir=tmp_path / "output" / "tasks",
    )
    pkg_dir = Path(pkg.package_dir)
    assert (pkg_dir / "environment" / "repo" / "src" / "mini" / "__init__.py").is_file()
    assert b"\r\n" not in (pkg_dir / "solution" / "solve.sh").read_bytes()
    assert b"\r\n" not in (pkg_dir / "tests" / "test.sh").read_bytes()
    assert b"\r\n" not in (pkg_dir / "environment" / "Dockerfile").read_bytes()

    ev = validate_harbor_package(
        package_dir=pkg_dir,
        task_id=spec.task_id,
        task_slug=pkg.task_slug,
        run_docker=False,
    )
    assert ev.overall_passed is True, [g for g in ev.gates if not g.passed]

    report = EvidenceReport(
        run_id="test_run",
        repo_source=str(repo),
        base_commit=sha,
        repo_summary="Mini repo",
        tasks_requested=1,
        tasks_proposed=1,
        tasks_approved=1,
        tasks_synthesized=1,
        tasks_validated_passed=1,
        task_evidences=[ev],
        llm_usage=LLMUsageStats(
            provider="anthropic",
            worker_model="claude-sonnet-4-6",
            planner_model="claude-sonnet-4-6",
            total_calls=5,
            prompt_tokens=1000,
            completion_tokens=300,
            cache_creation_tokens=500,
            cache_read_tokens=2500,
            estimated_cost_usd=0.0125,
        ),
    )
    jpath, mpath = write_evidence_report(report, tmp_path / "output" / "reports" / "test_run")
    assert jpath.is_file() and mpath.is_file()
    md_text = mpath.read_text(encoding="utf-8")
    assert "PASS" in md_text
    assert "claude-sonnet-4-6" in md_text
    assert "Estimated Cost" in md_text
