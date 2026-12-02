"""Zero-LLM integration smoke test for Stage 4 Harbor Compiler + Stage 5 Docker Gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

from factory.harbor.compiler import compile_harbor_package
from factory.indexer.detector import index_repository
from factory.models import (
    DifficultyLevel,
    EdgeProfile,
    OracleSynthesisResult,
    SurfaceType,
    SynthesisBundle,
    TaskSpec,
    VerifierSynthesisResult,
)
from factory.validation.gates import validate_harbor_package


def test_docker_harbor_package_fail_to_pass_zero_llm(tmp_path: Path) -> None:
    """Verify Stage 4 + Stage 5 Docker (--network none) baseline-fail and oracle-pass with 0 LLM calls."""
    repo = tmp_path / "mini_pkg"
    (repo / "src" / "mini").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "src" / "mini" / "__init__.py").write_text(
        "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_greet.py").write_text(
        "from mini import greet\n\ndef test_greet():\n    assert greet('world') == 'hello world'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    idx = index_repository(repo, repo_source=str(repo), base_commit=sha)
    spec = TaskSpec(
        task_id="shout-greet",
        title="Add Shout Flag to greet",
        surface=SurfaceType.API_ENDPOINT,
        difficulty=DifficultyLevel.MEDIUM,
        edge_profile=EdgeProfile.BACKWARD_COMPATIBILITY,
        target_userflow="Greeting API",
        target_seams=["greet"],
        layers_touched=["Public API", "Formatter"],
        summary="Support shout=True in greet()",
        behavioral_requirements=["r1", "r2", "r3"],
        edge_cases=["e1", "e2"],
        regression_invariants=["reg1", "reg2"],
        acceptance_criteria=["ac1", "ac2", "ac3"],
        draft_instruction_md="Add optional `shout: bool = False` keyword parameter to `greet(name, shout=False)` returning uppercase when True.",
        estimated_files_modified=2,
    )
    patch = (
        "diff --git a/src/mini/__init__.py b/src/mini/__init__.py\n"
        "--- a/src/mini/__init__.py\n"
        "+++ b/src/mini/__init__.py\n"
        "@@ -1,2 +1,4 @@\n"
        "-def greet(name: str) -> str:\n"
        "-    return f'hello {name}'\n"
        "+def greet(name: str, shout: bool = False) -> str:\n"
        "+    msg = f'hello {name}'\n"
        "+    return msg.upper() if shout else msg\n"
    )
    bundle = SynthesisBundle(
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        oracle=OracleSynthesisResult(task_id=spec.task_id, success=True, solution_patch=patch, changed_files=["src/mini/__init__.py"]),
        verifier=VerifierSynthesisResult(
            task_id=spec.task_id,
            success=True,
            test_files={
                "tests/test_feature_shout_greet.py": (
                    "from mini import greet\n\n"
                    "def test_shout_true():\n"
                    "    assert greet('world', shout=True) == 'HELLO WORLD'\n\n"
                    "def test_shout_default():\n"
                    "    assert greet('world') == 'hello world'\n"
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
    ev = validate_harbor_package(
        package_dir=Path(pkg.package_dir),
        task_id=spec.task_id,
        task_slug=pkg.task_slug,
        run_docker=True,
    )
    assert ev.overall_passed is True, [g.model_dump() for g in ev.gates if not g.passed]
    assert ev.reward_txt_value == "1"
    assert ev.reward_json.get("feature_passed") is True
    assert ev.reward_json.get("regression_passed") is True
