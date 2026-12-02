"""Unit tests for Milestone 4: Stage 3 Isolated Oracle Builder & Verifier Writer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from factory.agents.oracle_builder import run_oracle_builder, run_oracle_fast
from factory.agents.verifier_writer import audit_blackbox_tests, run_verifier_fast, run_verifier_writer
from factory.config import FactoryConfig
from factory.indexer.detector import index_repository
from factory.llm import LLMResponse, ToolCall
from factory.models import (
    DataEntity,
    DifficultyLevel,
    EdgeProfile,
    ExtensionSeam,
    FileLineRef,
    RepoBlueprint,
    SurfaceType,
    TaskSpec,
    UserFlow,
    UserFlowStep,
)
from factory.runtime.git_sandbox import GitSandbox


def _make_mini_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "mini_cli"
    (repo / "src" / "mini").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "src" / "mini" / "__init__.py").write_text(
        "from .calc import compute\n__all__ = ['compute']\n",
        encoding="utf-8",
    )
    (repo / "src" / "mini" / "calc.py").write_text(
        "def compute(a: int, b: int, op: str = 'add') -> int:\n"
        "    if op == 'add':\n"
        "        return a + b\n"
        "    raise ValueError(f'Unknown op: {op}')\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from mini import compute\n\n"
        "def test_add():\n"
        "    assert compute(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return repo, sha


def test_audit_blackbox_tests_blocks_source_inspection() -> None:
    bad = {
        "tests/test_feature_x.py": (
            "import ast\n"
            "def test_ast():\n"
            "    ast.parse(open('src/mini/calc.py').read())\n"
        )
    }
    violations = audit_blackbox_tests(bad)
    assert len(violations) >= 2

    good = {
        "tests/test_feature_x.py": (
            "from mini import compute\n"
            "def test_mul():\n"
            "    assert compute(3, 4, op='mul') == 12\n"
        )
    }
    assert audit_blackbox_tests(good) == []


def test_isolated_oracle_and_verifier_synthesis(tmp_path: Path) -> None:
    repo, sha = _make_mini_repo(tmp_path)
    idx = index_repository(repo, repo_source=str(repo), base_commit=sha)
    bp = RepoBlueprint(
        repo_source=str(repo),
        base_commit=sha,
        summary="Mini arithmetic library",
        architecture_layers=["Public API", "Calculator Logic"],
        data_entities=[
            DataEntity(
                name="compute",
                purpose="Evaluates arithmetic operation",
                fields_or_attributes=["a", "b", "op"],
                refs=[FileLineRef(file_path="src/mini/calc.py", line=1)],
            )
        ],
        userflows=[
            UserFlow(
                name="f1",
                trigger="compute()",
                outcome="int",
                steps=[
                    UserFlowStep(layer="API", description="exports compute", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="executes op", ref=FileLineRef(file_path="src/mini/calc.py", line=1)),
                ],
            ),
            UserFlow(
                name="f2",
                trigger="add",
                outcome="sum",
                steps=[
                    UserFlowStep(layer="API", description="call", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="sum", ref=FileLineRef(file_path="src/mini/calc.py", line=2)),
                ],
            ),
            UserFlow(
                name="f3",
                trigger="err",
                outcome="ValueError",
                steps=[
                    UserFlowStep(layer="API", description="call", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="raise", ref=FileLineRef(file_path="src/mini/calc.py", line=4)),
                ],
            ),
        ],
        extension_seams=[
            ExtensionSeam(
                name="op dispatch",
                kind="hook",
                description="operation dispatch",
                extension_pattern="add op branch",
                ref=FileLineRef(file_path="src/mini/calc.py", line=2),
            ),
            ExtensionSeam(
                name="public export",
                kind="module_export",
                description="top-level API",
                extension_pattern="export from __init__",
                ref=FileLineRef(file_path="src/mini/__init__.py", line=1),
            ),
        ],
        test_conventions="pytest with `from mini import compute`",
        citations_verified=True,
    )
    spec = TaskSpec(
        task_id="mul-op",
        title="Multiply Operation",
        surface=SurfaceType.API_ENDPOINT,
        difficulty=DifficultyLevel.MEDIUM,
        edge_profile=EdgeProfile.INPUT_VALIDATION,
        target_userflow="f1",
        target_seams=["op dispatch"],
        layers_touched=["Public API", "Calculator Logic"],
        summary="Support op='mul' in compute()",
        behavioral_requirements=["compute(a, b, op='mul') returns a * b", "Unknown ops raise ValueError", "add stays unchanged"],
        edge_cases=["zero multiplication", "negative numbers"],
        regression_invariants=["compute(2, 3) == 5", "unknown op raises ValueError"],
        acceptance_criteria=["mul works", "zero works", "existing add passes"],
        draft_instruction_md="Extend `compute(a, b, op=...)` to support `op='mul'` returning `a * b`.",
        estimated_files_modified=2,
    )

    sandbox = GitSandbox(tmp_path / "sandbox")

    class _ScriptedOracleLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(self, **kwargs: object) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    text="",
                    tool_calls=[ToolCall(id="o1", name="read_file", arguments={"path": "src/mini/calc.py"})],
                    provider="openrouter",
                    model="mock",
                )
            if self.step == 2:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="o2",
                            name="edit_file",
                            arguments={
                                "path": "src/mini/calc.py",
                                "old_string": "    if op == 'add':\n        return a + b\n",
                                "new_string": "    if op == 'add':\n        return a + b\n    if op == 'mul':\n        return a * b\n",
                            },
                        )
                    ],
                    provider="openrouter",
                    model="mock",
                )
            return LLMResponse(text="Implemented op='mul' and verified tests.", tool_calls=[], provider="openrouter", model="mock")

    oracle_res = run_oracle_builder(
        repo_root=repo,
        base_commit=sha,
        repo_index=idx,
        blueprint=bp,
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        sandbox=sandbox,
        llm=_ScriptedOracleLLM(),  # type: ignore[arg-type]
        config=FactoryConfig(),
    )
    assert oracle_res.success is True, oracle_res.error
    assert "src/mini/calc.py" in oracle_res.changed_files
    assert "op == 'mul'" in oracle_res.solution_patch

    class _ScriptedVerifierLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(self, **kwargs: object) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="v1",
                            name="write_file",
                            arguments={
                                "path": "tests/test_feature_mul_op.py",
                                "content": (
                                    "import pytest\n"
                                    "from mini import compute\n\n"
                                    "def test_mul_basic():\n"
                                    "    assert compute(3, 4, op='mul') == 12\n\n"
                                    "def test_mul_zero_and_neg():\n"
                                    "    assert compute(0, -5, op='mul') == 0\n"
                                    "    assert compute(-2, -3, op='mul') == 6\n\n"
                                    "def test_invalid_op():\n"
                                    "    with pytest.raises(ValueError):\n"
                                    "        compute(1, 2, op='div')\n"
                                ),
                            },
                        )
                    ],
                    provider="openrouter",
                    model="mock",
                )
            return LLMResponse(text="Wrote black-box feature tests.", tool_calls=[], provider="openrouter", model="mock")

    ver_res = run_verifier_writer(
        repo_root=repo,
        base_commit=sha,
        repo_index=idx,
        blueprint=bp,
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        sandbox=sandbox,
        llm=_ScriptedVerifierLLM(),  # type: ignore[arg-type]
        config=FactoryConfig(),
        solution_patch=oracle_res.solution_patch,
    )
    assert ver_res.success is True, ver_res.error
    assert ver_res.baseline_failed_as_expected is True
    assert ver_res.oracle_passed is True
    assert "tests/test_feature_mul_op.py" in ver_res.test_files


def test_fast_synthesis_mode_uses_one_call_each(tmp_path: Path) -> None:
    repo, sha = _make_mini_repo(tmp_path)
    idx = index_repository(repo, repo_source=str(repo), base_commit=sha)
    bp = RepoBlueprint(
        repo_source=str(repo),
        base_commit=sha,
        summary="Mini arithmetic library",
        architecture_layers=["Public API", "Calculator Logic"],
        data_entities=[
            DataEntity(
                name="compute",
                purpose="Arithmetic op",
                fields_or_attributes=["a", "b", "op"],
                refs=[FileLineRef(file_path="src/mini/calc.py", line=1)],
            )
        ],
        userflows=[
            UserFlow(
                name="f1",
                trigger="compute",
                outcome="int",
                steps=[
                    UserFlowStep(layer="API", description="export", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="calc", ref=FileLineRef(file_path="src/mini/calc.py", line=1)),
                ],
            ),
            UserFlow(
                name="f2",
                trigger="add",
                outcome="int",
                steps=[
                    UserFlowStep(layer="API", description="export", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="add", ref=FileLineRef(file_path="src/mini/calc.py", line=2)),
                ],
            ),
            UserFlow(
                name="f3",
                trigger="err",
                outcome="ValueError",
                steps=[
                    UserFlowStep(layer="API", description="export", ref=FileLineRef(file_path="src/mini/__init__.py", line=1)),
                    UserFlowStep(layer="Logic", description="raise", ref=FileLineRef(file_path="src/mini/calc.py", line=4)),
                ],
            ),
        ],
        extension_seams=[
            ExtensionSeam(
                name="op dispatch",
                kind="hook",
                description="op branch",
                extension_pattern="add op branch",
                ref=FileLineRef(file_path="src/mini/calc.py", line=2),
            ),
            ExtensionSeam(
                name="init export",
                kind="module_export",
                description="export",
                extension_pattern="export",
                ref=FileLineRef(file_path="src/mini/__init__.py", line=1),
            ),
        ],
        test_conventions="pytest",
        citations_verified=True,
    )
    spec = TaskSpec(
        task_id="sub-op",
        title="Subtract Operation",
        surface=SurfaceType.API_ENDPOINT,
        difficulty=DifficultyLevel.MEDIUM,
        edge_profile=EdgeProfile.INPUT_VALIDATION,
        target_userflow="f1",
        target_seams=["op dispatch"],
        layers_touched=["Public API", "Calculator Logic"],
        summary="Support op='sub'",
        behavioral_requirements=["r1", "r2", "r3"],
        edge_cases=["e1", "e2"],
        regression_invariants=["reg1", "reg2"],
        acceptance_criteria=["ac1", "ac2", "ac3"],
        draft_instruction_md="Support `op='sub'` returning `a - b`.",
        estimated_files_modified=2,
    )
    sandbox = GitSandbox(tmp_path / "sandbox_fast")

    class _FastLLM:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload
            self.calls = 0

        def complete(self, *args: object, **kwargs: object) -> LLMResponse:
            self.calls += 1
            return LLMResponse(text=json.dumps(self.payload), tool_calls=[], provider="openrouter", model="mock")

        def complete_json(self, *args: object, **kwargs: object) -> tuple[dict[str, object], LLMResponse]:
            return self.payload, self.complete(*args, **kwargs)

    oracle_llm = _FastLLM(
        {
            "edits": [
                {
                    "path": "src/mini/calc.py",
                    "old_string": "    if op == 'add':\n        return a + b\n",
                    "new_string": "    if op == 'add':\n        return a + b\n    if op == 'sub':\n        return a - b\n",
                }
            ]
        }
    )
    oracle_res = run_oracle_fast(
        repo_root=repo,
        base_commit=sha,
        repo_index=idx,
        blueprint=bp,
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        sandbox=sandbox,
        llm=oracle_llm,  # type: ignore[arg-type]
        config=FactoryConfig(),
        verify_local_tests=True,
    )
    assert oracle_llm.calls == 1
    assert oracle_res.success is True, oracle_res.error

    ver_llm = _FastLLM(
        {
            "test_code": (
                "from mini import compute\n\n"
                "def test_sub():\n"
                "    assert compute(5, 2, op='sub') == 3\n"
            )
        }
    )
    ver_res = run_verifier_fast(
        repo_root=repo,
        base_commit=sha,
        repo_index=idx,
        blueprint=bp,
        task_spec=spec,
        instruction_md=spec.draft_instruction_md,
        sandbox=sandbox,
        llm=ver_llm,  # type: ignore[arg-type]
        config=FactoryConfig(),
        solution_patch=oracle_res.solution_patch,
        verify_local_tests=True,
    )
    assert ver_llm.calls == 1
    assert ver_res.success is True, ver_res.error
    assert ver_res.baseline_failed_as_expected is True
    assert ver_res.oracle_passed is True
