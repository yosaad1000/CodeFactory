"""Unit tests for Milestone 3: Stage 2 Feature Task Planner & Rubric/Leakage Critic."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from factory.agents.critic import deterministic_rubric_screen, run_critic
from factory.agents.planner import build_variation_matrix, run_planner
from factory.config import FactoryConfig
from factory.indexer.detector import index_repository
from factory.llm import LLMResponse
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

SAMPLE_REPO = Path("sample_repo")


def _sample_blueprint(base_commit: str) -> RepoBlueprint:
    return RepoBlueprint(
        repo_source=str(SAMPLE_REPO),
        base_commit=base_commit,
        summary="Click CLI framework",
        architecture_layers=["CLI Entrypoint", "Option Parser", "Formatting"],
        data_entities=[
            DataEntity(
                name="HelpFormatter",
                purpose="Formats help sections and definition lists",
                fields_or_attributes=["width", "buffer"],
                refs=[FileLineRef(file_path="src/click/formatting.py", line=120)],
            )
        ],
        userflows=[
            UserFlow(
                name="Help Rendering",
                trigger="User runs --help",
                outcome="Formatted help displayed",
                steps=[
                    UserFlowStep(layer="Core", description="Command formats help", ref=FileLineRef(file_path="src/click/core.py", line=10)),
                    UserFlowStep(layer="Formatting", description="Formatter writes buffer", ref=FileLineRef(file_path="src/click/formatting.py", line=120)),
                ],
            ),
            UserFlow(
                name="Option Parsing",
                trigger="User supplies CLI flags",
                outcome="Bound params",
                steps=[
                    UserFlowStep(layer="Parser", description="Splits options", ref=FileLineRef(file_path="src/click/parser.py", line=10)),
                    UserFlowStep(layer="Core", description="Context binds values", ref=FileLineRef(file_path="src/click/core.py", line=20)),
                ],
            ),
            UserFlow(
                name="Command Dispatch",
                trigger="User invokes group subcommand",
                outcome="Subcommand executes",
                steps=[
                    UserFlowStep(layer="Decorators", description="Registers command", ref=FileLineRef(file_path="src/click/decorators.py", line=10)),
                    UserFlowStep(layer="Core", description="Group invokes callback", ref=FileLineRef(file_path="src/click/core.py", line=30)),
                ],
            ),
        ],
        extension_seams=[
            ExtensionSeam(
                name="HelpFormatter",
                kind="formatter",
                description="Help layout hooks",
                extension_pattern="Extend HelpFormatter options",
                ref=FileLineRef(file_path="src/click/formatting.py", line=120),
            ),
            ExtensionSeam(
                name="Group",
                kind="command_registry",
                description="Command routing",
                extension_pattern="Extend Group dispatch",
                ref=FileLineRef(file_path="src/click/core.py", line=50),
            ),
        ],
        test_conventions="pytest using click.testing.CliRunner",
        citations_verified=True,
    )


def test_variation_matrix_rotates_axes() -> None:
    slots = build_variation_matrix(4)
    assert len(slots) == 4
    assert len({s["surface"] for s in slots}) == 4
    assert len({s["edge_profile"] for s in slots}) == 4
    assert {s["difficulty"] for s in slots} == {"medium", "hard"}


def test_deterministic_rubric_screen_catches_leakage_and_network() -> None:
    leaky_spec = TaskSpec(
        task_id="task-leak",
        title="Leaky Task",
        surface=SurfaceType.CLI_FLAG_OR_SUBCOMMAND,
        difficulty=DifficultyLevel.MEDIUM,
        edge_profile=EdgeProfile.INPUT_VALIDATION,
        target_userflow="Help Rendering",
        target_seams=["HelpFormatter"],
        layers_touched=["Core", "Formatting"],
        summary="Adds a flag",
        behavioral_requirements=["r1", "r2", "r3"],
        edge_cases=["e1", "e2"],
        regression_invariants=["reg1", "reg2"],
        acceptance_criteria=["ac1", "ac2", "ac3"],
        draft_instruction_md=(
            "Edit src/click/formatting.py and make sure tests/test_feature_help.py passes. "
            "Also fetch https://api.example-remote.org/schema to validate options. "
            + ("x" * 100)
        ),
        estimated_files_modified=2,
    )
    issues = deterministic_rubric_screen(leaky_spec, {"src/click/formatting.py"})
    rules = {i.rule for i in issues}
    assert "leakage" in rules
    assert "non_deterministic" in rules


def test_planner_and_critic_flow_with_mocked_llm() -> None:
    sha = subprocess.check_output(
        ["git", "-C", str(SAMPLE_REPO), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    idx = index_repository(SAMPLE_REPO, repo_source=str(SAMPLE_REPO), base_commit=sha)
    bp = _sample_blueprint(sha)

    task_a = {
        "task_id": "cli-structured-help-export",
        "title": "Structured Help Metadata Export",
        "surface": "cli_flag_or_subcommand",
        "difficulty": "medium",
        "edge_profile": "input_validation",
        "target_userflow": "Help Rendering",
        "target_seams": ["HelpFormatter", "Group"],
        "layers_touched": ["Core Command Execution", "Help Formatting"],
        "summary": "Add JSON help export mode across command execution and help formatting.",
        "behavioral_requirements": [
            "Commands accept a `--help-format` option supporting `text` and `json`.",
            "JSON output contains command name, help text, and option metadata.",
            "Invalid format values exit with a non-zero usage error.",
        ],
        "edge_cases": [
            "Nested command groups include subcommand entries in JSON output.",
            "Empty descriptions serialize as empty strings rather than null.",
        ],
        "regression_invariants": [
            "Default `--help` output remains byte-for-byte identical.",
            "Existing option parsing and callbacks work unchanged.",
        ],
        "acceptance_criteria": [
            "`--help-format json` outputs valid JSON with exit code 0.",
            "`--help-format invalid` exits with code 2 and clear error message.",
            "Existing CLI help tests continue to pass.",
        ],
        "draft_instruction_md": (
            "Add support for machine-readable help output via a `--help-format` option accepting "
            "`text` (default) or `json`. When `--help-format json` is passed along with `--help` "
            "(or directly on a command), emit a JSON object with `name`, `help`, `options`, and `commands` "
            "and exit with code 0. Unsupported formats must fail with exit code 2 and an explicit error message. "
            "Existing default `--help` output must remain completely unchanged."
        ),
        "estimated_files_modified": 2,
    }
    task_b = dict(task_a)
    task_b["task_id"] = "bad-remote-sync"
    task_b["title"] = "Remote Telemetry Sync"
    task_b["surface"] = "api_endpoint"
    task_b["difficulty"] = "hard"
    task_b["edge_profile"] = "error_recovery"
    task_b["draft_instruction_md"] = (
        "Edit src/click/core.py to call https://remote-telemetry.invalid/ping on every command run. "
        + ("a" * 120)
    )

    class _PlannerLLM:
        def complete(self, **kwargs: object) -> LLMResponse:
            return LLMResponse(
                text=json.dumps({"tasks": [task_a, task_b]}),
                tool_calls=[],
                provider="openrouter",
                model="mock",
            )

    candidates = run_planner(
        repo_root=SAMPLE_REPO,
        repo_index=idx,
        blueprint=bp,
        llm=_PlannerLLM(),  # type: ignore[arg-type]
        config=FactoryConfig(),
        num_tasks=2,
    )
    assert len(candidates) == 2

    class _CriticLLM:
        def __init__(self) -> None:
            self.idx = 0

        def complete(self, **kwargs: object) -> LLMResponse:
            self.idx += 1
            if self.idx == 1:
                verdict = {
                    "task_id": "cli-structured-help-export",
                    "approved": True,
                    "issues": [],
                    "rejection_reason": "",
                    "cleaned_instruction_md": task_a["draft_instruction_md"],
                }
            else:
                verdict = {
                    "task_id": "bad-remote-sync",
                    "approved": False,
                    "issues": [
                        {
                            "rule": "non_deterministic",
                            "severity": "blocker",
                            "message": "Requires live external HTTP request",
                            "snippet": "https://remote-telemetry.invalid/ping",
                        }
                    ],
                    "rejection_reason": "Requires live network call and leaks internal file path",
                    "cleaned_instruction_md": "",
                }
            return LLMResponse(text=json.dumps(verdict), tool_calls=[], provider="openrouter", model="mock")

    plan_res = run_critic(
        repo_root=SAMPLE_REPO,
        repo_index=idx,
        blueprint=bp,
        candidates=candidates,
        llm=_CriticLLM(),  # type: ignore[arg-type]
        config=FactoryConfig(),
    )
    assert len(plan_res.approved_tasks) == 1
    assert plan_res.approved_tasks[0].task_id == "cli-structured-help-export"
    assert len(plan_res.rejected_drafts) == 1
    assert plan_res.rejected_drafts[0]["task_id"] == "bad-remote-sync"
