"""Unit and integration-smoke tests for Milestone 2: Stage 1 Deterministic Indexer & Explorer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from factory.config import FactoryConfig
from factory.indexer.detector import index_repository
from factory.llm import LLMResponse, ToolCall
from factory.models import (
    DataEntity,
    ExtensionSeam,
    FileLineRef,
    RepoBlueprint,
    UserFlow,
    UserFlowStep,
)
from factory.agents.explorer import run_explorer, verify_blueprint_citations


SAMPLE_REPO = Path("sample_repo")


def test_deterministic_indexer_on_sample_repo() -> None:
    sha = subprocess.check_output(
        ["git", "-C", str(SAMPLE_REPO), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    idx = index_repository(SAMPLE_REPO, repo_source=str(SAMPLE_REPO), base_commit=sha)
    assert idx.primary_language == "Python"
    assert idx.package_manager == "uv"
    assert idx.test_framework == "pytest"
    assert idx.file_count > 20
    assert all(".git/" not in f and "__pycache__" not in f for f in idx.files)
    assert any(f.startswith("tests/") for f in idx.test_files)

    sym_names = {s.name for s in idx.symbols}
    assert "HelpFormatter" in sym_names
    assert "Command" in sym_names or "BaseCommand" in sym_names or "Group" in sym_names


def test_verify_blueprint_citations_detects_bad_paths_and_lines() -> None:
    bp = RepoBlueprint(
        repo_source="sample_repo",
        base_commit="HEAD",
        summary="Click CLI toolkit",
        architecture_layers=["CLI Entrypoint", "Core Formatting"],
        data_entities=[
            DataEntity(
                name="HelpFormatter",
                purpose="Formats help text",
                fields_or_attributes=["width", "buffer"],
                refs=[FileLineRef(file_path="src/click/formatting.py", line=10)],
            )
        ],
        userflows=[
            UserFlow(
                name="f1",
                trigger="t",
                outcome="o",
                steps=[
                    UserFlowStep(layer="a", description="d1", ref=FileLineRef(file_path="src/click/formatting.py", line=1)),
                    UserFlowStep(layer="b", description="d2", ref=FileLineRef(file_path="src/click/nonexistent.py", line=5)),
                ],
            ),
            UserFlow(
                name="f2",
                trigger="t",
                outcome="o",
                steps=[
                    UserFlowStep(layer="a", description="d1", ref=FileLineRef(file_path="src/click/core.py", line=1)),
                    UserFlowStep(layer="b", description="d2", ref=FileLineRef(file_path="src/click/core.py", line=999999)),
                ],
            ),
            UserFlow(
                name="f3",
                trigger="t",
                outcome="o",
                steps=[
                    UserFlowStep(layer="a", description="d1", ref=FileLineRef(file_path="src/click/core.py", line=1)),
                    UserFlowStep(layer="b", description="d2", ref=FileLineRef(file_path="src/click/core.py", line=2)),
                ],
            ),
        ],
        extension_seams=[
            ExtensionSeam(
                name="s1",
                kind="formatter",
                description="d",
                extension_pattern="p",
                ref=FileLineRef(file_path="src/click/formatting.py", line=10),
            ),
            ExtensionSeam(
                name="s2",
                kind="command",
                description="d",
                extension_pattern="p",
                ref=FileLineRef(file_path="src/click/core.py", line=10),
            ),
        ],
        test_conventions="pytest with CliRunner",
    )
    checked = verify_blueprint_citations(bp, SAMPLE_REPO)
    assert checked.citations_verified is False
    assert len(checked.verification_errors) == 2
    assert any("nonexistent.py" in e for e in checked.verification_errors)
    assert any("999999" in e for e in checked.verification_errors)


def test_explorer_agent_reads_files_and_verifies_citations() -> None:
    sha = subprocess.check_output(
        ["git", "-C", str(SAMPLE_REPO), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    idx = index_repository(SAMPLE_REPO, repo_source=str(SAMPLE_REPO), base_commit=sha)

    valid_payload = {
        "repo_source": idx.repo_source,
        "base_commit": idx.base_commit,
        "summary": "Click composable CLI toolkit",
        "architecture_layers": ["CLI Decorators", "Core Command Execution", "Help Formatting"],
        "data_entities": [
            {
                "name": "HelpFormatter",
                "purpose": "Buffers formatted CLI help output",
                "fields_or_attributes": ["width", "indent_increment", "buffer"],
                "refs": [{"file_path": "src/click/formatting.py", "line": 120, "symbol": "HelpFormatter"}],
            }
        ],
        "userflows": [
            {
                "name": "CLI Help Rendering",
                "trigger": "User passes --help",
                "outcome": "Formatted help printed to stdout",
                "steps": [
                    {"layer": "Core", "description": "Command formats help", "ref": {"file_path": "src/click/core.py", "line": 10}},
                    {"layer": "Formatting", "description": "HelpFormatter writes dl", "ref": {"file_path": "src/click/formatting.py", "line": 120}},
                ],
            },
            {
                "name": "Option Parsing",
                "trigger": "CLI args passed",
                "outcome": "Params bound to Context",
                "steps": [
                    {"layer": "Parser", "description": "Tokenizes args", "ref": {"file_path": "src/click/parser.py", "line": 10}},
                    {"layer": "Core", "description": "Context stores params", "ref": {"file_path": "src/click/core.py", "line": 20}},
                ],
            },
            {
                "name": "Command Dispatch",
                "trigger": "Group invokes subcommand",
                "outcome": "Callback runs",
                "steps": [
                    {"layer": "Decorators", "description": "Registers command", "ref": {"file_path": "src/click/decorators.py", "line": 10}},
                    {"layer": "Core", "description": "Group resolves command", "ref": {"file_path": "src/click/core.py", "line": 30}},
                ],
            },
        ],
        "extension_seams": [
            {
                "name": "HelpFormatter methods",
                "kind": "formatter",
                "description": "Custom formatting hooks",
                "extension_pattern": "Add options or callbacks on HelpFormatter",
                "ref": {"file_path": "src/click/formatting.py", "line": 120},
            },
            {
                "name": "Command / Group hooks",
                "kind": "command_registry",
                "description": "Command execution lifecycle",
                "extension_pattern": "Extend Command/Group options and invoke",
                "ref": {"file_path": "src/click/core.py", "line": 50},
            },
        ],
        "test_conventions": "pytest tests using CliRunner in tests/",
    }

    class _ScriptedExplorerLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, **kwargs: object) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="read_file",
                            arguments={"path": "src/click/formatting.py", "offset": 1, "limit": 20},
                        )
                    ],
                    provider="openrouter",
                    model="mock",
                )
            return LLMResponse(
                text=json.dumps(valid_payload),
                tool_calls=[],
                provider="openrouter",
                model="mock",
            )

    bp = run_explorer(
        repo_root=SAMPLE_REPO,
        repo_index=idx,
        llm=_ScriptedExplorerLLM(),  # type: ignore[arg-type]
        config=FactoryConfig(),
    )
    assert bp.citations_verified is True
    assert bp.verification_errors == []
    assert len(bp.userflows) == 3
