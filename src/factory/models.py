"""Pydantic v2 domain models for the 5-stage Coding Task Factory pipeline."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator, model_validator


class SymbolKind(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    CONSTANT = "constant"
    ROUTE = "route"
    COMMAND = "command"


class SymbolInfo(BaseModel):
    """Extracted symbol definition in a source file."""

    name: str
    kind: SymbolKind
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str | None = None
    parent: str | None = None
    exported: bool = False


class EntrypointInfo(BaseModel):
    """Detected CLI, HTTP, or library entrypoint."""

    name: str
    kind: str  # "cli", "http_route", "module_export", "script"
    file_path: str
    line: int = Field(ge=1)
    detail: str = ""


class RepoIndex(BaseModel):
    """Stage 1 deterministic repository index (zero LLM tokens)."""

    repo_source: str
    base_commit: str
    languages: list[str] = Field(default_factory=list)
    primary_language: str = "unknown"
    runtime_version: str = ""
    package_manager: str = "unknown"
    install_commands: list[str] = Field(default_factory=list)
    build_commands: list[str] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    test_framework: str = "unknown"
    file_count: int = 0
    files: list[str] = Field(default_factory=list)
    schema_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    entrypoints: list[EntrypointInfo] = Field(default_factory=list)
    symbols: list[SymbolInfo] = Field(default_factory=list)
    indexer_backend: str = "git_ls_files"


class FileLineRef(BaseModel):
    """Disk-verifiable file:line citation."""

    file_path: str
    line: int = Field(ge=1)
    end_line: int | None = Field(default=None, ge=1)
    symbol: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            # Parse "path/to/file.py:120" or "path/to/file.py:120-140"
            m = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", value.strip())
            if m:
                return {
                    "file_path": m.group(1),
                    "line": int(m.group(2)),
                    "end_line": int(m.group(3)) if m.group(3) else None,
                }
            return {"file_path": value.strip(), "line": 1}
        if isinstance(value, dict):
            data = dict(value)
            if "file_path" not in data:
                for alt in ("file", "path", "location"):
                    if alt in data and isinstance(data[alt], str):
                        if ":" in data[alt] and "line" not in data:
                            return cls._coerce_shorthand(data[alt])
                        data["file_path"] = data[alt]
                        break
            if "line" not in data and "start_line" in data:
                data["line"] = data["start_line"]
            return data
        return value

    @field_validator("file_path")
    @classmethod
    def _normalize_slash(cls, v: str) -> str:
        return v.replace("\\", "/").lstrip("./")


class DataEntity(BaseModel):
    """Core data model / state structure in the repository."""

    name: str
    purpose: str
    fields_or_attributes: list[str] = Field(default_factory=list)
    refs: list[FileLineRef] = Field(min_length=1)


class UserFlowStep(BaseModel):
    """One architectural hop inside a userflow or dataflow."""

    layer: str  # e.g. "entrypoint", "service", "persistence", "output"
    description: str
    ref: FileLineRef


class UserFlow(BaseModel):
    """End-to-end userflow or dataflow across repository layers."""

    name: str
    trigger: str
    outcome: str
    steps: list[UserFlowStep] = Field(min_length=2)


class ExtensionSeam(BaseModel):
    """Natural architectural seam where a feature can be cleanly added."""

    name: str
    kind: str  # e.g. "router", "command_registry", "middleware", "hook", "formatter", "service"
    description: str
    extension_pattern: str
    ref: FileLineRef


class RepoBlueprint(BaseModel):
    """Stage 1 Read-Only Explorer output validated against disk."""

    repo_source: str
    base_commit: str
    summary: str
    architecture_layers: list[str] = Field(min_length=2)
    data_entities: list[DataEntity] = Field(min_length=1)
    userflows: list[UserFlow] = Field(min_length=3)
    extension_seams: list[ExtensionSeam] = Field(min_length=2)
    test_conventions: str
    citations_verified: bool = False
    verification_errors: list[str] = Field(default_factory=list)

    @field_validator("test_conventions", mode="before")
    @classmethod
    def _coerce_test_conventions(cls, v: Any) -> str:
        if isinstance(v, (dict, list)):
            return json.dumps(v)
        return str(v)


class SurfaceType(str, Enum):
    API_ENDPOINT = "api_endpoint"
    CLI_FLAG_OR_SUBCOMMAND = "cli_flag_or_subcommand"
    PERSISTENCE_OR_STATE_RULE = "persistence_or_state_rule"
    WORKFLOW_OR_VALIDATION_LOGIC = "workflow_or_validation_logic"


class DifficultyLevel(str, Enum):
    MEDIUM = "medium"
    HARD = "hard"


class EdgeProfile(str, Enum):
    INPUT_VALIDATION = "input_validation"
    IDEMPOTENCY_OR_CONCURRENCY = "idempotency_or_concurrency"
    BACKWARD_COMPATIBILITY = "backward_compatibility"
    ERROR_RECOVERY = "error_recovery"


class TaskSpec(BaseModel):
    """Stage 2 candidate feature-development task specification."""

    task_id: str
    title: str
    surface: SurfaceType
    difficulty: DifficultyLevel
    edge_profile: EdgeProfile
    target_userflow: str
    target_seams: list[str] = Field(min_length=1)
    layers_touched: list[str] = Field(min_length=2)
    summary: str
    behavioral_requirements: list[str] = Field(min_length=3)
    edge_cases: list[str] = Field(min_length=2)
    regression_invariants: list[str] = Field(min_length=2)
    acceptance_criteria: list[str] = Field(min_length=3)
    draft_instruction_md: str
    estimated_files_modified: int = Field(ge=2)


class CriticIssue(BaseModel):
    """Audit finding raised by the Rubric & Leakage Critic."""

    rule: str  # "leakage", "hidden_assumption", "non_deterministic", "scope", "clarity"
    severity: str  # "blocker", "warning"
    message: str
    snippet: str = ""


class CriticVerdict(BaseModel):
    """Stage 2 Critic verdict for a single candidate task."""

    task_id: str
    approved: bool
    issues: list[CriticIssue] = Field(default_factory=list)
    rejection_reason: str = ""
    cleaned_instruction_md: str = ""


class TaskPlanningResult(BaseModel):
    """Combined Stage 2 output with approved tasks and rejected draft audit log."""

    approved_tasks: list[TaskSpec] = Field(default_factory=list)
    verdicts: list[CriticVerdict] = Field(default_factory=list)
    rejected_drafts: list[dict[str, Any]] = Field(default_factory=list)


class OracleSynthesisResult(BaseModel):
    """Stage 3 Oracle Builder output."""

    task_id: str
    success: bool
    solution_patch: str = ""
    changed_files: list[str] = Field(default_factory=list)
    test_command_used: str = ""
    test_output_excerpt: str = ""
    turns_used: int = 0
    error: str = ""


class VerifierSynthesisResult(BaseModel):
    """Stage 3 Behavioral Verifier Writer output."""

    task_id: str
    success: bool
    test_files: dict[str, str] = Field(default_factory=dict)  # rel_path -> content
    blackbox_violations: list[str] = Field(default_factory=list)
    baseline_failed_as_expected: bool = False
    oracle_passed: bool = False
    turns_used: int = 0
    error: str = ""


class SynthesisBundle(BaseModel):
    """Combined Stage 3 synthesis artifacts for a task."""

    task_spec: TaskSpec
    instruction_md: str
    oracle: OracleSynthesisResult
    verifier: VerifierSynthesisResult


class HarborPackageResult(BaseModel):
    """Stage 4 compiled Harbor task package summary."""

    task_id: str
    task_slug: str
    package_dir: str
    files_written: list[str] = Field(default_factory=list)
    base_commit: str


class GateCheckResult(BaseModel):
    """Single deterministic validation gate check."""

    name: str
    passed: bool
    detail: str = ""
    duration_sec: float = 0.0


class TaskValidationEvidence(BaseModel):
    """Stage 5 validation evidence for one generated Harbor task package."""

    task_id: str
    task_slug: str
    package_dir: str
    overall_passed: bool
    gates: list[GateCheckResult] = Field(default_factory=list)
    reward_txt_value: str = ""
    reward_json: dict[str, Any] = Field(default_factory=dict)


class LLMUsageStats(BaseModel):
    """LLM provider usage, cache efficiency, and estimated spend telemetry."""

    provider: str = "anthropic"
    worker_model: str = "claude-sonnet-4-6"
    planner_model: str = "claude-sonnet-4-6"
    total_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    thought_tokens: int = 0
    estimated_cost_usd: float = 0.0
    errors: list[str] = Field(default_factory=list)


class EvidenceReport(BaseModel):
    """Auditable Stage 5 end-to-end pipeline report."""

    run_id: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    repo_source: str
    base_commit: str
    repo_summary: str = ""
    tasks_requested: int = 0
    tasks_proposed: int = 0
    tasks_approved: int = 0
    tasks_synthesized: int = 0
    tasks_validated_passed: int = 0
    rejected_drafts: list[dict[str, Any]] = Field(default_factory=list)
    task_evidences: list[TaskValidationEvidence] = Field(default_factory=list)
    llm_usage: LLMUsageStats = Field(default_factory=LLMUsageStats)
