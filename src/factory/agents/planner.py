"""Stage 2 Feature Task Planner Agent with Controlled Variation Matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMRouter, _extract_json_object
from factory.models import (
    DifficultyLevel,
    EdgeProfile,
    RepoBlueprint,
    RepoIndex,
    SurfaceType,
    TaskSpec,
)
from factory.runtime.fs_tools import FileTimeTracker, build_filesystem_tools
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard
from factory.runtime.tool import ToolRegistry


class _TaskSpecBatch(BaseModel):
    tasks: list[TaskSpec] = Field(min_length=1)


def build_variation_matrix(count: int) -> list[dict[str, str]]:
    """Build deterministic diversity slots across surface, difficulty, and edge_profile."""
    surfaces = [s.value for s in SurfaceType]
    difficulties = [DifficultyLevel.MEDIUM.value, DifficultyLevel.HARD.value]
    edge_profiles = [e.value for e in EdgeProfile]
    slots: list[dict[str, str]] = []
    for i in range(count):
        slots.append(
            {
                "slot_index": str(i + 1),
                "surface": surfaces[i % len(surfaces)],
                "difficulty": difficulties[i % len(difficulties)],
                "edge_profile": edge_profiles[i % len(edge_profiles)],
            }
        )
    return slots


PLANNER_SYSTEM_PROMPT = """You are the Feature Task Planner Agent in a Coding Task Factory.
Given a verified `RepoBlueprint`, design realistic, non-trivial feature-development benchmark tasks
suitable for evaluating autonomous AI coding systems.

MANDATORY RULES:
1. Multi-layer grounding: Every task MUST extend an existing userflow from `repo_blueprint.json` and span
   at least 2 architectural layers (e.g., data model/state + core logic + CLI/API surface). Reject toy single-function tweaks.
2. Controlled Variation Matrix: Strictly follow the assigned `surface`, `difficulty` (`medium`=2-3 files, `hard`=4+ files),
   and `edge_profile` for each task slot.
   - Note: If the repo is a library or CLI without an HTTP server, `api_endpoint` means a public programmatic API method/interface.
3. Outcome-focused `draft_instruction_md`:
   - Specify exact behavioral contracts (CLI flags, public parameters, return/JSON shapes, exit codes/status codes, error messages, edge cases).
   - NEVER leak internal file paths to edit (like `src/pkg/foo.py`), internal private helper names, or test/grading hints.
   - All requirements must be 100% deterministic and offline-testable (no live network, no external API keys, no wall-clock timing).
4. You have read-only tools (`read_file`, `grep`, `glob`, `list_dir`, `symbol_lookup`) if you need to inspect public conventions before writing specs.
5. Output ONLY a JSON object with shape `{"tasks": [TaskSpec, ...]}`."""


TASK_BATCH_JSON_TEMPLATE = """{
  "tasks": [
    {
      "task_id": "short-kebab-slug",
      "title": "Descriptive Feature Title",
      "surface": "api_endpoint|cli_flag_or_subcommand|persistence_or_state_rule|workflow_or_validation_logic",
      "difficulty": "medium|hard",
      "edge_profile": "input_validation|idempotency_or_concurrency|backward_compatibility|error_recovery",
      "target_userflow": "Exact userflow name from blueprint",
      "target_seams": ["Seam 1"],
      "layers_touched": ["Layer 1", "Layer 2"],
      "summary": "1-2 sentence feature summary",
      "behavioral_requirements": ["Req 1", "Req 2", "Req 3"],
      "edge_cases": ["Edge case 1", "Edge case 2"],
      "regression_invariants": ["Invariant 1", "Invariant 2"],
      "acceptance_criteria": ["Criterion 1", "Criterion 2", "Criterion 3"],
      "draft_instruction_md": "Detailed, outcome-focused task specification with exact CLI/API contracts and ZERO internal file paths or test hints (>=160 chars).",
      "estimated_files_modified": 2
    }
  ]
}"""


def run_planner(
    *,
    repo_root: Path,
    repo_index: RepoIndex,
    blueprint: RepoBlueprint,
    llm: LLMRouter,
    config: FactoryConfig,
    num_tasks: int = 2,
    progress_cb: Callable[[str], None] | None = None,
) -> list[TaskSpec]:
    """Generate `num_tasks` diverse, multi-layer candidate feature TaskSpecs."""
    slots = build_variation_matrix(num_tasks)
    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.PLANNER, repo_root)
    full_registry = ToolRegistry(
        build_filesystem_tools(
            file_time=tracker,
            write_guard=guard,
            symbols=repo_index.symbols,
        )
    )
    loop = AgentLoop(
        llm=llm,
        full_registry=full_registry,
        role=AgentRole.PLANNER,
        workspace_root=repo_root,
        max_turns=min(config.default_max_turns, 5),
        doom_loop_threshold=config.doom_loop_threshold,
        compaction_char_threshold=config.compaction_char_threshold,
        model=config.model_for(is_planner=True),
        thinking_level=config.planner_thinking_level,
        progress_cb=progress_cb,
    )

    user_prompt = (
        f"Design {num_tasks} distinct feature-development task(s) for this repository.\n\n"
        f"=== CONTROLLED VARIATION MATRIX SLOTS ===\n{json.dumps(slots, indent=2)}\n\n"
        f"=== VERIFIED REPO BLUEPRINT ===\n{blueprint.model_dump_json(indent=2)}\n\n"
        "=== OUTPUT TEMPLATE ===\n"
        "Return ONLY a JSON object matching this exact template (use exact enum strings for surface/difficulty/edge_profile):\n"
        f"```json\n{TASK_BATCH_JSON_TEMPLATE}\n```"
    )
    res = loop.run(system_prompt=PLANNER_SYSTEM_PROMPT, user_prompt=user_prompt)
    return _parse_or_repair_tasks(raw_text=res.final_text, num_tasks=num_tasks, llm=llm, config=config)


def _parse_or_repair_tasks(
    *,
    raw_text: str,
    num_tasks: int,
    llm: LLMRouter,
    config: FactoryConfig,
) -> list[TaskSpec]:
    def _coerce(data: Any) -> list[TaskSpec]:
        batch = _TaskSpecBatch.model_validate(data)
        return batch.tasks[:num_tasks]

    current_text = raw_text
    last_err: Exception | None = None
    for _ in range(2):
        try:
            parsed = _extract_json_object(current_text)
            return _coerce(parsed)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_err = exc
            repair_prompt = (
                f"Fix your Planner output into valid JSON matching the exact template with {num_tasks} task(s).\n"
                f"Validation error:\n{str(exc)[:1800]}\n\n"
                f"Required template:\n{TASK_BATCH_JSON_TEMPLATE}\n\n"
                f"Previous output:\n{current_text[:10000]}"
            )
            data, resp = llm.complete_json(
                [LLMMessage(role="user", content=repair_prompt)],
                system=PLANNER_SYSTEM_PROMPT,
                model=config.model_for(is_planner=True),
                thinking_level=config.planner_thinking_level,
            )
            try:
                return _coerce(data)
            except ValidationError as exc2:
                last_err = exc2
                current_text = resp.text
    raise ValueError(f"Planner output could not be repaired into TaskSpecs: {last_err}")
