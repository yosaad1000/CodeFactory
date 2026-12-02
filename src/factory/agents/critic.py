"""Stage 2 Rubric & Leakage Critic Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMRouter, _extract_json_object
from factory.models import (
    CriticIssue,
    CriticVerdict,
    RepoBlueprint,
    RepoIndex,
    TaskPlanningResult,
    TaskSpec,
)
from factory.runtime.fs_tools import FileTimeTracker, build_filesystem_tools
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard
from factory.runtime.tool import ToolRegistry

_INTERNAL_PATH_RE = re.compile(
    r"(?:src/[A-Za-z0-9_./-]+|tests/test_[A-Za-z0-9_.-]+|solve\.sh|reward\.txt|reward\.json|test_feature_)"
)
_NETWORK_LEAK_RE = re.compile(
    r"\b(?:https?://(?!example\.com|localhost|127\.0\.0\.1)|live api|external api key|openai_api_key|anthropic_api_key)\b",
    re.IGNORECASE,
)


def deterministic_rubric_screen(spec: TaskSpec, known_files: set[str]) -> list[CriticIssue]:
    """Run zero-token deterministic checks for leakage, scope, and offline determinism."""
    issues: list[CriticIssue] = []
    instr = spec.draft_instruction_md

    if len(spec.layers_touched) < 2 or spec.estimated_files_modified < 2:
        issues.append(
            CriticIssue(
                rule="scope",
                severity="blocker",
                message="Task must span >=2 architectural layers and touch >=2 files.",
            )
        )

    for match in _INTERNAL_PATH_RE.finditer(instr):
        issues.append(
            CriticIssue(
                rule="leakage",
                severity="blocker",
                message=f"Instruction leaks internal file or grading artifact `{match.group(0)}`.",
                snippet=match.group(0),
            )
        )

    # Check if any exact internal repo file path (e.g. `click/formatting.py` or `pkg/core.py`) appears
    for rel in known_files:
        if len(rel) > 6 and "/" in rel and not rel.startswith("docs/") and rel in instr:
            issues.append(
                CriticIssue(
                    rule="leakage",
                    severity="blocker",
                    message=f"Instruction leaks internal repository path `{rel}`.",
                    snippet=rel,
                )
            )

    if net := _NETWORK_LEAK_RE.search(instr):
        issues.append(
            CriticIssue(
                rule="non_deterministic",
                severity="blocker",
                message=f"Instruction appears to require live network/API key: `{net.group(0)}`.",
                snippet=net.group(0),
            )
        )

    if len(instr.strip()) < 150:
        issues.append(
            CriticIssue(
                rule="clarity",
                severity="blocker",
                message="Instruction is too brief to specify unambiguous behavioral contracts and edge cases.",
            )
        )

    return issues


CRITIC_SYSTEM_PROMPT = """You are the Rubric & Leakage Critic Agent in a Coding Task Factory.
Audit the candidate `TaskSpec` and `draft_instruction_md` against strict benchmark quality rules:
1. Outcome-focused, zero leakage:
   - `cleaned_instruction_md` MUST specify exact behavioral contracts (CLI flags, public API args/returns, HTTP codes, JSON fields, edge cases, error handling).
   - It MUST NOT leak internal file paths to edit, private function/helper names to create, or hints about the grading test suite.
2. Zero hidden assumptions:
   - Every requirement that a black-box test will assert must be explicitly specified or follow documented repo conventions.
3. Deterministic & offline:
   - Reject any task requiring live internet calls, external API keys, or non-deterministic randomness/wall-clock timing.
4. Multi-layer non-triviality:
   - Reject toy single-function tweaks.

If the task concept is strong and offline/multi-layer, you MAY scrub minor internal path/symbol leaks and produce a clean `cleaned_instruction_md` with `approved: true`.
If the task is fundamentally non-deterministic, toy, or contradictory, set `approved: false` and explain `rejection_reason`.
Output ONLY a valid JSON object matching the `CriticVerdict` schema."""


CRITIC_JSON_TEMPLATE = """{
  "task_id": "<task_id>",
  "approved": true,
  "issues": [
    {
      "rule": "leakage|hidden_assumption|non_deterministic|scope|clarity",
      "severity": "blocker|warning",
      "message": "Description of finding",
      "snippet": "Optional quoted excerpt"
    }
  ],
  "rejection_reason": "",
  "cleaned_instruction_md": "Full scrubbed, outcome-focused instruction.md text when approved=true"
}"""


def run_critic(
    *,
    repo_root: Path,
    repo_index: RepoIndex,
    blueprint: RepoBlueprint,
    candidates: list[TaskSpec],
    llm: LLMRouter,
    config: FactoryConfig,
    progress_cb: Callable[[str], None] | None = None,
) -> TaskPlanningResult:
    """Audit all candidate TaskSpecs and return approved tasks + rejection log."""
    known_files = set(repo_index.files)
    approved_tasks: list[TaskSpec] = []
    verdicts: list[CriticVerdict] = []
    rejected_drafts: list[dict[str, Any]] = []

    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.CRITIC, repo_root)
    full_registry = ToolRegistry(
        build_filesystem_tools(
            file_time=tracker,
            write_guard=guard,
            symbols=repo_index.symbols,
        )
    )

    for spec in candidates:
        static_issues = deterministic_rubric_screen(spec, known_files)

        loop = AgentLoop(
            llm=llm,
            full_registry=full_registry,
            role=AgentRole.CRITIC,
            workspace_root=repo_root,
            max_turns=min(config.default_max_turns, 4),
            doom_loop_threshold=config.doom_loop_threshold,
            compaction_char_threshold=config.compaction_char_threshold,
            model=config.model_for(is_planner=False),
            thinking_level=config.critic_thinking_level,
            progress_cb=progress_cb,
        )
        user_prompt = (
            f"Audit candidate task `{spec.task_id}` against the rubric.\n\n"
            f"=== STATIC PRE-SCREEN FINDINGS ===\n"
            f"{json.dumps([i.model_dump() for i in static_issues], indent=2)}\n\n"
            f"=== CANDIDATE TASK SPEC ===\n{spec.model_dump_json(indent=2)}\n\n"
            f"=== REPO TEST CONVENTIONS ===\n{blueprint.test_conventions}\n\n"
            f"Output ONLY JSON matching this template:\n```json\n{CRITIC_JSON_TEMPLATE}\n```"
        )
        res = loop.run(system_prompt=CRITIC_SYSTEM_PROMPT, user_prompt=user_prompt)
        verdict = _parse_verdict(res.final_text, spec, llm, config)

        # Re-run deterministic leakage screen on cleaned_instruction_md!
        if verdict.approved:
            cleaned_spec = spec.model_copy(
                update={"draft_instruction_md": verdict.cleaned_instruction_md or spec.draft_instruction_md}
            )
            post_issues = [
                i for i in deterministic_rubric_screen(cleaned_spec, known_files)
                if i.severity == "blocker"
            ]
            if post_issues:
                verdict = verdict.model_copy(
                    update={
                        "approved": False,
                        "issues": verdict.issues + post_issues,
                        "rejection_reason": "; ".join(i.message for i in post_issues),
                    }
                )

        verdicts.append(verdict)
        if verdict.approved:
            final_spec = spec.model_copy(
                update={"draft_instruction_md": verdict.cleaned_instruction_md or spec.draft_instruction_md}
            )
            approved_tasks.append(final_spec)
        else:
            rejected_drafts.append(
                {
                    "task_id": spec.task_id,
                    "title": spec.title,
                    "rejection_reason": verdict.rejection_reason
                    or "; ".join(i.message for i in verdict.issues),
                    "issues": [i.model_dump() for i in verdict.issues],
                }
            )

    return TaskPlanningResult(
        approved_tasks=approved_tasks,
        verdicts=verdicts,
        rejected_drafts=rejected_drafts,
    )


def _parse_verdict(raw_text: str, spec: TaskSpec, llm: LLMRouter, config: FactoryConfig) -> CriticVerdict:
    def _coerce(data: Any) -> CriticVerdict:
        if isinstance(data, dict):
            data["task_id"] = spec.task_id
        return CriticVerdict.model_validate(data)

    try:
        return _coerce(_extract_json_object(raw_text))
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        data, _ = llm.complete_json(
            [
                LLMMessage(
                    role="user",
                    content=(
                        f"Fix your CriticVerdict JSON for task `{spec.task_id}`.\nError: {exc}\n\n"
                        f"Required template:\n{CRITIC_JSON_TEMPLATE}\n\n"
                        f"Previous output:\n{raw_text[:8000]}"
                    ),
                )
            ],
            system=CRITIC_SYSTEM_PROMPT,
            model=config.model_for(is_planner=False),
            thinking_level=config.critic_thinking_level,
        )
        return _coerce(data)
