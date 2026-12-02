"""Stage 1 Read-Only Explorer Agent producing disk-verified repo_blueprint.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Callable, Callable

from pydantic import ValidationError

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMRouter, _extract_json_object
from factory.models import FileLineRef, RepoBlueprint, RepoIndex
from factory.runtime.fs_tools import FileTimeTracker, build_filesystem_tools
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard
from factory.runtime.tool import ToolRegistry


def verify_blueprint_citations(blueprint: RepoBlueprint, repo_root: Path) -> RepoBlueprint:
    """Verify every cited file:line reference in `blueprint` exists on disk within bounds."""
    root = repo_root.resolve()
    line_counts: dict[str, int] = {}
    errors: list[str] = []

    def _check_ref(ref: FileLineRef, label: str) -> None:
        rel = ref.file_path.replace("\\", "/").lstrip("./")
        fpath = root / rel
        if not fpath.is_file():
            errors.append(f"{label}: cited file does not exist on disk: `{rel}`")
            return
        if rel not in line_counts:
            line_counts[rel] = len(fpath.read_text(encoding="utf-8", errors="replace").splitlines())
        total = line_counts[rel]
        if ref.line < 1 or ref.line > max(1, total):
            errors.append(f"{label}: line {ref.line} out of bounds for `{rel}` (1..{total})")
        if ref.end_line is not None and (ref.end_line < ref.line or ref.end_line > max(1, total)):
            errors.append(
                f"{label}: end_line {ref.end_line} invalid for `{rel}` (line={ref.line}, total={total})"
            )

    for entity in blueprint.data_entities:
        for idx, ref in enumerate(entity.refs):
            _check_ref(ref, f"data_entity[{entity.name}].refs[{idx}]")

    for flow in blueprint.userflows:
        for idx, step in enumerate(flow.steps):
            _check_ref(step.ref, f"userflow[{flow.name}].steps[{idx}]")

    for seam in blueprint.extension_seams:
        _check_ref(seam.ref, f"extension_seam[{seam.name}].ref")

    return blueprint.model_copy(
        update={
            "citations_verified": len(errors) == 0,
            "verification_errors": errors,
        }
    )


def _format_index_brief(index: RepoIndex) -> str:
    """Summarize RepoIndex compactly without wasting prompt budget."""
    exported = [s for s in index.symbols if s.exported][:80]
    sym_lines = [
        f"- {s.file_path}:{s.start_line} [{s.kind.value}] {s.name}"
        + (f" ({s.signature})" if s.signature else "")
        for s in exported
    ]
    entry_lines = [
        f"- {e.file_path}:{e.line} [{e.kind}] {e.name}: {e.detail}"
        for e in index.entrypoints[:30]
    ]
    source_files = [
        f
        for f in index.files
        if f not in index.test_files
        and not f.startswith("docs/")
        and not f.startswith("examples/")
    ]
    return (
        f"Repo: {index.repo_source} @ {index.base_commit}\n"
        f"Languages: {', '.join(index.languages) or index.primary_language}\n"
        f"Runtime: {index.runtime_version or 'unspecified'} | Package Manager: {index.package_manager}\n"
        f"Test Framework: {index.test_framework} | Test Commands: {index.test_commands}\n"
        f"Schema Files ({len(index.schema_files)}): {index.schema_files[:20]}\n"
        f"Test Files ({len(index.test_files)}): {index.test_files[:25]}\n"
        f"Core Source Files ({len(source_files)}): {source_files[:80]}\n\n"
        f"Detected Entrypoints:\n" + ("\n".join(entry_lines) or "- (none detected statically)") + "\n\n"
        f"Top Exported Symbols:\n" + ("\n".join(sym_lines) or "- (none)")
    )


EXPLORER_SYSTEM_PROMPT = """You are the Read-Only Explorer Agent in a Coding Task Factory.
Your job is to deeply understand the target repository's data model, end-to-end userflows/dataflows,
test conventions, and natural extension seams by reading real source files with your read-only tools.

STRICT RULES:
1. You only have read-only tools (`read_file`, `grep`, `glob`, `list_dir`, `symbol_lookup`).
2. Do NOT guess line numbers or file paths. Always inspect files using `read_file` or `symbol_lookup` before citing `file_path` and `line`.
3. Be token- and turn-efficient: read 4-6 key core files (you can batch multiple `read_file` calls in one turn) within 4-6 turns, then emit the JSON immediately.
4. Trace 3 to 5 primary end-to-end userflows/dataflows across layers (e.g. Entrypoint -> Logic/Service -> Data Model/State -> Output/Side Effects).
5. Identify at least 2 concrete, natural extension seams where an engineer would add a new feature cleanly.
6. When done exploring, respond ONLY with a valid JSON object conforming to the requested RepoBlueprint template."""


BLUEPRINT_JSON_TEMPLATE = """{
  "repo_source": "<from index>",
  "base_commit": "<from index>",
  "summary": "Concise architectural summary of the repository",
  "architecture_layers": ["Layer 1", "Layer 2", "Layer 3"],
  "data_entities": [
    {
      "name": "EntityOrClassName",
      "purpose": "What state or model it represents",
      "fields_or_attributes": ["attr1", "attr2"],
      "refs": [{"file_path": "src/pkg/mod.py", "line": 42, "symbol": "EntityOrClassName"}]
    }
  ],
  "userflows": [
    {
      "name": "Primary Userflow Name",
      "trigger": "What initiates this flow",
      "outcome": "Observed output or side effect",
      "steps": [
        {
          "layer": "Entrypoint",
          "description": "What happens in this step",
          "ref": {"file_path": "src/pkg/entry.py", "line": 15, "symbol": "main"}
        },
        {
          "layer": "Core Logic",
          "description": "Next architectural hop",
          "ref": {"file_path": "src/pkg/core.py", "line": 88, "symbol": "process"}
        }
      ]
    }
  ],
  "extension_seams": [
    {
      "name": "Seam Name",
      "kind": "router|command_registry|middleware|hook|formatter|service",
      "description": "Where new features plug in naturally",
      "extension_pattern": "How engineers extend this seam",
      "ref": {"file_path": "src/pkg/core.py", "line": 120, "symbol": "Registry"}
    }
  ],
  "test_conventions": "Single string summarizing test runner, fixtures, and assertion style"
}"""


def run_explorer(
    *,
    repo_root: Path,
    repo_index: RepoIndex,
    llm: LLMRouter,
    config: FactoryConfig,
    progress_cb: Callable[[str], None] | None = None,
) -> RepoBlueprint:
    """Execute the Stage 1 Read-Only Explorer Agent and verify all disk citations."""
    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.EXPLORER, repo_root)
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
        role=AgentRole.EXPLORER,
        workspace_root=repo_root,
        max_turns=min(config.default_max_turns, 8),
        doom_loop_threshold=config.doom_loop_threshold,
        compaction_char_threshold=config.compaction_char_threshold,
        model=config.model_for(is_planner=False),
        thinking_level=config.explorer_thinking_level,
        progress_cb=progress_cb,
    )

    user_prompt = (
        "Analyze the following deterministically indexed repository and produce a verified `RepoBlueprint` JSON.\n\n"
        f"=== DETERMINISTIC REPO INDEX ===\n{_format_index_brief(repo_index)}\n\n"
        "=== INSTRUCTIONS ===\n"
        "1. Read the primary core library entrypoint, core data model/class files (ignore `examples/` and `docs/`), "
        "and 1-2 test files to observe exact conventions.\n"
        "2. Trace 3 to 5 primary end-to-end userflows/dataflows with exact 1-based `file_path` and `line` integers.\n"
        "3. Identify >=1 core `data_entities` and >=2 natural `extension_seams`.\n"
        "4. Output ONLY a single JSON object matching this EXACT template (all keys required, `test_conventions` MUST be a string):\n"
        f"```json\n{BLUEPRINT_JSON_TEMPLATE}\n```"
    )

    result = loop.run(system_prompt=EXPLORER_SYSTEM_PROMPT, user_prompt=user_prompt)
    blueprint = _parse_or_repair_blueprint(
        raw_text=result.final_text,
        repo_index=repo_index,
        llm=llm,
        config=config,
    )
    verified = verify_blueprint_citations(blueprint, repo_root)
    if not verified.citations_verified and verified.verification_errors:
        repair_prompt = (
            "Your RepoBlueprint JSON had disk citation verification errors:\n"
            + "\n".join(f"- {e}" for e in verified.verification_errors)
            + "\n\nCRITICAL: Preserve ALL existing `data_entities`, ALL `userflows` (must remain >=3), "
            "and ALL `extension_seams` (must remain >=2). Fix ONLY the invalid `file_path` or `line` numbers above "
            "and return the complete RepoBlueprint JSON object.\n\n"
            f"Previous JSON:\n{verified.model_dump_json(indent=2)}"
        )
        try:
            repaired_dict, _ = llm.complete_json(
                [LLMMessage(role="user", content=repair_prompt)],
                system=EXPLORER_SYSTEM_PROMPT,
                model=config.model_for(is_planner=False),
                thinking_level=config.explorer_thinking_level,
            )
            repaired_dict["repo_source"] = repo_index.repo_source
            repaired_dict["base_commit"] = repo_index.base_commit
            verified_repaired = verify_blueprint_citations(RepoBlueprint.model_validate(repaired_dict), repo_root)
            if len(verified_repaired.verification_errors) <= len(verified.verification_errors):
                verified = verified_repaired
        except Exception:
            pass

    return verified


def _parse_or_repair_blueprint(
    *,
    raw_text: str,
    repo_index: RepoIndex,
    llm: LLMRouter,
    config: FactoryConfig,
) -> RepoBlueprint:
    def _coerce(data: Any) -> RepoBlueprint:
        if isinstance(data, dict):
            data["repo_source"] = repo_index.repo_source
            data["base_commit"] = repo_index.base_commit
        return RepoBlueprint.model_validate(data)

    current_text = raw_text
    last_err: Exception | None = None
    for _ in range(2):
        try:
            parsed = _extract_json_object(current_text)
            return _coerce(parsed)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_err = exc
            repair_msg = (
                f"Fix your Explorer JSON so it strictly matches the template below.\n"
                f"Validation error:\n{str(exc)[:1800]}\n\n"
                f"Required template:\n{BLUEPRINT_JSON_TEMPLATE}\n\n"
                f"Set `repo_source`='{repo_index.repo_source}' and `base_commit`='{repo_index.base_commit}'. "
                f"Include >=3 `userflows` (each with `trigger`, `outcome`, >=2 `steps` with `ref: {{\"file_path\": ..., \"line\": <int>}}`), "
                f">=2 `extension_seams` (each with `kind`, `extension_pattern`, `ref`), >=1 `data_entities`, and string `test_conventions`.\n\n"
                f"Previous output:\n{current_text[:8000]}"
            )
            data, resp = llm.complete_json(
                [LLMMessage(role="user", content=repair_msg)],
                system=EXPLORER_SYSTEM_PROMPT,
                model=config.model_for(is_planner=False),
                thinking_level=config.explorer_thinking_level,
            )
            try:
                return _coerce(data)
            except ValidationError as exc2:
                last_err = exc2
                current_text = resp.text
    raise ValueError(f"Explorer output could not be repaired into RepoBlueprint: {last_err}")
