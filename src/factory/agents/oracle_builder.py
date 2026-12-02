"""Stage 3 Oracle Builder Agent running inside an isolated git worktree."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMRouter, _extract_json_object


def _parse_oracle_fast_output(raw_text: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Parse `<edit path="..."><old>...</old><new>...</new></edit>` XML or JSON fallback."""
    edit_pat = re.compile(
        r'<edit\s+path=["\']([^"\']+)["\']>\s*<old>(.*?)</old>\s*<new>(.*?)</new>\s*</edit>',
        re.DOTALL,
    )
    xml_edits: list[dict[str, str]] = []
    for path, old_s, new_s in edit_pat.findall(raw_text):
        xml_edits.append(
            {
                "path": path.strip(),
                "old_string": old_s.strip("\r\n"),
                "new_string": new_s.strip("\r\n"),
            }
        )
    file_pat = re.compile(r'<file\s+path=["\']([^"\']+)["\']>\s*(.*?)\s*</file>', re.DOTALL)
    xml_files = {p.strip(): c for p, c in file_pat.findall(raw_text)}
    if xml_edits or xml_files:
        return xml_edits, xml_files

    try:
        data: Any = _extract_json_object(raw_text)
        if isinstance(data, dict):
            edits = data.get("edits") or data.get("changes") or []
            new_files = data.get("new_files") or {}
            return list(edits), dict(new_files) if isinstance(new_files, dict) else {}
    except Exception:
        pass
    return [], {}
from factory.models import OracleSynthesisResult, RepoBlueprint, RepoIndex, TaskSpec
from factory.runtime.fs_tools import FileTimeTracker, apply_edit, build_filesystem_tools
from factory.runtime.git_sandbox import GitSandbox
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard
from factory.runtime.shell_tools import build_shell_tool, build_workspace_env
from factory.runtime.tool import ToolRegistry


ORACLE_SYSTEM_PROMPT = """You are the Oracle Reference Implementation Builder in a Coding Task Factory.
You are working inside an isolated git worktree checked out at the repository's pinned base commit.

YOUR OBJECTIVE:
Implement the requested feature cleanly and idiomatic to the repository so that:
1. Every behavioral requirement and edge case in `instruction.md` is satisfied.
2. Existing regression tests continue to pass without modification.

RULES:
- Always `read_file` before calling `edit_file` or overwriting an existing file (`FileTime` guard).
- You CANNOT modify existing test files. Focus exclusively on implementing the feature in source modules.
- Run the repository's test suite using `run_command` to verify your changes before finishing.
- Do NOT leave temporary scratch files or debug prints behind.
- When tests pass and implementation is complete, summarize the files modified and test results."""


def _pick_test_command(repo_index: RepoIndex, worktree_path: Path) -> str:
    """Choose a runnable test command inside the worktree."""
    if repo_index.primary_language == "Python" or repo_index.test_framework == "pytest":
        if repo_index.test_framework == "unittest":
            return f'"{sys.executable}" -m unittest discover'
        return f'"{sys.executable}" -m pytest'
    if repo_index.test_commands:
        return repo_index.test_commands[0]
    return "pytest"


def run_oracle_builder(
    *,
    repo_root: Path,
    base_commit: str,
    repo_index: RepoIndex,
    blueprint: RepoBlueprint,
    task_spec: TaskSpec,
    instruction_md: str,
    sandbox: GitSandbox,
    llm: LLMRouter,
    config: FactoryConfig,
    test_command_override: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> OracleSynthesisResult:
    """Synthesize an isolated oracle implementation and extract `solution.patch`."""
    wt = sandbox.create_worktree(repo_root, base_commit, f"oracle-{task_spec.task_id}")
    try:
        tracker = FileTimeTracker()
        guard = WritePathGuard(
            AgentRole.ORACLE_BUILDER,
            wt.worktree_path,
            existing_test_files=set(repo_index.test_files),
        )
        full_registry = ToolRegistry(
            build_filesystem_tools(
                file_time=tracker,
                write_guard=guard,
                symbols=repo_index.symbols,
            )
            + [build_shell_tool()]
        )
        loop = AgentLoop(
            llm=llm,
            full_registry=full_registry,
            role=AgentRole.ORACLE_BUILDER,
            workspace_root=wt.worktree_path,
            max_turns=min(config.default_max_turns, 10),
            doom_loop_threshold=config.doom_loop_threshold,
            compaction_char_threshold=config.compaction_char_threshold,
            model=config.model_for(is_planner=False),
            thinking_level=config.oracle_thinking_level,
            progress_cb=progress_cb,
        )

        test_cmd = test_command_override or _pick_test_command(repo_index, wt.worktree_path)
        user_prompt = (
            f"Implement the following feature in this repository:\n\n"
            f"=== TASK SPECIFICATION ({task_spec.task_id}) ===\n{instruction_md}\n\n"
            f"=== REPO ARCHITECTURE CONTEXT ===\n"
            f"Summary: {blueprint.summary}\n"
            f"Target Userflow: {task_spec.target_userflow}\n"
            f"Relevant Seams: {task_spec.target_seams}\n"
            f"Regression Invariants: {task_spec.regression_invariants}\n"
            f"Full Verification Command (post-check): `{test_cmd}`\n\n"
            "Be concise and turn-efficient:\n"
            "1. Read only the 2-3 directly relevant source files.\n"
            "2. Implement the feature cleanly using `edit_file`.\n"
            "3. Run ONLY 1-2 targeted test files via `run_command` (e.g. `pytest tests/test_types.py -q`) to verify — "
            "the pipeline will run the full suite once automatically after you finish."
        )

        loop_res = loop.run(
            system_prompt=ORACLE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        patch, changed_files = sandbox.extract_patch(wt)
        if not patch.strip() or not changed_files:
            return OracleSynthesisResult(
                task_id=task_spec.task_id,
                success=False,
                turns_used=loop_res.turns_used,
                error="Oracle Builder produced no repository changes.",
            )

        # Deterministic post-check running repo test command inside oracle worktree
        proc = subprocess.run(
            test_cmd,
            shell=True,
            cwd=str(wt.worktree_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            env=build_workspace_env(wt.worktree_path),
        )
        excerpt = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
        if proc.returncode != 0:
            return OracleSynthesisResult(
                task_id=task_spec.task_id,
                success=False,
                solution_patch=patch,
                changed_files=changed_files,
                test_command_used=test_cmd,
                test_output_excerpt=excerpt,
                turns_used=loop_res.turns_used,
                error=f"Existing test suite failed after oracle changes (exit {proc.returncode}).",
            )

        return OracleSynthesisResult(
            task_id=task_spec.task_id,
            success=True,
            solution_patch=patch,
            changed_files=changed_files,
            test_command_used=test_cmd,
            test_output_excerpt=excerpt,
            turns_used=loop_res.turns_used,
        )
    finally:
        sandbox.remove_worktree(wt)


def _select_relevant_source_files(
    *,
    worktree_path: Path,
    repo_index: RepoIndex,
    blueprint: RepoBlueprint,
    task_spec: TaskSpec,
    max_files: int = 3,
    max_total_chars: int = 90_000,
) -> dict[str, str]:
    """Select compact relevant source files cited by blueprint seams/userflows."""
    candidates: list[str] = []
    # 1. Extension seams explicitly matching target_seams first (most direct implementation target)
    for seam in blueprint.extension_seams:
        if any(s.lower() in seam.name.lower() or seam.name.lower() in s.lower() for s in task_spec.target_seams):
            candidates.append(seam.ref.file_path)
    # 2. Package public export files (__init__.py)
    for f in repo_index.files:
        if f.endswith("__init__.py") and f not in repo_index.test_files and not f.startswith(("docs/", "examples/", "tests/")):
            candidates.append(f)
    # 3. Matching userflow steps
    for flow in blueprint.userflows:
        if flow.name == task_spec.target_userflow or any(
            s.lower() in flow.name.lower() for s in task_spec.target_seams
        ):
            for step in flow.steps:
                candidates.append(step.ref.file_path)
    # 4. Remaining seams as fallback
    for seam in blueprint.extension_seams:
        candidates.append(seam.ref.file_path)

    # Deduplicate preserving order
    ordered: list[str] = []
    for path in candidates:
        norm = path.replace("\\", "/").lstrip("./")
        if norm not in ordered and norm not in repo_index.test_files:
            ordered.append(norm)

    snippets: dict[str, str] = {}
    used_chars = 0
    for rel in ordered:
        if len(snippets) >= max_files:
            break
        fpath = worktree_path / rel
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8", errors="replace")
        if len(text) > 45_000:
            # Keep head + tail if very large
            text = text[:24_000] + "\n\n# ... [middle omitted for token budget] ...\n\n" + text[-18_000:]
        if used_chars + len(text) > max_total_chars and snippets:
            continue
        snippets[rel] = text
        used_chars += len(text)
    return snippets


def run_oracle_fast(
    *,
    repo_root: Path,
    base_commit: str,
    repo_index: RepoIndex,
    blueprint: RepoBlueprint,
    task_spec: TaskSpec,
    instruction_md: str,
    sandbox: GitSandbox,
    llm: LLMRouter,
    config: FactoryConfig,
    verify_local_tests: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> OracleSynthesisResult:
    """Low-cost 1-to-2 call Oracle synthesis generating minimal edits -> solution.patch."""
    wt = sandbox.create_worktree(repo_root, base_commit, f"oracle-fast-{task_spec.task_id}")
    try:
        files_ctx = _select_relevant_source_files(
            worktree_path=wt.worktree_path,
            repo_index=repo_index,
            blueprint=blueprint,
            task_spec=task_spec,
        )
        file_blocks = "\n\n".join(
            f"=== FILE: {rel} ===\n{content}" for rel, content in files_ctx.items()
        )
        prompt = (
            "Implement the feature below using minimal, surgical edits.\n\n"
            f"=== TASK SPECIFICATION ({task_spec.task_id}) ===\n{instruction_md}\n\n"
            f"=== RELEVANT SOURCE FILES ===\n{file_blocks}\n\n"
            "Output your edits using EITHER:\n"
            "Option A (preferred): One or more `<edit>` blocks:\n"
            '<edit path="relative/file.py">\n'
            "<old>\nexact verbatim lines from the file\n</old>\n"
            "<new>\nupdated lines WITH the new implementation\n</new>\n"
            "</edit>\n\n"
            "Option B: A JSON object `{\"edits\": [{\"path\": ..., \"old_string\": ..., \"new_string\": ...}]}`.\n"
            "CRITICAL RULES:\n"
            "- Every `<new>` / `new_string` MUST include the actual new feature code (never identical to `<old>`).\n"
            "- If adding a public class/function, also export it in `__init__.py`.\n"
            "- Do NOT modify any test files."
        )
        if progress_cb:
            progress_cb(
                f"  [oracle_fast] context={list(files_ctx.keys())} -> generating patch via {config.provider} ({config.model_for()})..."
            )

        existing_tests = {p.replace("\\", "/").lstrip("./") for p in repo_index.test_files}
        convo = [LLMMessage(role="user", content=prompt)]
        last_err = "Fast Oracle produced no repository changes."

        for attempt in range(3):
            resp = llm.complete(
                convo,
                system=ORACLE_SYSTEM_PROMPT,
                model=config.model_for(is_planner=False),
                thinking_level=config.oracle_thinking_level,
                json_mode=False,
            )
            edits, new_files = _parse_oracle_fast_output(resp.text)
            if progress_cb:
                progress_cb(f"  [oracle_fast] attempt {attempt + 1}: edits={len(edits)}, new_files={len(new_files)}")

            applied_any = False
            edit_errors: list[str] = []
            for edit in edits:
                if not isinstance(edit, dict):
                    continue
                rel = str(
                    edit.get("path") or edit.get("file") or edit.get("file_path") or ""
                ).replace("\\", "/").lstrip("./")
                old_s = str(edit.get("old_string") or edit.get("old") or edit.get("search") or "")
                new_s = str(edit.get("new_string") or edit.get("new") or edit.get("replace") or "")
                if not rel or rel in existing_tests:
                    edit_errors.append(f"Skipped disallowed or empty path: `{rel}`")
                    continue
                target = wt.worktree_path / rel
                if not target.is_file():
                    edit_errors.append(f"Target file does not exist: `{rel}`")
                    continue
                orig = target.read_text(encoding="utf-8")
                try:
                    updated, _ = apply_edit(orig, old_s, new_s)
                except ValueError as exc:
                    edit_errors.append(f"Edit failed on `{rel}`: {exc}")
                    continue
                with open(target, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(updated.replace("\r\n", "\n"))
                applied_any = True

            for rel, content in (new_files.items() if isinstance(new_files, dict) else []):
                norm = str(rel).replace("\\", "/").lstrip("./")
                if not norm or norm in existing_tests:
                    continue
                target = wt.worktree_path / norm
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(str(content).replace("\r\n", "\n"))
                applied_any = True

            if applied_any:
                break
            last_err = "; ".join(edit_errors) if edit_errors else "Model returned 0 edits."
            if attempt < 2:
                convo.append(LLMMessage(role="assistant", content=resp.text[:4000]))
                convo.append(
                    LLMMessage(
                        role="user",
                        content=(
                            f"Your previous output failed to apply any changes ({last_err}). "
                            "Emit at least one `<edit path=\"...\">` block with verbatim `<old>` lines "
                            "and updated `<new>` lines containing the full feature implementation."
                        ),
                    )
                )

        patch, changed_files = sandbox.extract_patch(wt)
        if not patch.strip() or not changed_files:
            return OracleSynthesisResult(
                task_id=task_spec.task_id,
                success=False,
                turns_used=1,
                error=last_err,
            )

        excerpt = "Skipped local full suite (validated in Harbor/Docker)."
        test_cmd = _pick_test_command(repo_index, wt.worktree_path)
        if verify_local_tests:
            proc = subprocess.run(
                test_cmd,
                shell=True,
                cwd=str(wt.worktree_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                env=build_workspace_env(wt.worktree_path),
            )
            excerpt = (proc.stdout + "\n" + proc.stderr).strip()[-1200:]
            if proc.returncode != 0:
                return OracleSynthesisResult(
                    task_id=task_spec.task_id,
                    success=False,
                    solution_patch=patch,
                    changed_files=changed_files,
                    test_command_used=test_cmd,
                    test_output_excerpt=excerpt,
                    turns_used=1,
                    error=f"Local test suite failed after fast oracle edits (exit {proc.returncode}).",
                )

        return OracleSynthesisResult(
            task_id=task_spec.task_id,
            success=True,
            solution_patch=patch,
            changed_files=changed_files,
            test_command_used=test_cmd,
            test_output_excerpt=excerpt,
            turns_used=1,
        )
    finally:
        sandbox.remove_worktree(wt)
