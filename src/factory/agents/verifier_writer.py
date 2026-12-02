"""Stage 3 Isolated Behavioral Verifier Writer Agent."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMRouter
from factory.models import RepoBlueprint, RepoIndex, TaskSpec, VerifierSynthesisResult
from factory.runtime.fs_tools import FileTimeTracker, build_filesystem_tools
from factory.runtime.git_sandbox import GitSandbox
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard
from factory.runtime.shell_tools import build_shell_tool, build_workspace_env
from factory.runtime.tool import ToolRegistry

_BLACKBOX_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bast\.parse\b"), "Tests must not parse source ASTs."),
    (re.compile(r"\binspect\.getsource\b"), "Tests must not inspect source code strings."),
    (
        re.compile(r"(?:Path|open)\s*\(\s*['\"](?:src|app|lib)/[^'\"]+['\"]"),
        "Tests must not read source files directly for grepping.",
    ),
]


def audit_blackbox_tests(test_files: dict[str, str]) -> list[str]:
    """Ensure generated feature tests perform black-box behavioral checks, never source inspection."""
    violations: list[str] = []
    if not test_files:
        return ["No feature test files were generated."]
    for path, content in test_files.items():
        if not content.strip():
            violations.append(f"Empty test file: `{path}`")
            continue
        for pat, msg in _BLACKBOX_FORBIDDEN_PATTERNS:
            if pat.search(content):
                violations.append(f"{path}: {msg}")
        if "def test_" not in content and "class Test" not in content:
            violations.append(f"{path}: No pytest test functions or Test classes found.")
    return violations


VERIFIER_SYSTEM_PROMPT = """You are the Behavioral Verifier Writer Agent in a Coding Task Factory.
You are running in a clean worktree at the repository's base commit with NO access to any reference solution.

YOUR OBJECTIVE:
Write comprehensive, deterministic, black-box behavioral tests in a new test file under `tests/test_feature_<slug>.py`
that thoroughly verify the requirements, edge cases, and error handling specified in `instruction.md`.

STRICT RULES:
1. You may ONLY write or edit new feature test files matching `tests/test_feature_*.py`.
2. Write PURE BLACK-BOX BEHAVIORAL TESTS against public APIs, CLI commands, or HTTP endpoints.
   - NEVER read/grep/parse source code files (`ast.parse`, `inspect.getsource`, opening `src/...`) in tests.
   - NEVER depend on private internal helper names or unstated implementation details.
3. Include tests for:
   - Core happy-path behavior across all requirements
   - All specified edge cases and error handling
   - Backward compatibility / regression behavior of unchanged public flows
4. All tests must be 100% deterministic, offline, and self-contained (define fixtures like `runner` locally in the test file rather than relying on `conftest.py`).
5. Use raw strings (`r"..."`) for regex patterns in `pytest.raises(..., match=r"...")` so no Python `SyntaxWarning` occurs.
6. Run your new test file on the base commit with `run_command` to confirm tests execute cleanly (and fail only because the feature is not yet implemented, not due to syntax/import bugs in the test file)."""


def _slugify(task_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", task_id.lower()).strip("_")
    return slug or "task"


def run_verifier_writer(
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
    solution_patch: str = "",
    python_runner: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> VerifierSynthesisResult:
    """Write isolated black-box behavioral tests and verify baseline-fail + oracle-pass."""
    runner = python_runner or f'"{sys.executable}" -m pytest'
    slug = _slugify(task_spec.task_id)
    target_test_rel = f"tests/test_feature_{slug}.py"
    wt = sandbox.create_worktree(repo_root, base_commit, f"verifier-{task_spec.task_id}")
    try:
        tracker = FileTimeTracker()
        guard = WritePathGuard(
            AgentRole.VERIFIER_WRITER,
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
            role=AgentRole.VERIFIER_WRITER,
            workspace_root=wt.worktree_path,
            max_turns=min(config.default_max_turns, 6),
            doom_loop_threshold=config.doom_loop_threshold,
            compaction_char_threshold=config.compaction_char_threshold,
            model=config.model_for(is_planner=False),
            thinking_level=config.verifier_thinking_level,
            progress_cb=progress_cb,
        )

        # Notice: NEVER pass solution_patch into verifier prompt! Isolation guarantee!
        user_prompt = (
            f"Write black-box behavioral tests at `{target_test_rel}` for this task specification.\n\n"
            f"=== TASK SPECIFICATION ({task_spec.task_id}) ===\n{instruction_md}\n\n"
            f"=== REPO TEST CONVENTIONS ===\n{blueprint.test_conventions}\n"
            f"Sample Existing Test Files: {repo_index.test_files[:5]}\n\n"
            "Be concise and fast (3 turns total):\n"
            "1. Read 1 existing test file (`limit=60`) to match imports and runner conventions.\n"
            f"2. Call `write_file` ONCE with `path='{target_test_rel}'` containing 6-10 concise, self-contained black-box tests "
            "(cover core requirements, edge cases, and regression checks; keep the file under ~150 lines).\n"
            f"3. Run `{runner} {target_test_rel} -v` ONCE via `run_command` to verify there are NO syntax/import errors "
            "(feature assertions should fail on the base commit)."
        )

        loop_res = loop.run(
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # Collect newly written test_feature_* files
        test_files: dict[str, str] = {}
        for search_dir in (wt.worktree_path / "tests", wt.worktree_path):
            if search_dir.is_dir():
                for fpath in sorted(search_dir.glob("test_feature_*.py")):
                    rel = fpath.relative_to(wt.worktree_path).as_posix()
                    if rel not in repo_index.test_files and rel not in test_files:
                        test_files[rel] = fpath.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")

        # Fallback: if model returned fenced python code in final_text without calling write_file
        if not test_files and "def test_" in loop_res.final_text:
            m = re.search(r"```(?:python)?\s*(.*?)```", loop_res.final_text, re.DOTALL)
            extracted_code = (m.group(1) if m else loop_res.final_text).strip()
            if "def test_" in extracted_code:
                dest = wt.worktree_path / target_test_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(extracted_code.replace("\r\n", "\n") + "\n")
                test_files[target_test_rel] = dest.read_text(encoding="utf-8")

        violations = audit_blackbox_tests(test_files)
        if violations:
            return VerifierSynthesisResult(
                task_id=task_spec.task_id,
                success=False,
                test_files=test_files,
                blackbox_violations=violations,
                turns_used=loop_res.turns_used,
                error="Black-box compliance violations: " + "; ".join(violations),
            )

        # Verify baseline fails as expected
        ws_env = build_workspace_env(wt.worktree_path)
        test_targets = " ".join(test_files.keys())
        base_proc = subprocess.run(
            f"{runner} {test_targets} -q",
            shell=True,
            cwd=str(wt.worktree_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env=ws_env,
        )
        baseline_failed = base_proc.returncode != 0

        # Optionally verify oracle patch passes the newly written tests in this isolated worktree
        oracle_passed = False
        if solution_patch.strip():
            apply_proc = subprocess.run(
                ["git", "apply", "--ignore-whitespace", "--whitespace=nowarn", "-"],
                input=solution_patch,
                cwd=str(wt.worktree_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if apply_proc.returncode == 0:
                oracle_proc = subprocess.run(
                    f"{runner} {test_targets} -q",
                    shell=True,
                    cwd=str(wt.worktree_path),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                    env=ws_env,
                )
                oracle_passed = oracle_proc.returncode == 0

        success = baseline_failed and (oracle_passed if solution_patch.strip() else True)
        err = ""
        if not baseline_failed:
            err = "New feature tests passed on unpatched base_commit (tests do not detect missing feature)."
        elif solution_patch.strip() and not oracle_passed:
            err = "New feature tests failed even after applying oracle solution.patch."

        return VerifierSynthesisResult(
            task_id=task_spec.task_id,
            success=success,
            test_files=test_files,
            blackbox_violations=[],
            baseline_failed_as_expected=baseline_failed,
            oracle_passed=oracle_passed,
            turns_used=loop_res.turns_used,
            error=err,
        )
    finally:
        sandbox.remove_worktree(wt)


def run_verifier_fast(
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
    solution_patch: str = "",
    python_runner: str | None = None,
    verify_local_tests: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> VerifierSynthesisResult:
    """Low-cost 1-call black-box test generation without multi-turn ReAct overhead."""
    runner = python_runner or f'"{sys.executable}" -m pytest'
    slug = _slugify(task_spec.task_id)
    target_test_rel = f"tests/test_feature_{slug}.py"
    wt = sandbox.create_worktree(repo_root, base_commit, f"verifier-fast-{task_spec.task_id}")
    try:
        sample_test_text = ""
        for rel in repo_index.test_files[:3]:
            fpath = wt.worktree_path / rel
            if fpath.is_file():
                lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()[:60]
                sample_test_text = f"=== SAMPLE TEST ({rel}) ===\n" + "\n".join(lines)
                break

        prompt = (
            f"Write 6-10 concise, deterministic black-box pytest tests for `{target_test_rel}`.\n\n"
            f"=== TASK SPECIFICATION ({task_spec.task_id}) ===\n{instruction_md}\n\n"
            f"=== TEST CONVENTIONS ===\n{blueprint.test_conventions}\n\n"
            f"{sample_test_text}\n\n"
            "Return ONLY a JSON object:\n"
            '{"test_code": "complete valid python pytest file content"}'
        )
        if progress_cb:
            progress_cb(f"  [verifier_fast] generating `{target_test_rel}` via {config.provider} ({config.model_for()})...")

        data, _ = llm.complete_json(
            [LLMMessage(role="user", content=prompt)],
            system=VERIFIER_SYSTEM_PROMPT,
            model=config.model_for(is_planner=False),
            thinking_level=config.verifier_thinking_level,
        )
        test_code = str(data.get("test_code") or "").replace("\r\n", "\n").strip()
        if test_code and not test_code.endswith("\n"):
            test_code += "\n"

        test_files = {target_test_rel: test_code} if test_code else {}
        violations = audit_blackbox_tests(test_files)
        if violations:
            return VerifierSynthesisResult(
                task_id=task_spec.task_id,
                success=False,
                test_files=test_files,
                blackbox_violations=violations,
                turns_used=1,
                error="Black-box compliance violations: " + "; ".join(violations),
            )

        dest = wt.worktree_path / target_test_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(test_code)

        baseline_failed = True
        oracle_passed = True
        if verify_local_tests:
            ws_env = build_workspace_env(wt.worktree_path)
            for repair_try in range(3):
                # Always ensure worktree is clean at base_commit before running baseline check
                subprocess.run(["git", "checkout", "--", "."], cwd=str(wt.worktree_path), capture_output=True)
                base_proc = subprocess.run(
                    f"{runner} {target_test_rel} --tb=short -q",
                    shell=True,
                    cwd=str(wt.worktree_path),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                    env=ws_env,
                )
                baseline_failed = base_proc.returncode != 0
                oracle_passed = False
                oracle_out = ""
                if solution_patch.strip():
                    apply_proc = subprocess.run(
                        ["git", "apply", "--ignore-whitespace", "--whitespace=nowarn", "-"],
                        input=solution_patch,
                        cwd=str(wt.worktree_path),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                    )
                    if apply_proc.returncode == 0:
                        oracle_proc = subprocess.run(
                            f"{runner} {target_test_rel} --tb=short -q",
                            shell=True,
                            cwd=str(wt.worktree_path),
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=120,
                            env=ws_env,
                        )
                        oracle_passed = oracle_proc.returncode == 0
                        oracle_out = (oracle_proc.stdout + "\n" + oracle_proc.stderr).strip()[-2000:]
                    else:
                        oracle_out = f"git apply failed: {apply_proc.stderr}"
                if progress_cb:
                    progress_cb(
                        f"  [verifier_fast] verify try {repair_try + 1}: baseline_failed={baseline_failed}, oracle_passed={oracle_passed}"
                    )
                    if not oracle_passed and oracle_out:
                        last_lines = " | ".join(oracle_out.splitlines()[-4:])
                        progress_cb(f"    -> detail: {last_lines[:220]}")
                if baseline_failed and (oracle_passed or not solution_patch.strip()):
                    break
                if repair_try < 2:
                    failure_msg = oracle_out if baseline_failed else (
                        "All tests PASSED on unpatched base_commit! You MUST assert the new feature behavior so tests FAIL on base_commit and PASS after the feature is added.\n"
                        + (base_proc.stdout + base_proc.stderr)[-1000:]
                    )
                    repair_prompt = (
                        f"Fix `{target_test_rel}` while keeping ALL required feature assertions from the specification below.\n\n"
                        f"=== TASK SPECIFICATION ===\n{instruction_md[:4500]}\n\n"
                        f"=== CURRENT TEST FILE ===\n```python\n{test_code}\n```\n\n"
                        f"=== VERIFICATION FAILURE (baseline_failed={baseline_failed}, oracle_passed={oracle_passed}) ===\n"
                        f"{failure_msg}\n\n"
                        "Fix ONLY the broken test assertions/fixtures shown in the traceback (do not remove feature tests; "
                        "pass `None` instead of dummy objects for optional `param`/`ctx`; use raw strings `r'...'`). "
                        'Return ONLY JSON: {"test_code": "complete updated python test file"}'
                    )
                    rep_data, _ = llm.complete_json(
                        [LLMMessage(role="user", content=repair_prompt)],
                        system=VERIFIER_SYSTEM_PROMPT,
                        model=config.model_for(is_planner=False),
                        thinking_level=config.verifier_thinking_level,
                    )
                    rep_code = str(rep_data.get("test_code") or "").replace("\r\n", "\n").strip()
                    if rep_code:
                        test_code = rep_code + "\n"
                        test_files[target_test_rel] = test_code
                        with open(dest, "w", encoding="utf-8", newline="\n") as fh:
                            fh.write(test_code)

        success = (not verify_local_tests) or (baseline_failed and oracle_passed)
        err = ""
        if verify_local_tests and not baseline_failed:
            err = "New feature tests passed on unpatched base_commit."
        elif verify_local_tests and not oracle_passed:
            err = "New feature tests failed even after applying oracle solution.patch."

        return VerifierSynthesisResult(
            task_id=task_spec.task_id,
            success=success,
            test_files=test_files,
            blackbox_violations=[],
            baseline_failed_as_expected=baseline_failed,
            oracle_passed=oracle_passed,
            turns_used=1,
            error=err,
        )
    finally:
        sandbox.remove_worktree(wt)
