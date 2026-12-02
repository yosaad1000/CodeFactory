"""Stage 4 Harbor package compiler with Unix LF hygiene and offline repo snapshotting."""

from __future__ import annotations

import io
import re
import stat
import subprocess
import tarfile
from pathlib import Path

from factory.harbor.templates import (
    render_dockerfile,
    render_solve_sh,
    render_task_toml,
    render_test_sh,
)
from factory.models import HarborPackageResult, RepoIndex, SynthesisBundle


def _write_lf(path: Path, content: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)
    if executable:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _slugify(task_id: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", task_id.lower()).strip("-")
    return slug or "feature-task"


def _export_pinned_repo_snapshot(repo_root: Path, base_commit: str, dest_dir: Path) -> None:
    """Export the exact tracked files at `base_commit` cleanly with LF normalized for Linux Docker."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", base_commit],
        cwd=str(repo_root),
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        tf.extractall(path=dest_dir, filter="data")
    # Normalize text files to LF so Linux `git apply` matches cleanly regardless of host git autocrlf
    for fpath in dest_dir.rglob("*"):
        if not fpath.is_file():
            continue
        raw = fpath.read_bytes()
        if b"\x00" not in raw and b"\r\n" in raw:
            fpath.write_bytes(raw.replace(b"\r\n", b"\n"))


def compile_harbor_package(
    *,
    bundle: SynthesisBundle,
    repo_root: Path,
    repo_index: RepoIndex,
    output_tasks_dir: Path,
) -> HarborPackageResult:
    """Compile a synthesized task into a standalone offline-ready Harbor task package."""
    slug = _slugify(bundle.task_spec.task_id)
    pkg_dir = (output_tasks_dir / slug).resolve()
    pkg_dir.mkdir(parents=True, exist_ok=True)

    env_dir = pkg_dir / "environment"
    repo_snapshot_dir = env_dir / "repo"
    _export_pinned_repo_snapshot(repo_root, repo_index.base_commit, repo_snapshot_dir)

    files_written: list[str] = []

    task_toml_path = pkg_dir / "task.toml"
    _write_lf(task_toml_path, render_task_toml(bundle.task_spec, repo_index))
    files_written.append("task.toml")

    instr_path = pkg_dir / "instruction.md"
    _write_lf(instr_path, bundle.instruction_md.strip() + "\n")
    files_written.append("instruction.md")

    dockerfile_path = env_dir / "Dockerfile"
    _write_lf(dockerfile_path, render_dockerfile(repo_index), executable=False)
    files_written.append("environment/Dockerfile")

    solve_sh_path = pkg_dir / "solution" / "solve.sh"
    _write_lf(solve_sh_path, render_solve_sh(bundle.oracle.solution_patch), executable=True)
    files_written.append("solution/solve.sh")

    test_files = bundle.verifier.test_files
    for rel_path, content in test_files.items():
        basename = Path(rel_path).name
        dest = pkg_dir / "tests" / basename
        _write_lf(dest, content)
        files_written.append(f"tests/{basename}")

    test_sh_path = pkg_dir / "tests" / "test.sh"
    _write_lf(
        test_sh_path,
        render_test_sh(list(test_files.keys())),
        executable=True,
    )
    files_written.append("tests/test.sh")

    return HarborPackageResult(
        task_id=bundle.task_spec.task_id,
        task_slug=slug,
        package_dir=str(pkg_dir),
        files_written=files_written,
        base_commit=repo_index.base_commit,
    )
