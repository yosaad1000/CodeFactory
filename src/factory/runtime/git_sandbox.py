"""Git repository acquisition, commit pinning, and isolated git worktree sandbox."""

from __future__ import annotations

import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path


def _run_git(args: list[str], cwd: Path | None = None, *, strip_output: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout.strip() if strip_output else proc.stdout


def _on_rm_error(func: object, path: str, exc_info: object) -> None:
    try:
        Path(path).chmod(stat.S_IWRITE)
        if callable(func):
            func(path)
    except OSError:
        pass


@dataclass
class WorktreeHandle:
    """Handle to an isolated git worktree checked out at `base_commit`."""

    repo_root: Path
    worktree_path: Path
    base_commit: str


class GitSandbox:
    """Manages source repo resolution, commit pinning, and isolated git worktrees."""

    def __init__(self, work_root: Path) -> None:
        self.work_root = work_root.resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.mirror_dir = self.work_root / "_mirrors"
        self.worktrees_dir = self.work_root / "_worktrees"
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)

    def prepare_repo(self, repo_source: str, commit_sha: str | None = None) -> tuple[Path, str]:
        """Resolve a local path or remote Git URL and verify the pinned commit SHA."""
        local_candidate = Path(repo_source)
        if local_candidate.exists():
            repo_root = local_candidate.resolve()
            resolved_sha = _run_git(["rev-parse", commit_sha or "HEAD"], cwd=repo_root)
            return repo_root, resolved_sha

        slug = (
            repo_source.rstrip("/")
            .split("/")[-1]
            .removesuffix(".git")
            .replace(":", "_")
        ) or "target_repo"
        clone_path = self.mirror_dir / slug
        if not clone_path.exists():
            _run_git(["clone", repo_source, str(clone_path)])
        else:
            _run_git(["fetch", "--all", "--tags"], cwd=clone_path)

        target_ref = commit_sha or "HEAD"
        resolved_sha = _run_git(["rev-parse", target_ref], cwd=clone_path)
        return clone_path, resolved_sha

    def create_worktree(self, repo_root: Path, base_commit: str, label: str) -> WorktreeHandle:
        """Spawn a detached git worktree pinned to `base_commit`."""
        safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)
        wt_path = self.worktrees_dir / safe_label
        if wt_path.exists():
            self.remove_worktree(WorktreeHandle(repo_root, wt_path, base_commit))

        _run_git(
            ["-c", "core.autocrlf=false", "worktree", "add", "--detach", str(wt_path), base_commit],
            cwd=repo_root,
        )
        return WorktreeHandle(repo_root=repo_root, worktree_path=wt_path, base_commit=base_commit)

    def extract_patch(
        self,
        handle: WorktreeHandle,
        *,
        exclude_paths: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Stage untracked files cleanly and extract a unified git diff against `base_commit`."""
        # Stage all changes (including new files) with git add -A, then diff --cached --binary
        _run_git(["add", "-A"], cwd=handle.worktree_path)
        exclude_args: list[str] = []
        if exclude_paths:
            exclude_args = ["--", ".", *(f":(exclude){p}" for p in exclude_paths)]

        names_raw = _run_git(
            ["diff", "--cached", "--name-only", handle.base_commit, *exclude_args],
            cwd=handle.worktree_path,
        )
        changed_files = [line.strip() for line in names_raw.splitlines() if line.strip()]
        patch = _run_git(
            ["diff", "--cached", "--no-color", handle.base_commit, *exclude_args],
            cwd=handle.worktree_path,
            strip_output=False,
        )
        if patch and not patch.endswith("\n"):
            patch += "\n"
        return patch, changed_files

    def remove_worktree(self, handle: WorktreeHandle) -> None:
        """Cleanly remove a git worktree and prune stale worktree metadata."""
        try:
            _run_git(
                ["worktree", "remove", "--force", str(handle.worktree_path)],
                cwd=handle.repo_root,
            )
        except RuntimeError:
            if handle.worktree_path.exists():
                shutil.rmtree(handle.worktree_path, onerror=_on_rm_error)
            try:
                _run_git(["worktree", "prune"], cwd=handle.repo_root)
            except RuntimeError:
                pass
