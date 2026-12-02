"""Scoped shell execution tool for Oracle Builder and Verifier Writer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from factory.runtime.tool import ToolContext, ToolDefinition, ToolResult


class RunCommandArgs(BaseModel):
    command: str = Field(description="Shell command to execute inside the task workspace.")
    timeout_sec: int = Field(default=90, ge=5, le=300, description="Execution timeout in seconds.")


def _ensure_dist_info_path(workspace_root: Path) -> str | None:
    """Create out-of-tree .dist-info metadata so importlib.metadata.version() works in worktrees."""
    pyproject = workspace_root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        import hashlib
        import tempfile
        import tomllib

        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        proj = data.get("project", {}) if isinstance(data, dict) else {}
        name = str(proj.get("name") or "").strip()
        version = str(proj.get("version") or "0.0.0").strip()
        if not name:
            return None
        norm = name.replace("-", "_")
        digest = hashlib.sha1(str(workspace_root).encode("utf-8")).hexdigest()[:10]
        meta_root = Path(tempfile.gettempdir()) / f"ctf_meta_{digest}"
        dist_info = meta_root / f"{norm}-{version}.dist-info"
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )
        return str(meta_root)
    except Exception:
        return None


def build_workspace_env(workspace_root: Path) -> dict[str, str]:
    """Build subprocess environment pointing Python imports to the isolated worktree."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Prepend current Python interpreter's Scripts/bin dir so `pytest` resolves reliably
    import sys
    bin_dir = str(Path(sys.executable).parent)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

    py_paths: list[str] = []
    src_dir = workspace_root / "src"
    if src_dir.is_dir():
        py_paths.append(str(src_dir))
    py_paths.append(str(workspace_root))
    meta_dir = _ensure_dist_info_path(workspace_root)
    if meta_dir:
        py_paths.append(meta_dir)
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env


def build_shell_tool() -> ToolDefinition[RunCommandArgs]:
    """Create the scoped `run_command` tool bound to workspace_root."""

    def handle_run_command(args: RunCommandArgs, ctx: ToolContext) -> ToolResult:
        env = build_workspace_env(ctx.workspace_root)
        try:
            proc = subprocess.run(
                args.command,
                shell=True,
                cwd=str(ctx.workspace_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout_sec,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") + "\n" + (exc.stderr or "")
            return ToolResult(
                output=f"Command timed out after {args.timeout_sec}s:\n{out.strip()}",
                is_error=True,
            )

        combined = ""
        if proc.stdout:
            combined += proc.stdout
        if proc.stderr:
            combined += ("\n" if combined else "") + proc.stderr
        header = f"Exit code: {proc.returncode}\n"
        return ToolResult(
            output=header + (combined.strip() or "(no output)"),
            is_error=proc.returncode != 0,
            metadata={"exit_code": proc.returncode},
        )

    return ToolDefinition(
        name="run_command",
        description="Run a command (tests, linters, compilers) inside the isolated workspace.",
        args_schema=RunCommandArgs,
        handler=handle_run_command,
        mutating=True,
    )
