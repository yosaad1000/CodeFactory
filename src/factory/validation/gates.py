"""Stage 5 deterministic validation gates (static hygiene + Docker fail-to-pass)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

from factory.agents.verifier_writer import audit_blackbox_tests
from factory.models import GateCheckResult, TaskValidationEvidence


def _check_static_gates(package_dir: Path) -> list[GateCheckResult]:
    gates: list[GateCheckResult] = []
    pkg = package_dir.resolve()

    # 1. Required files
    t0 = time.monotonic()
    required = [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "solution/solve.sh",
        "tests/test.sh",
    ]
    missing = [r for r in required if not (pkg / r).is_file()]
    feature_tests = sorted((pkg / "tests").glob("test_feature_*")) if (pkg / "tests").is_dir() else []
    if not feature_tests:
        missing.append("tests/test_feature_*")
    gates.append(
        GateCheckResult(
            name="required_files",
            passed=len(missing) == 0,
            detail="All required Harbor files present." if not missing else f"Missing: {missing}",
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    # 2. Unix LF line ending hygiene
    t0 = time.monotonic()
    lf_targets = [
        pkg / "environment" / "Dockerfile",
        pkg / "solution" / "solve.sh",
        pkg / "tests" / "test.sh",
        *feature_tests,
    ]
    crlf_files = []
    for fpath in lf_targets:
        if fpath.is_file() and b"\r\n" in fpath.read_bytes():
            crlf_files.append(fpath.relative_to(pkg).as_posix())
    gates.append(
        GateCheckResult(
            name="unix_lf_hygiene",
            passed=len(crlf_files) == 0,
            detail="All container/script files use Unix LF." if not crlf_files else f"CRLF detected in: {crlf_files}",
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    # 3. task.toml schema validation
    t0 = time.monotonic()
    toml_errors: list[str] = []
    toml_path = pkg / "task.toml"
    if toml_path.is_file():
        try:
            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            if data.get("version") != "1.0":
                toml_errors.append("version must be '1.0'")
            for section in ("metadata", "verifier", "agent", "environment"):
                if section not in data or not isinstance(data[section], dict):
                    toml_errors.append(f"missing [{section}] section")
            meta = data.get("metadata", {})
            if not meta.get("base_commit"):
                toml_errors.append("metadata.base_commit must be pinned")
        except Exception as exc:
            toml_errors.append(f"TOML parse error: {exc}")
    else:
        toml_errors.append("task.toml missing")
    gates.append(
        GateCheckResult(
            name="task_toml_schema",
            passed=len(toml_errors) == 0,
            detail="Valid Harbor 1.0 task.toml." if not toml_errors else "; ".join(toml_errors),
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    # 4. Dockerfile leakage check
    t0 = time.monotonic()
    df_path = pkg / "environment" / "Dockerfile"
    leak_hits: list[str] = []
    if df_path.is_file():
        df_text = df_path.read_text(encoding="utf-8", errors="replace").lower()
        for forbidden in ("solve.sh", "test.sh", "copy tests", "copy ../tests", "copy solution"):
            if forbidden in df_text:
                leak_hits.append(forbidden)
    gates.append(
        GateCheckResult(
            name="dockerfile_no_leakage",
            passed=len(leak_hits) == 0,
            detail="Dockerfile clean of tests/solution artifacts." if not leak_hits else f"Forbidden references: {leak_hits}",
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    # 5. Reward output contract
    t0 = time.monotonic()
    test_sh_path = pkg / "tests" / "test.sh"
    reward_ok = False
    if test_sh_path.is_file():
        tsh = test_sh_path.read_text(encoding="utf-8", errors="replace")
        reward_ok = "/logs/verifier/reward.txt" in tsh and "/logs/verifier/reward.json" in tsh
    gates.append(
        GateCheckResult(
            name="reward_contract",
            passed=reward_ok,
            detail="tests/test.sh writes both reward.txt and reward.json."
            if reward_ok
            else "tests/test.sh missing reward.txt or reward.json output.",
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    # 6. Black-box behavioral test audit
    t0 = time.monotonic()
    test_map = {
        f"tests/{p.name}": p.read_text(encoding="utf-8", errors="replace")
        for p in feature_tests
    }
    violations = audit_blackbox_tests(test_map)
    gates.append(
        GateCheckResult(
            name="blackbox_test_audit",
            passed=len(violations) == 0,
            detail="Behavioral tests pass black-box audit." if not violations else "; ".join(violations),
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    return gates


def _run_docker_gates(package_dir: Path, task_slug: str) -> tuple[list[GateCheckResult], str, dict[str, Any]]:
    gates: list[GateCheckResult] = []
    reward_txt_val = ""
    reward_json_val: dict[str, Any] = {}

    if not shutil.which("docker"):
        gates.append(
            GateCheckResult(
                name="docker_execution",
                passed=False,
                detail="Docker CLI not found on PATH.",
            )
        )
        return gates, reward_txt_val, reward_json_val

    image_tag = f"ctf-validate-{task_slug}".lower()[:60]
    env_dir = package_dir / "environment"

    t0 = time.monotonic()
    build_proc = subprocess.run(
        ["docker", "build", "-t", image_tag, str(env_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    if build_proc.returncode != 0:
        gates.append(
            GateCheckResult(
                name="docker_build",
                passed=False,
                detail=(build_proc.stderr or build_proc.stdout)[-1200:],
                duration_sec=round(time.monotonic() - t0, 3),
            )
        )
        return gates, reward_txt_val, reward_json_val

    gates.append(
        GateCheckResult(
            name="docker_build",
            passed=True,
            detail=f"Built offline image `{image_tag}` cleanly.",
            duration_sec=round(time.monotonic() - t0, 3),
        )
    )

    try:
        # Gate A: Baseline (no solution applied) -> feature tests fail, regression tests pass
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as base_logs:
            base_proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{(package_dir / 'tests').resolve()}:/tests:ro",
                    "-v",
                    f"{Path(base_logs).resolve()}:/logs/verifier",
                    image_tag,
                    "bash",
                    "/tests/test.sh",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            rtxt = Path(base_logs) / "reward.txt"
            rjson = Path(base_logs) / "reward.json"
            base_rtxt = rtxt.read_text(encoding="utf-8").strip() if rtxt.is_file() else ""
            base_rj = json.loads(rjson.read_text(encoding="utf-8")) if rjson.is_file() else {}
            baseline_ok = (
                base_proc.returncode == 0
                and base_rtxt == "0"
                and base_rj.get("feature_passed") is False
                and base_rj.get("regression_passed") is True
            )
            gates.append(
                GateCheckResult(
                    name="docker_baseline_fail_to_pass",
                    passed=baseline_ok,
                    detail=(
                        f"Baseline reward={base_rtxt}, feature_passed={base_rj.get('feature_passed')}, "
                        f"regression_passed={base_rj.get('regression_passed')}"
                    ),
                    duration_sec=round(time.monotonic() - t0, 3),
                )
            )

        # Gate B: Oracle (solve.sh applied offline) -> feature + regression pass -> reward == 1
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as oracle_logs:
            oracle_proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{(package_dir / 'solution').resolve()}:/solution:ro",
                    "-v",
                    f"{(package_dir / 'tests').resolve()}:/tests:ro",
                    "-v",
                    f"{Path(oracle_logs).resolve()}:/logs/verifier",
                    image_tag,
                    "bash",
                    "-c",
                    "bash /solution/solve.sh && bash /tests/test.sh",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            rtxt = Path(oracle_logs) / "reward.txt"
            rjson = Path(oracle_logs) / "reward.json"
            reward_txt_val = rtxt.read_text(encoding="utf-8").strip() if rtxt.is_file() else ""
            reward_json_val = json.loads(rjson.read_text(encoding="utf-8")) if rjson.is_file() else {}
            oracle_ok = (
                oracle_proc.returncode == 0
                and reward_txt_val == "1"
                and reward_json_val.get("reward") == 1
                and reward_json_val.get("feature_passed") is True
                and reward_json_val.get("regression_passed") is True
            )
            detail_msg = (
                f"Oracle reward={reward_txt_val}, feature_passed={reward_json_val.get('feature_passed')}, "
                f"regression_passed={reward_json_val.get('regression_passed')}"
            )
            if not oracle_ok:
                detail_msg += f" | output: {(oracle_proc.stdout + oracle_proc.stderr)[-600:]}"
            gates.append(
                GateCheckResult(
                    name="docker_oracle_pass",
                    passed=oracle_ok,
                    detail=detail_msg,
                    duration_sec=round(time.monotonic() - t0, 3),
                )
            )
    finally:
        subprocess.run(["docker", "rmi", "-f", image_tag], capture_output=True)

    return gates, reward_txt_val, reward_json_val


def validate_harbor_package(
    *,
    package_dir: Path,
    task_id: str,
    task_slug: str,
    run_docker: bool = True,
) -> TaskValidationEvidence:
    """Run all deterministic Stage 5 validation gates on a compiled Harbor package."""
    gates = _check_static_gates(package_dir)
    reward_txt = ""
    reward_json: dict[str, Any] = {}

    static_ok = all(g.passed for g in gates)
    if run_docker and static_ok:
        docker_gates, reward_txt, reward_json = _run_docker_gates(package_dir, task_slug)
        gates.extend(docker_gates)
    elif not run_docker:
        gates.append(
            GateCheckResult(
                name="docker_execution",
                passed=True,
                detail="Skipped by user flag (--skip-docker).",
            )
        )

    overall = all(g.passed for g in gates)
    return TaskValidationEvidence(
        task_id=task_id,
        task_slug=task_slug,
        package_dir=str(package_dir),
        overall_passed=overall,
        gates=gates,
        reward_txt_value=reward_txt,
        reward_json=reward_json,
    )
