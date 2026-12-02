"""Templates for Harbor task packages with strict Unix LF hygiene."""

from __future__ import annotations

import json
from factory.models import RepoIndex, TaskSpec


def render_task_toml(spec: TaskSpec, repo_index: RepoIndex) -> str:
    """Render valid Harbor 1.0 task.toml."""
    tags = sorted(
        {
            spec.surface.value,
            spec.edge_profile.value,
            repo_index.primary_language.lower(),
            *[layer.lower().replace(" ", "-") for layer in spec.layers_touched[:3]],
        }
    )
    tags_toml = json.dumps(tags)
    return (
        'version = "1.0"\n\n'
        "[metadata]\n"
        'author_name = "Coding Task Factory"\n'
        f'difficulty = "{spec.difficulty.value}"\n'
        'category = "feature"\n'
        f"tags = {tags_toml}\n"
        f'repo_source = {json.dumps(repo_index.repo_source)}\n'
        f'base_commit = "{repo_index.base_commit}"\n\n'
        "[verifier]\n"
        "timeout_sec = 300.0\n"
        'environment_mode = "separate"\n\n'
        "[agent]\n"
        "timeout_sec = 600.0\n\n"
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        "cpus = 1\n"
        "memory_mb = 2048\n"
        "storage_mb = 4096\n"
    )


def render_dockerfile(repo_index: RepoIndex) -> str:
    """Render offline-ready environment/Dockerfile for the pinned repository snapshot."""
    if repo_index.primary_language in ("TypeScript", "JavaScript"):
        return (
            "FROM node:22-slim\n\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*\n\n"
            "WORKDIR /workspace\n"
            "COPY repo/ /workspace/\n\n"
            "RUN git init -q && git config user.email 'harbor@example.com' && git config user.name 'Harbor' && "
            "git add -A && git commit -q -m 'base_snapshot'\n"
        )

    # Python (default)
    has_pyproject = "pyproject.toml" in repo_index.files
    has_reqs = "requirements.txt" in repo_index.files
    install_lines: list[str] = [
        "RUN pip install --no-cache-dir pytest==8.3.4",
    ]
    if has_reqs:
        install_lines.append("RUN pip install --no-cache-dir -r requirements.txt")
    if has_pyproject:
        install_lines.append("RUN pip install --no-cache-dir --no-deps -e .")

    install_block = "\n".join(install_lines)
    return (
        "FROM python:3.12-slim\n\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends git less && rm -rf /var/lib/apt/lists/*\n\n"
        "WORKDIR /workspace\n"
        "COPY repo/ /workspace/\n\n"
        f"{install_block}\n\n"
        "RUN git init -q && git config user.email 'harbor@example.com' && git config user.name 'Harbor' && "
        "git add -A && git commit -q -m 'base_snapshot'\n"
    )


def render_solve_sh(solution_patch: str) -> str:
    """Render executable solution/solve.sh applying solution.patch cleanly via git apply."""
    patch_body = solution_patch.replace("\r\n", "\n")
    if patch_body and not patch_body.endswith("\n"):
        patch_body += "\n"
    return (
        "#!/bin/bash\n"
        "set -euo pipefail\n\n"
        "cd /workspace\n"
        "git apply --ignore-whitespace --whitespace=nowarn - <<'__HARBOR_SOLUTION_PATCH__'\n"
        f"{patch_body}"
        "__HARBOR_SOLUTION_PATCH__\n"
        'echo "Applied solution.patch cleanly"\n'
    )


def render_test_sh(feature_test_rel_paths: list[str], existing_test_command: str = "python -m pytest") -> str:
    """Render executable tests/test.sh running feature + regression suites and writing reward.txt + reward.json."""
    # In Harbor verifier mode, test files live in /tests (mounted) or tests/ relative to /workspace.
    feature_basenames = " ".join(p.split("/")[-1] for p in feature_test_rel_paths)
    return (
        "#!/bin/bash\n"
        "set -uo pipefail\n\n"
        "mkdir -p /logs/verifier\n"
        "cd /workspace\n\n"
        'TEST_ROOT="${TEST_DIR:-/tests}"\n'
        'if [ ! -d "$TEST_ROOT" ]; then\n'
        '    TEST_ROOT="/workspace/tests"\n'
        "fi\n\n"
        "FEATURE_PASSED=0\n"
        "REGRESSION_PASSED=0\n"
        "FEATURE_EXIT=1\n"
        "REGRESSION_EXIT=1\n\n"
        "FEATURE_TARGETS=\"\"\n"
        "COPIED_TO_WORKSPACE_TESTS=0\n"
        "DEST_TEST_DIR=\"/tmp/harbor_feature_tests\"\n"
        'if [ -d "/workspace/tests" ]; then\n'
        '    DEST_TEST_DIR="/workspace/tests"\n'
        "    COPIED_TO_WORKSPACE_TESTS=1\n"
        "else\n"
        '    mkdir -p "$DEST_TEST_DIR"\n'
        "fi\n"
        f"for f in {feature_basenames}; do\n"
        '    if [ -f "$TEST_ROOT/$f" ]; then\n'
        '        if [ "$TEST_ROOT" != "$DEST_TEST_DIR" ]; then\n'
        '            cp "$TEST_ROOT/$f" "$DEST_TEST_DIR/$f"\n'
        "        fi\n"
        '        FEATURE_TARGETS="$FEATURE_TARGETS $DEST_TEST_DIR/$f"\n'
        '    elif [ -f "/workspace/tests/$f" ]; then\n'
        '        FEATURE_TARGETS="$FEATURE_TARGETS /workspace/tests/$f"\n'
        "    fi\n"
        "done\n\n"
        'if [ -n "$FEATURE_TARGETS" ]; then\n'
        '    PYTHONPATH="${PYTHONPATH:-/workspace/src:/workspace}" python -m pytest $FEATURE_TARGETS -o cache_dir=/tmp/pytest_cache -v\n'
        "    FEATURE_EXIT=$?\n"
        "    if [ $FEATURE_EXIT -eq 0 ]; then\n"
        "        FEATURE_PASSED=1\n"
        "    fi\n"
        "fi\n\n"
        'if [ "$COPIED_TO_WORKSPACE_TESTS" -eq 1 ]; then\n'
        "    rm -f /workspace/tests/test_feature_*.py\n"
        "fi\n\n"
        'if [ -d "/workspace/tests" ]; then\n'
        f"    PYTHONPATH=\"${{PYTHONPATH:-/workspace/src:/workspace}}\" {existing_test_command} /workspace/tests -o cache_dir=/tmp/pytest_cache -q --ignore-glob='**/test_feature_*'\n"
        "    REGRESSION_EXIT=$?\n"
        "    if [ $REGRESSION_EXIT -eq 0 ]; then\n"
        "        REGRESSION_PASSED=1\n"
        "    fi\n"
        "else\n"
        "    REGRESSION_EXIT=0\n"
        "    REGRESSION_PASSED=1\n"
        "fi\n\n"
        "OVERALL=0\n"
        "if [ $FEATURE_PASSED -eq 1 ] && [ $REGRESSION_PASSED -eq 1 ]; then\n"
        "    OVERALL=1\n"
        "fi\n\n"
        'echo "$OVERALL" > /logs/verifier/reward.txt\n'
        "cat > /logs/verifier/reward.json <<EOF\n"
        "{\n"
        '  "reward": $OVERALL,\n'
        '  "feature_passed": $([ $FEATURE_PASSED -eq 1 ] && echo true || echo false),\n'
        '  "regression_passed": $([ $REGRESSION_PASSED -eq 1 ] && echo true || echo false),\n'
        '  "feature_exit_code": $FEATURE_EXIT,\n'
        '  "regression_exit_code": $REGRESSION_EXIT\n'
        "}\n"
        "EOF\n\n"
        "exit 0\n"
    )
