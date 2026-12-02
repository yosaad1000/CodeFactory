"""Unit tests for Milestone 1: config, models, OpenCode runtime primitives, and LLM router."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.config import FactoryConfig
from factory.llm import LLMMessage, LLMResponse, LLMRouter, LLMToolSchema, ToolCall
from factory.runtime.fs_tools import FileTimeTracker, apply_edit, build_filesystem_tools
from factory.runtime.git_sandbox import GitSandbox
from factory.runtime.loop import AgentLoop
from factory.runtime.permissions import AgentRole, WritePathGuard, filter_registry_for_role
from factory.runtime.shell_tools import build_shell_tool
from factory.runtime.tool import ToolContext, ToolRegistry, truncate_output


def test_truncate_output_enforces_line_and_byte_caps() -> None:
    many_lines = "\n".join(f"line {i}" for i in range(2500))
    capped, was_truncated = truncate_output(many_lines)
    assert was_truncated is True
    assert "OUTPUT TRUNCATED" in capped
    assert len(capped.splitlines()) <= 2010

    big_bytes = "a" * (60 * 1024)
    capped_b, was_truncated_b = truncate_output(big_bytes)
    assert was_truncated_b is True
    assert len(capped_b.encode("utf-8")) < 52 * 1024


def test_permission_scoping_physically_strips_mutating_tools(tmp_path: Path) -> None:
    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.EXPLORER, tmp_path)
    full = ToolRegistry(
        build_filesystem_tools(file_time=tracker, write_guard=guard) + [build_shell_tool()]
    )

    explorer_reg = filter_registry_for_role(full, AgentRole.EXPLORER)
    assert set(explorer_reg.names()) == {"read_file", "grep", "glob", "list_dir", "symbol_lookup"}
    assert "edit_file" not in explorer_reg.names()
    assert "write_file" not in explorer_reg.names()
    assert "run_command" not in explorer_reg.names()

    oracle_reg = filter_registry_for_role(full, AgentRole.ORACLE_BUILDER)
    assert "edit_file" in oracle_reg.names()
    assert "run_command" in oracle_reg.names()


def test_write_path_guard_enforces_oracle_and_verifier_boundaries(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    existing_test = tmp_path / "tests" / "test_basic.py"
    existing_test.write_text("def test_ok(): pass\n", encoding="utf-8")

    oracle_guard = WritePathGuard(
        AgentRole.ORACLE_BUILDER,
        tmp_path,
        existing_test_files={"tests/test_basic.py"},
    )
    assert oracle_guard.check_write_allowed(existing_test) is not None
    assert oracle_guard.check_write_allowed(tmp_path / "src" / "app.py") is None

    verifier_guard = WritePathGuard(
        AgentRole.VERIFIER_WRITER,
        tmp_path,
        existing_test_files={"tests/test_basic.py"},
    )
    assert verifier_guard.check_write_allowed(tmp_path / "src" / "app.py") is not None
    assert verifier_guard.check_write_allowed(existing_test) is not None
    assert verifier_guard.check_write_allowed(tmp_path / "tests" / "test_feature_cli.py") is None


def test_filetime_guard_and_cascading_edit_strategies(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text(
        "def greet(name: str) -> str:\n"
        "    msg = f'hello {name}'\n"
        "    return msg\n",
        encoding="utf-8",
    )
    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.ORACLE_BUILDER, tmp_path)
    reg = ToolRegistry(build_filesystem_tools(file_time=tracker, write_guard=guard))
    ctx = ToolContext(workspace_root=tmp_path, role="oracle_builder")

    # Editing before reading must be rejected
    res_unread = reg.execute(
        "edit_file",
        {"path": "sample.py", "old_string": "return msg", "new_string": "return msg.upper()"},
        ctx,
    )
    assert res_unread.is_error
    assert "read_file" in res_unread.output

    # Read first -> edit succeeds
    res_read = reg.execute("read_file", {"path": "sample.py"}, ctx)
    assert not res_read.is_error

    # Indentation-flexible edit
    updated, strat = apply_edit(
        target.read_text(encoding="utf-8"),
        "msg = f'hello {name}'\nreturn msg",
        "msg = f'hi {name}'\nreturn msg",
    )
    assert strat in ("line_trimmed", "indentation_flexible")
    assert "    msg = f'hi {name}'" in updated

    # Simulate external modification -> FileTime conflict
    time.sleep(0.02)
    target.write_text(updated + "\n# external\n", encoding="utf-8")
    res_conflict = reg.execute(
        "edit_file",
        {"path": "sample.py", "old_string": "hi", "new_string": "hey"},
        ctx,
    )
    assert res_conflict.is_error
    assert "FileTime conflict" in res_conflict.output


def test_apply_edit_block_anchor_strategy() -> None:
    src = (
        "class Worker:\n"
        "    def run(self):\n"
        "        x = 1\n"
        "        y = x + 2\n"
        "        return y\n"
    )
    old = (
        "    def run(self):\n"
        "        x = 1\n"
        "        y = x + 999\n"
        "        return y"
    )
    updated, strat = apply_edit(src, old, "    def run(self):\n        return 42")
    assert strat == "block_anchor"
    assert "return 42" in updated


def test_llm_router_anthropic_prompt_caching_and_spend_cap() -> None:
    captured_kwargs: list[dict[str, object]] = []

    class _FakeMessages:
        def create(self, **kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            return SimpleNamespace(
                model="claude-sonnet-4-6",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="Cached OK")],
                usage=SimpleNamespace(
                    input_tokens=100,
                    output_tokens=50,
                    cache_creation_input_tokens=2000,
                    cache_read_input_tokens=1500,
                ),
            )

    fake_anth = SimpleNamespace(messages=_FakeMessages())
    cfg = FactoryConfig(
        provider="anthropic",
        anthropic_api_key="test-anth-key",
        enable_prompt_caching=True,
        max_llm_calls=5,
        max_cost_usd=0.015,
    )
    router = LLMRouter(cfg, anthropic_client=fake_anth)
    tool_schema = LLMToolSchema(
        name="read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
    )

    resp = router.complete(
        [
            LLMMessage(role="user", content="step 1"),
            LLMMessage(role="assistant", content="reading"),
            LLMMessage(role="user", content="step 2"),
        ],
        system="sys prompt",
        tools=[tool_schema],
    )
    assert resp.text == "Cached OK"
    assert captured_kwargs[0]["system"] == [
        {"type": "text", "text": "sys prompt", "cache_control": {"type": "ephemeral"}}
    ]
    assert captured_kwargs[0]["tools"][-1]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]
    assert router.stats.cache_creation_tokens == 2000
    assert router.stats.cache_read_tokens == 1500
    assert router.stats.estimated_cost_usd > 0.0

    # Force spend cap breach on second call
    router.stats.estimated_cost_usd = 0.02
    with pytest.raises(RuntimeError, match="USD spend cap reached"):
        router.complete([LLMMessage(role="user", content="over budget")])


def test_openrouter_fails_over_to_secondary_oapi_key2(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = FactoryConfig(
        provider="openrouter",
        openrouter_api_key="or-primary-key",
        openrouter_fallback_api_key="or-backup-key2",
        max_llm_calls=5,
    )
    router = LLMRouter(cfg)
    seen_auth_headers: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_post(url: str, json: dict[str, object], headers: dict[str, str]) -> _FakeResp:
        seen_auth_headers.append(headers["Authorization"])
        if headers["Authorization"] == "Bearer or-primary-key":
            return _FakeResp(429, {"error": {"message": "rate limit exceeded"}})
        return _FakeResp(
            200,
            {
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [{"message": {"content": "Backup key succeeded"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(router._http, "post", _fake_post)
    resp = router.complete([LLMMessage(role="user", content="hello")])
    assert resp.text == "Backup key succeeded"
    assert seen_auth_headers == ["Bearer or-primary-key", "Bearer or-backup-key2"]

    # Subsequent call continues using key 2 directly
    router.complete([LLMMessage(role="user", content="second")])
    assert seen_auth_headers[-1] == "Bearer or-backup-key2"


def test_llm_router_uses_gemini_interactions_and_enforces_no_sampling_params() -> None:
    captured_calls: list[dict[str, object]] = []

    class _FakeInteractions:
        def create(self, **kwargs: object) -> object:
            captured_calls.append(kwargs)
            if len(captured_calls) == 1:
                return SimpleNamespace(
                    id="int_1",
                    model="gemini-4-hydrogen",
                    status="requires_action",
                    output_text="",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="fc_1",
                            name="read_file",
                            arguments={"path": "a.py"},
                        )
                    ],
                    usage=SimpleNamespace(total_input_tokens=50, total_output_tokens=10, total_thought_tokens=5),
                )
            return SimpleNamespace(
                id="int_2",
                model="gemini-4-hydrogen",
                status="completed",
                output_text="All done",
                steps=[],
                usage=SimpleNamespace(total_input_tokens=60, total_output_tokens=15, total_thought_tokens=4),
            )

    fake_client = SimpleNamespace(interactions=_FakeInteractions())
    cfg = FactoryConfig(provider="gemini", gemini_api_key="test-gem-key", max_llm_calls=3)
    router = LLMRouter(cfg, gemini_client=fake_client)

    tool_schema = LLMToolSchema(
        name="read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    resp1 = router.complete(
        [LLMMessage(role="user", content="read a.py")],
        system="sys",
        tools=[tool_schema],
        thinking_level="high",
    )
    assert resp1.provider == "gemini"
    assert resp1.interaction_id == "int_1"
    assert len(resp1.tool_calls) == 1
    assert resp1.tool_calls[0].name == "read_file"
    gen_cfg = captured_calls[0]["generation_config"]
    assert gen_cfg["thinking_level"] == "high"  # type: ignore[index]
    assert "temperature" not in gen_cfg  # type: ignore[operator]
    assert "top_p" not in gen_cfg  # type: ignore[operator]
    assert "top_k" not in gen_cfg  # type: ignore[operator]

    resp2 = router.complete(
        [
            LLMMessage(role="user", content="read a.py"),
            LLMMessage(role="assistant", content="", tool_calls=resp1.tool_calls),
            LLMMessage(role="tool", content="print(1)", tool_call_id="fc_1", tool_name="read_file", is_error=False),
        ],
        system="sys",
        tools=[tool_schema],
        previous_interaction_id="int_1",
        thinking_level="high",
    )
    assert resp2.text == "All done"
    assert captured_calls[1]["previous_interaction_id"] == "int_1"
    assert captured_calls[1]["input"] == [
        {
            "type": "function_result",
            "call_id": "fc_1",
            "name": "read_file",
            "result": "print(1)",
            "is_error": False,
        }
    ]
    assert router.stats.total_calls == 2
    assert router.stats.prompt_tokens == 110
    assert router.stats.thought_tokens == 9

    # Circuit breaker stops after max_llm_calls
    router.complete([LLMMessage(role="user", content="third")])
    with pytest.raises(RuntimeError, match="budget exceeded"):
        router.complete([LLMMessage(role="user", content="fourth")])


def test_doom_loop_detector_aborts_repeated_calls(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    tracker = FileTimeTracker()
    guard = WritePathGuard(AgentRole.EXPLORER, tmp_path)
    reg = ToolRegistry(build_filesystem_tools(file_time=tracker, write_guard=guard))

    class _FakeLLM:
        def complete(self, **kwargs: object) -> LLMResponse:
            return LLMResponse(
                text="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})],
                provider="openrouter",
                model="test",
            )

    loop = AgentLoop(
        llm=_FakeLLM(),  # type: ignore[arg-type]
        full_registry=reg,
        role=AgentRole.EXPLORER,
        workspace_root=tmp_path,
        max_turns=10,
        doom_loop_threshold=3,
    )
    res = loop.run(system_prompt="test", user_prompt="read a.txt")
    assert res.aborted_doom_loop is True
    assert res.turns_used == 3


def test_git_sandbox_worktree_and_patch_extraction(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    sandbox = GitSandbox(tmp_path / "sandbox")
    resolved_root, sha = sandbox.prepare_repo(str(repo))
    wt = sandbox.create_worktree(resolved_root, sha, "task-1")
    (wt.worktree_path / "app.py").write_text("def val():\n    return 2\n", encoding="utf-8")
    (wt.worktree_path / "extra.py").write_text("X = 10\n", encoding="utf-8")

    patch, changed = sandbox.extract_patch(wt)
    assert "app.py" in changed
    assert "extra.py" in changed
    assert "+    return 2" in patch
    sandbox.remove_worktree(wt)
    assert not wt.worktree_path.exists()
