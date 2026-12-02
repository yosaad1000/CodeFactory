"""Permission-scoped toolsets physically stripping disallowed tools per agent role."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from factory.runtime.tool import ToolDefinition, ToolRegistry


class AgentRole(str, Enum):
    EXPLORER = "explorer"
    PLANNER = "planner"
    CRITIC = "critic"
    ORACLE_BUILDER = "oracle_builder"
    VERIFIER_WRITER = "verifier_writer"


READ_ONLY_TOOLS = frozenset({"read_file", "grep", "glob", "list_dir", "symbol_lookup"})
ORACLE_TOOLS = READ_ONLY_TOOLS | frozenset({"edit_file", "write_file", "run_command"})
VERIFIER_TOOLS = READ_ONLY_TOOLS | frozenset({"edit_file", "write_file", "run_command"})

ROLE_TOOL_ALLOWLIST: dict[AgentRole, frozenset[str]] = {
    AgentRole.EXPLORER: READ_ONLY_TOOLS,
    AgentRole.PLANNER: READ_ONLY_TOOLS,
    AgentRole.CRITIC: READ_ONLY_TOOLS,
    AgentRole.ORACLE_BUILDER: ORACLE_TOOLS,
    AgentRole.VERIFIER_WRITER: VERIFIER_TOOLS,
}


def filter_registry_for_role(
    full_registry: ToolRegistry,
    role: AgentRole,
) -> ToolRegistry:
    """Return a new ToolRegistry physically containing ONLY the tools allowed for `role`."""
    allowed = ROLE_TOOL_ALLOWLIST[role]
    scoped: list[ToolDefinition[Any]] = []
    for name in full_registry.names():
        if name in allowed:
            tool = full_registry.get(name)
            if tool is not None:
                scoped.append(tool)
    return ToolRegistry(scoped)


class WritePathGuard:
    """Role-specific write/edit path enforcement inside a workspace."""

    def __init__(
        self,
        role: AgentRole,
        workspace_root: Path,
        existing_test_files: set[str] | None = None,
        allowed_verifier_prefixes: tuple[str, ...] = ("tests/test_feature", "test_feature"),
    ) -> None:
        self.role = role
        self.workspace_root = workspace_root.resolve()
        self.existing_test_files = {
            p.replace("\\", "/").lstrip("./") for p in (existing_test_files or set())
        }
        self.allowed_verifier_prefixes = allowed_verifier_prefixes

    def check_write_allowed(self, target_path: Path) -> str | None:
        """Return None if writing/editing `target_path` is permitted, else an error message."""
        resolved = target_path.resolve()
        try:
            rel = resolved.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return f"Path escapes workspace root: {target_path}"

        if self.role in (AgentRole.EXPLORER, AgentRole.PLANNER, AgentRole.CRITIC):
            return f"Role `{self.role.value}` is strictly read-only and cannot modify `{rel}`."

        if self.role == AgentRole.ORACLE_BUILDER:
            if rel in self.existing_test_files:
                return (
                    f"Oracle Builder cannot modify existing test file `{rel}`. "
                    "Implement the feature in source modules so existing tests continue to pass."
                )
            return None

        if self.role == AgentRole.VERIFIER_WRITER:
            filename = Path(rel).name
            is_feature_test = (
                rel.startswith("tests/test_feature")
                or filename.startswith("test_feature")
                or any(rel.startswith(p) for p in self.allowed_verifier_prefixes)
            )
            if not is_feature_test:
                return (
                    f"Behavioral Verifier Writer may only create/edit new feature test files "
                    f"(e.g. `tests/test_feature_*.py`), not `{rel}`."
                )
            if rel in self.existing_test_files:
                return f"Verifier Writer cannot overwrite pre-existing test file `{rel}`."
            return None

        return None
