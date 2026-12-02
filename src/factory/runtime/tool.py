"""Pydantic-validated tool wrapper and OpenCode-style output truncation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar
from pydantic import BaseModel, ValidationError

from factory.llm import LLMToolSchema

MAX_OUTPUT_BYTES = 50 * 1024  # 50 KB
MAX_OUTPUT_LINES = 2000

TArgs = TypeVar("TArgs", bound=BaseModel)


def truncate_output(text: str, max_bytes: int = MAX_OUTPUT_BYTES, max_lines: int = MAX_OUTPUT_LINES) -> tuple[str, bool]:
    """Truncate tool output to 50 KB / 2000 lines with pagination hint."""
    lines = text.splitlines(keepends=True)
    truncated = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    joined = "".join(lines)
    encoded = joined.encode("utf-8", errors="replace")
    if len(encoded) > max_bytes:
        joined = encoded[:max_bytes].decode("utf-8", errors="ignore")
        truncated = True
    if truncated:
        joined += (
            "\n\n[OUTPUT TRUNCATED: exceeded 50 KB / 2000 lines limit. "
            "Use offset/limit pagination or narrower grep/path filters to view more.]"
        )
    return joined, truncated


@dataclass
class ToolResult:
    """Normalized result returned from executing a tool."""

    output: str
    is_error: bool = False
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    """Execution context passed to every tool invocation."""

    workspace_root: Path
    role: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ToolDefinition(Generic[TArgs]):
    """Declarative tool definition with Pydantic schema validation."""

    def __init__(
        self,
        name: str,
        description: str,
        args_schema: type[TArgs],
        handler: Callable[[TArgs, ToolContext], ToolResult],
        *,
        mutating: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self.args_schema = args_schema
        self.handler = handler
        self.mutating = mutating

    def to_llm_schema(self) -> LLMToolSchema:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return LLMToolSchema(
            name=self.name,
            description=self.description,
            parameters=schema,
        )

    def execute(self, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            parsed = self.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                output=f"Invalid arguments for tool `{self.name}`:\n{exc}",
                is_error=True,
            )
        try:
            result = self.handler(parsed, ctx)
        except Exception as exc:
            return ToolResult(
                output=f"Tool `{self.name}` failed with {type(exc).__name__}: {exc}",
                is_error=True,
            )
        capped, was_truncated = truncate_output(result.output)
        return ToolResult(
            output=capped,
            is_error=result.is_error,
            truncated=result.truncated or was_truncated,
            metadata=result.metadata,
        )


class ToolRegistry:
    """Registry holding the concrete tools exposed to an agent turn."""

    def __init__(self, tools: list[ToolDefinition[Any]] | None = None) -> None:
        self._tools: dict[str, ToolDefinition[Any]] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: ToolDefinition[Any]) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition[Any] | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def llm_schemas(self) -> list[LLMToolSchema]:
        return [t.to_llm_schema() for t in self._tools.values()]

    def execute(self, name: str, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                output=f"Tool `{name}` is not permitted or not registered for role `{ctx.role}`.",
                is_error=True,
            )
        return tool.execute(raw_args, ctx)
