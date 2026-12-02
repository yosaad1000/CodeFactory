"""Custom ReAct agent loop with diagnostics feedback, doom-loop guard, and compaction."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from factory.config import ThinkingLevel
from factory.llm import LLMMessage, LLMRouter, LLMToolSchema
from factory.runtime.permissions import AgentRole, filter_registry_for_role
from factory.runtime.tool import ToolContext, ToolRegistry


@dataclass
class AgentLoopResult:
    """Outcome of executing a role-scoped ReAct agent loop."""

    final_text: str
    turns_used: int
    aborted_doom_loop: bool = False
    exhausted_max_turns: bool = False
    tool_history: list[dict[str, Any]] = field(default_factory=list)


def _canonical_call_key(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, default=str)}"


def _compact_old_tool_messages(
    messages: list[LLMMessage],
    *,
    char_threshold: int = 120_000,
    keep_recent_messages: int = 8,
) -> list[LLMMessage]:
    """Shrink bulky older tool outputs while keeping recent context intact."""
    total_chars = sum(len(m.content or "") for m in messages)
    if total_chars <= char_threshold or len(messages) <= keep_recent_messages:
        return messages

    cutoff = len(messages) - keep_recent_messages
    compacted: list[LLMMessage] = []
    for idx, msg in enumerate(messages):
        if idx < cutoff and msg.role == "tool" and len(msg.content) > 600:
            preview = msg.content[:300].rstrip()
            compacted.append(
                LLMMessage(
                    role="tool",
                    content=f"[COMPACTED HISTORICAL OUTPUT ({len(msg.content)} chars)]\n{preview}\n...",
                    tool_call_id=msg.tool_call_id,
                    tool_name=msg.tool_name,
                )
            )
        else:
            compacted.append(msg)
    return compacted


class AgentLoop:
    """Role-scoped OpenCode-primitive ReAct loop."""

    def __init__(
        self,
        *,
        llm: LLMRouter,
        full_registry: ToolRegistry,
        role: AgentRole,
        workspace_root: Path,
        max_turns: int = 25,
        doom_loop_threshold: int = 3,
        compaction_char_threshold: int = 40_000,
        model: str | None = None,
        thinking_level: ThinkingLevel = "medium",
        progress_cb: Callable[[str], None] | None = None,
    ) -> None:
        self.llm = llm
        self.role = role
        self.registry = filter_registry_for_role(full_registry, role)
        self.workspace_root = workspace_root
        self.max_turns = max_turns
        self.doom_loop_threshold = doom_loop_threshold
        self.compaction_char_threshold = compaction_char_threshold
        self.model = model
        self.thinking_level: ThinkingLevel = thinking_level
        self.progress_cb = progress_cb

    def run(self, *, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> AgentLoopResult:
        messages: list[LLMMessage] = [LLMMessage(role="user", content=user_prompt)]
        schemas: list[LLMToolSchema] = self.registry.llm_schemas()
        ctx = ToolContext(workspace_root=self.workspace_root, role=self.role.value)

        consecutive_same = 0
        last_call_key = ""
        history: list[dict[str, Any]] = []
        prev_interaction_id: str | None = None

        for turn in range(1, self.max_turns + 1):
            before_len = sum(len(m.content or "") for m in messages)
            messages = _compact_old_tool_messages(
                messages,
                char_threshold=self.compaction_char_threshold,
            )
            if sum(len(m.content or "") for m in messages) < before_len:
                prev_interaction_id = None

            resp = self.llm.complete(
                messages=messages,
                system=system_prompt,
                tools=schemas if schemas else None,
                max_tokens=max_tokens,
                model=self.model,
                thinking_level=self.thinking_level,
                previous_interaction_id=prev_interaction_id,
            )
            if resp.interaction_id:
                prev_interaction_id = resp.interaction_id
            if self.progress_cb:
                tool_summary = ", ".join(tc.name for tc in resp.tool_calls) if resp.tool_calls else "final_response"
                self.progress_cb(
                    f"  [{self.role.value}] turn {turn}/{self.max_turns} via {resp.provider} ({resp.model}): {tool_summary}"
                )

            messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.text,
                    tool_calls=resp.tool_calls,
                )
            )

            if not resp.tool_calls:
                return AgentLoopResult(
                    final_text=resp.text,
                    turns_used=turn,
                    tool_history=history,
                )

            for tc in resp.tool_calls:
                call_key = _canonical_call_key(tc.name, tc.arguments)
                if call_key == last_call_key:
                    consecutive_same += 1
                else:
                    consecutive_same = 1
                    last_call_key = call_key

                if consecutive_same >= self.doom_loop_threshold:
                    history.append(
                        {
                            "turn": turn,
                            "tool": tc.name,
                            "args": tc.arguments,
                            "aborted": True,
                            "reason": "doom_loop_detected",
                        }
                    )
                    return AgentLoopResult(
                        final_text=resp.text or "Aborted due to repeated identical tool calls (doom loop).",
                        turns_used=turn,
                        aborted_doom_loop=True,
                        tool_history=history,
                    )

                result = self.registry.execute(tc.name, tc.arguments, ctx)
                if self.progress_cb and result.is_error:
                    first_line = result.output.splitlines()[0] if result.output else "error"
                    self.progress_cb(f"    -> {tc.name} ERROR: {first_line[:140]}")
                history.append(
                    {
                        "turn": turn,
                        "tool": tc.name,
                        "args": tc.arguments,
                        "is_error": result.is_error,
                        "truncated": result.truncated,
                        "output_chars": len(result.output),
                    }
                )
                observation = result.output
                if result.is_error:
                    observation = f"[TOOL DIAGNOSTIC / ERROR]\n{observation}"
                if turn >= max(1, self.max_turns - 2):
                    observation += (
                        f"\n\n[BUDGET NOTICE: Turn {turn}/{self.max_turns}. "
                        "Wrap up tool calls and provide your final complete response next turn.]"
                    )
                messages.append(
                    LLMMessage(
                        role="tool",
                        content=observation,
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        is_error=result.is_error,
                    )
                )

        # If turns exhausted while assistant still emitted tool calls with no final text,
        # force one tool-free synthesis turn so the caller gets a structured summary/JSON.
        messages.append(
            LLMMessage(
                role="user",
                content=(
                    "Tool budget reached. Do NOT request any more tools. "
                    "Produce your final complete response now based on what you observed."
                ),
            )
        )
        final_resp = self.llm.complete(
            messages=messages,
            system=system_prompt,
            tools=None,
            max_tokens=max_tokens,
            model=self.model,
            thinking_level=self.thinking_level,
            previous_interaction_id=prev_interaction_id,
        )
        return AgentLoopResult(
            final_text=final_resp.text,
            turns_used=self.max_turns,
            exhausted_max_turns=True,
            tool_history=history,
        )
