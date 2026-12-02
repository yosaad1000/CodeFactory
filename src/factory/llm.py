"""Unified LLM client supporting Anthropic (with prompt caching), Gemini 4, and OpenRouter."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx
from google import genai

from factory.config import FactoryConfig, ThinkingLevel
from factory.models import LLMUsageStats


@dataclass
class ToolCall:
    """Normalized function/tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMMessage:
    """Provider-agnostic conversation message."""

    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False


@dataclass
class LLMToolSchema:
    """Tool definition passed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized completion response."""

    text: str
    tool_calls: list[ToolCall]
    provider: str
    model: str
    interaction_id: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    thought_tokens: int = 0
    stop_reason: str = "completed"
    reasoning: str = ""


def _extract_json_object(text: str) -> Any:
    """Parse JSON from raw text or fenced markdown blocks."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _estimate_anthropic_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int,
    cache_read_tokens: int,
) -> float:
    low = model.lower()
    if "haiku" in low:
        in_rate, cw_rate, cr_rate, out_rate = 1.0, 1.25, 0.10, 5.0
    elif "opus" in low:
        in_rate, cw_rate, cr_rate, out_rate = 15.0, 18.75, 1.50, 75.0
    else:
        # Sonnet 4.x pricing per 1M tokens
        in_rate, cw_rate, cr_rate, out_rate = 3.0, 3.75, 0.30, 15.0
    return (
        input_tokens * in_rate
        + cache_creation_tokens * cw_rate
        + cache_read_tokens * cr_rate
        + output_tokens * out_rate
    ) / 1_000_000.0


def _messages_to_gemini_input(messages: list[LLMMessage], previous_interaction_id: str | None) -> Any:
    if previous_interaction_id:
        trailing_tools: list[dict[str, Any]] = []
        for msg in reversed(messages):
            if msg.role == "tool":
                trailing_tools.append(
                    {
                        "type": "function_result",
                        "call_id": msg.tool_call_id or "call_0",
                        "name": msg.tool_name or "tool",
                        "result": msg.content,
                        "is_error": msg.is_error,
                    }
                )
            else:
                break
        if trailing_tools:
            return list(reversed(trailing_tools))
        for msg in reversed(messages):
            if msg.role == "user":
                return msg.content
        return ""

    if len(messages) == 1 and messages[0].role == "user":
        return messages[0].content

    parts: list[str] = []
    for msg in messages:
        if msg.role == "user":
            parts.append(f"[USER]\n{msg.content}")
        elif msg.role == "assistant":
            if msg.content:
                parts.append(f"[ASSISTANT]\n{msg.content}")
            for tc in msg.tool_calls:
                parts.append(f"[TOOL_CALL {tc.name}]\n{json.dumps(tc.arguments)}")
        elif msg.role == "tool":
            parts.append(f"[TOOL_RESULT {msg.tool_name}]\n{msg.content}")
    return "\n\n".join(parts)


class LLMRouter:
    """Cost-capped LLM client with Anthropic prompt caching and Gemini 4 / OpenRouter support."""

    def __init__(
        self,
        config: FactoryConfig,
        *,
        anthropic_client: Any | None = None,
        gemini_client: Any | None = None,
    ) -> None:
        self.config = config
        worker = (
            config.anthropic_model
            if config.provider == "anthropic"
            else config.gemini_worker_model
            if config.provider == "gemini"
            else config.openrouter_model
        )
        planner = config.gemini_planner_model if config.provider == "gemini" else worker
        self.stats = LLMUsageStats(
            provider=config.provider,
            worker_model=worker,
            planner_model=planner,
        )
        self._anthropic = anthropic_client or (
            anthropic.Anthropic(api_key=config.anthropic_api_key, timeout=config.request_timeout_sec)
            if config.anthropic_api_key
            else None
        )
        self._gemini = gemini_client or (
            genai.Client(api_key=config.gemini_api_key)
            if config.gemini_api_key
            else None
        )
        self._http = httpx.Client(timeout=config.request_timeout_sec)
        self._openrouter_keys: list[str] = [
            k for k in (config.openrouter_api_key, config.openrouter_fallback_api_key) if k
        ]
        self._openrouter_key_idx = 0

    def close(self) -> None:
        self._http.close()

    def _enforce_budget(self) -> None:
        if self.stats.total_calls >= self.config.max_llm_calls:
            raise RuntimeError(
                f"LLM call budget exceeded ({self.stats.total_calls}/{self.config.max_llm_calls})."
            )
        if self.stats.estimated_cost_usd >= self.config.max_cost_usd:
            raise RuntimeError(
                f"USD spend cap reached (${self.stats.estimated_cost_usd:.4f} >= ${self.config.max_cost_usd:.2f})."
            )

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        system: str = "",
        tools: list[LLMToolSchema] | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevel = "medium",
        previous_interaction_id: str | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self._enforce_budget()
        if self.config.provider == "anthropic":
            return self._call_anthropic(
                messages=messages,
                system=system,
                tools=tools,
                max_tokens=max_tokens or self.config.anthropic_max_tokens,
                model=model or self.config.anthropic_model,
            )
        if self.config.provider == "gemini":
            return self._call_gemini(
                messages=messages,
                system=system,
                tools=tools,
                max_tokens=max_tokens,
                model=model or self.config.gemini_worker_model,
                thinking_level=thinking_level,
                previous_interaction_id=previous_interaction_id,
            )
        return self._call_openrouter(
            messages=messages,
            system=system,
            tools=tools,
            max_tokens=max_tokens or 16384,
            model=model or self.config.openrouter_model,
            json_mode=json_mode,
        )

    def complete_json(
        self,
        messages: list[LLMMessage],
        *,
        system: str = "",
        max_tokens: int | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevel = "medium",
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Request a strict JSON object response and retry once on malformed JSON."""
        effective_system = (
            f"{system}\n\nRespond ONLY with a single valid JSON object. Do not wrap in markdown or prose."
        ).strip()
        convo = list(messages)
        last_err: Exception | None = None
        for attempt in range(2):
            resp = self.complete(
                messages=convo,
                system=effective_system,
                tools=None,
                max_tokens=max_tokens,
                model=model,
                thinking_level=thinking_level,
                json_mode=True,
            )
            try:
                return _extract_json_object(resp.text), resp
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                if attempt == 0:
                    convo.append(LLMMessage(role="assistant", content=resp.text))
                    convo.append(
                        LLMMessage(
                            role="user",
                            content=(
                                f"Your output was not valid JSON ({exc}). "
                                "Output ONLY a valid, complete JSON object with properly escaped quotes and no prose."
                            ),
                        )
                    )
        assert last_err is not None
        raise last_err

    def _call_anthropic(
        self,
        *,
        messages: list[LLMMessage],
        system: str,
        tools: list[LLMToolSchema] | None,
        max_tokens: int,
        model: str,
    ) -> LLMResponse:
        if self._anthropic is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured in .env or environment.")

        anth_messages: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg.role == "user":
                anth_messages.append(
                    {"role": "user", "content": [{"type": "text", "text": msg.content}]}
                )
                i += 1
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                anth_messages.append({"role": "assistant", "content": blocks})
                i += 1
            elif msg.role == "tool":
                tool_blocks: list[dict[str, Any]] = []
                while i < len(messages) and messages[i].role == "tool":
                    tmsg = messages[i]
                    tool_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tmsg.tool_call_id or "call_0",
                            "content": tmsg.content,
                            "is_error": tmsg.is_error,
                        }
                    )
                    i += 1
                anth_messages.append({"role": "user", "content": tool_blocks})
            else:
                i += 1

        use_cache = self.config.enable_prompt_caching
        if use_cache and len(anth_messages) >= 2:
            # Mark prefix breakpoint on the second-to-last message so prior turns hit prompt cache
            target_blocks = anth_messages[-2]["content"]
            if isinstance(target_blocks, list) and target_blocks:
                target_blocks[-1]["cache_control"] = {"type": "ephemeral"}

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": min(max_tokens, self.config.anthropic_max_tokens),
            "messages": anth_messages,
        }
        if system:
            if use_cache:
                kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                kwargs["system"] = system

        if tools:
            anth_tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
            if use_cache and anth_tools:
                anth_tools[-1]["cache_control"] = {"type": "ephemeral"}
            kwargs["tools"] = anth_tools

        last_exc: Exception | None = None
        resp = None
        for attempt in range(max(1, self.config.max_retries)):
            try:
                resp = self._anthropic.messages.create(**kwargs)
                break
            except (
                anthropic.APIConnectionError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
            ) as exc:
                last_exc = exc
                self.stats.errors.append(f"anthropic_attempt_{attempt + 1}: {str(exc)[:250]}")
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if resp is None:
            assert last_exc is not None
            raise last_exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if isinstance(block.input, dict) else {},
                    )
                )

        usage = getattr(resp, "usage", None)
        in_toks = int(getattr(usage, "input_tokens", 0) or 0)
        out_toks = int(getattr(usage, "output_tokens", 0) or 0)
        cw_toks = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cr_toks = int(getattr(usage, "cache_read_input_tokens", 0) or 0)

        self.stats.total_calls += 1
        self.stats.prompt_tokens += in_toks
        self.stats.completion_tokens += out_toks
        self.stats.cache_creation_tokens += cw_toks
        self.stats.cache_read_tokens += cr_toks
        self.stats.estimated_cost_usd += _estimate_anthropic_cost(
            resp.model, in_toks, out_toks, cw_toks, cr_toks
        )

        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            provider="anthropic",
            model=resp.model,
            prompt_tokens=in_toks,
            completion_tokens=out_toks,
            cache_creation_tokens=cw_toks,
            cache_read_tokens=cr_toks,
            stop_reason=str(resp.stop_reason or "end_turn"),
        )

    def _call_gemini(
        self,
        *,
        messages: list[LLMMessage],
        system: str,
        tools: list[LLMToolSchema] | None,
        max_tokens: int | None,
        model: str,
        thinking_level: ThinkingLevel,
        previous_interaction_id: str | None,
    ) -> LLMResponse:
        if self._gemini is None:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env or environment.")

        effective_max = max(max_tokens or self.config.gemini_max_output_tokens, 32768)
        kwargs: dict[str, Any] = {
            "model": model,
            "input": _messages_to_gemini_input(messages, previous_interaction_id),
            "generation_config": {
                "thinking_level": thinking_level,
                "max_output_tokens": effective_max,
            },
        }
        if system:
            kwargs["system_instruction"] = system
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in tools
            ]

        last_exc: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            try:
                interaction = self._gemini.interactions.create(**kwargs)
                steps = getattr(interaction, "steps", None) or []
                tool_calls: list[ToolCall] = []
                for idx, step in enumerate(steps):
                    if getattr(step, "type", None) == "function_call":
                        raw_args = getattr(step, "arguments", None) or {}
                        tool_calls.append(
                            ToolCall(
                                id=str(getattr(step, "id", None) or f"gem_call_{idx}"),
                                name=str(getattr(step, "name", "")),
                                arguments=dict(raw_args) if isinstance(raw_args, dict) else {},
                            )
                        )
                usage = getattr(interaction, "usage", None)
                in_toks = int(getattr(usage, "total_input_tokens", 0) or 0)
                out_toks = int(getattr(usage, "total_output_tokens", 0) or 0)
                th_toks = int(getattr(usage, "total_thought_tokens", 0) or 0)

                self.stats.total_calls += 1
                self.stats.prompt_tokens += in_toks
                self.stats.completion_tokens += out_toks
                self.stats.thought_tokens += th_toks

                return LLMResponse(
                    text=str(getattr(interaction, "output_text", None) or ""),
                    tool_calls=tool_calls,
                    provider="gemini",
                    model=str(getattr(interaction, "model", None) or model),
                    interaction_id=str(getattr(interaction, "id", "") or ""),
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    thought_tokens=th_toks,
                    stop_reason=str(getattr(interaction, "status", "completed") or "completed"),
                )
            except Exception as exc:
                last_exc = exc
                self.stats.errors.append(f"gemini_attempt_{attempt + 1}: {str(exc)[:250]}")
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _call_openrouter(
        self,
        *,
        messages: list[LLMMessage],
        system: str,
        tools: list[LLMToolSchema] | None,
        max_tokens: int,
        model: str,
        json_mode: bool,
    ) -> LLMResponse:
        if not self._openrouter_keys:
            raise RuntimeError("OPEN_ROUTER_API_KEY (or OAPI_KEY2) is not configured in .env or environment.")

        oa_messages: list[dict[str, Any]] = []
        if system:
            oa_messages.append({"role": "system", "content": system})
        for msg in messages:
            if msg.role == "user":
                oa_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in msg.tool_calls
                    ]
                oa_messages.append(entry)
            elif msg.role == "tool":
                oa_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_0",
                        "content": msg.content,
                    }
                )

        payload: dict[str, Any] = {"model": model, "messages": oa_messages, "max_tokens": max_tokens}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto"
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self.config.openrouter_base_url.rstrip('/')}/chat/completions"
        resp = None
        while self._openrouter_key_idx < len(self._openrouter_keys):
            active_key = self._openrouter_keys[self._openrouter_key_idx]
            try:
                resp = self._http.post(
                    url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {active_key}",
                        "Content-Type": "application/json",
                    },
                )
            except httpx.HTTPError as exc:
                self.stats.errors.append(
                    f"openrouter_key_{self._openrouter_key_idx + 1}_transport ({exc}), failing over"
                )
                if self._openrouter_key_idx + 1 < len(self._openrouter_keys):
                    self._openrouter_key_idx += 1
                    continue
                raise RuntimeError(f"OpenRouter transport error: {exc}") from exc
            if resp.status_code == 200:
                break
            body_low = resp.text.lower()
            should_failover = resp.status_code in (401, 402, 403, 429) or any(
                tok in body_low for tok in ("rate limit", "rate_limit", "credit", "quota", "limit exceeded")
            )
            if should_failover and self._openrouter_key_idx + 1 < len(self._openrouter_keys):
                self.stats.errors.append(
                    f"openrouter_key_{self._openrouter_key_idx + 1}_failed (HTTP {resp.status_code}), failing over to OAPI_KEY2"
                )
                self._openrouter_key_idx += 1
                continue
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:400]}")

        assert resp is not None
        if resp.status_code != 200:
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:400]}")

        data = resp.json()
        choice = data["choices"][0]
        message = choice.get("message", {})
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_arguments": str(raw_args)}
            parsed_calls.append(
                ToolCall(id=tc.get("id") or f"or_call_{idx}", name=fn.get("name", ""), arguments=args)
            )
        usage = data.get("usage") or {}
        in_toks = int(usage.get("prompt_tokens") or 0)
        out_toks = int(usage.get("completion_tokens") or 0)
        self.stats.total_calls += 1
        self.stats.prompt_tokens += in_toks
        self.stats.completion_tokens += out_toks
        return LLMResponse(
            text=message.get("content") or "",
            tool_calls=parsed_calls,
            provider="openrouter",
            model=data.get("model") or model,
            prompt_tokens=in_toks,
            completion_tokens=out_toks,
            stop_reason=str(choice.get("finish_reason") or "stop"),
        )
