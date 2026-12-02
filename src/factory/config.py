"""Configuration and environment loading for Coding Task Factory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

ThinkingLevel = Literal["low", "medium", "high", "xhigh"]
ProviderType = Literal["anthropic", "gemini", "openrouter"]


def load_dotenv(
    env_path: Path | None = None,
    *,
    override_keys: tuple[str, ...] = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPEN_ROUTER_API_KEY", "OAPI_KEY2"),
) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ."""
    target = env_path or Path(".env")
    loaded: dict[str, str] = {}
    if not target.is_file():
        return loaded
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        k = key.strip()
        v = value.strip().strip('"').strip("'")
        loaded[k] = v
        if k in override_keys and v:
            os.environ[k] = v
        else:
            os.environ.setdefault(k, v)
    return loaded


class FactoryConfig(BaseModel):
    """Runtime settings for the 5-stage Coding Task Factory pipeline."""

    provider: ProviderType = "anthropic"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-6"
    anthropic_max_tokens: int = 8192
    enable_prompt_caching: bool = True

    gemini_api_key: str | None = None
    gemini_worker_model: str = "gemini-4-hydrogen"
    gemini_planner_model: str = "gemini-4-hydrogen"
    explorer_thinking_level: ThinkingLevel = "medium"
    planner_thinking_level: ThinkingLevel = "high"
    critic_thinking_level: ThinkingLevel = "medium"
    oracle_thinking_level: ThinkingLevel = "high"
    verifier_thinking_level: ThinkingLevel = "medium"
    gemini_max_output_tokens: int = 32768

    openrouter_api_key: str | None = None
    openrouter_fallback_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"

    # Strict cost & turn guardrails
    max_llm_calls: int = 45
    max_cost_usd: float = 0.75
    max_retries: int = 2
    request_timeout_sec: float = 90.0
    default_max_turns: int = 12
    doom_loop_threshold: int = 3
    compaction_char_threshold: int = 24_000
    output_dir: Path = Field(default_factory=lambda: Path("output"))

    @classmethod
    def from_env(cls, env_path: Path | None = None, **overrides: object) -> "FactoryConfig":
        """Construct configuration from .env and process environment variables."""
        load_dotenv(env_path)
        data: dict[str, object] = {
            "anthropic_api_key": os.environ.get("ANTHROPIC_API_KEY"),
            "gemini_api_key": os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
            "openrouter_api_key": os.environ.get("OPEN_ROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY"),
            "openrouter_fallback_api_key": os.environ.get("OAPI_KEY2"),
        }
        if os.environ.get("LLM_PROVIDER"):
            data["provider"] = os.environ["LLM_PROVIDER"]
        if os.environ.get("ANTHROPIC_MODEL"):
            data["anthropic_model"] = os.environ["ANTHROPIC_MODEL"]
        if os.environ.get("GEMINI_WORKER_MODEL"):
            data["gemini_worker_model"] = os.environ["GEMINI_WORKER_MODEL"]
        if os.environ.get("GEMINI_PLANNER_MODEL"):
            data["gemini_planner_model"] = os.environ["GEMINI_PLANNER_MODEL"]
        if os.environ.get("OPENROUTER_MODEL"):
            data["openrouter_model"] = os.environ["OPENROUTER_MODEL"]
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls.model_validate(data)

    def model_for(self, *, is_planner: bool = False) -> str:
        """Return the active model identifier for the configured provider."""
        if self.provider == "gemini":
            return self.gemini_planner_model if is_planner else self.gemini_worker_model
        if self.provider == "openrouter":
            return self.openrouter_model
        return self.anthropic_model
