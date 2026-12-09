"""OpenRouter request configuration."""

from __future__ import annotations

from dataclasses import dataclass

from src.infra.config._env import ConfigError, env_float, env_int, env_str

DEFAULT_MODEL = "openai/gpt-6-luna"
DEFAULT_REASONING = "medium"
MAX_OUTPUT_TOKENS = 16384
MAX_TIMEOUT_SECONDS = 300
REQUEST_DEADLINE_SECONDS = 900
_UNBOUNDED = 2**31 - 1
_POSITIVE_REQUEST_LIMITS = "LLM_MAX_OUTPUT_TOKENS and LLM_TIMEOUT_SECONDS must be positive."
_POSITIVE_DEADLINE = "LLM_REQUEST_DEADLINE_SECONDS must be positive."


@dataclass(frozen=True)
class LLMSettings:
    """Validated OpenRouter generation and timeout configuration."""

    api_key: str
    model: str
    reasoning_effort: str
    temperature: float | None
    max_output_tokens: int
    timeout_seconds: float
    deadline_seconds: float
    session_id: str | None
    transport: str = "openrouter"
    service_tier: str | None = None


def llm_settings() -> LLMSettings:
    transport = env_str("LLM_TRANSPORT", "openrouter")
    if transport not in {"openrouter", "chatgpt"}:
        raise ConfigError("LLM_TRANSPORT must be openrouter or chatgpt.")
    if transport == "chatgpt" and env_str("LLM_TEMPERATURE"):
        raise ConfigError("ChatGPT plan requests do not support LLM_TEMPERATURE.")
    tier = env_str("CHATGPT_SERVICE_TIER") or None
    if transport == "chatgpt" and tier not in {None, "priority"}:
        raise ConfigError("Set CHATGPT_SERVICE_TIER to priority or leave it unset.")
    return LLMSettings(
        service_tier=tier if transport == "chatgpt" else None,
        transport=transport,
        api_key=env_str("OPENROUTER_API_KEY"),
        model=env_str("LLM_MODEL", DEFAULT_MODEL),
        reasoning_effort=env_str("LLM_REASONING_EFFORT", DEFAULT_REASONING),
        temperature=(
            env_float("LLM_TEMPERATURE", 0, minimum=0, maximum=2)
            if env_str("LLM_TEMPERATURE")
            else None
        ),
        max_output_tokens=env_int(
            "LLM_MAX_OUTPUT_TOKENS",
            MAX_OUTPUT_TOKENS,
            minimum=1,
            maximum=_UNBOUNDED,
            message=_POSITIVE_REQUEST_LIMITS,
        ),
        timeout_seconds=env_float(
            "LLM_TIMEOUT_SECONDS",
            MAX_TIMEOUT_SECONDS,
            minimum=1e-9,
            maximum=float(_UNBOUNDED),
            message=_POSITIVE_REQUEST_LIMITS,
        ),
        deadline_seconds=env_float(
            "LLM_REQUEST_DEADLINE_SECONDS",
            REQUEST_DEADLINE_SECONDS,
            minimum=1e-9,
            maximum=float(_UNBOUNDED),
            message=_POSITIVE_DEADLINE,
        ),
        session_id=env_str("LLM_SESSION_ID") or None,
    )
