"""Agent runtime configuration: background consultations, concurrency, and budgets."""

from __future__ import annotations

from dataclasses import dataclass

from src.infra.config._env import env_float, env_int, env_str

MAX_REQUESTS = 64


@dataclass(frozen=True)
class AgentSettings:
    """Runtime limits for Doctor turns and background consultations."""

    task_wait_seconds: float
    fast_task_concurrency: int
    gpu_task_concurrency: int
    care_operator_token: str
    max_requests: int


def agent_settings() -> AgentSettings:
    return AgentSettings(
        task_wait_seconds=env_float("AGENT_TASK_WAIT_SECONDS", 20, minimum=0, maximum=600),
        fast_task_concurrency=env_int("AGENT_TASK_CONCURRENCY", 4, minimum=1, maximum=32),
        gpu_task_concurrency=env_int("IMAGING_CONCURRENCY", 2, minimum=1, maximum=16),
        care_operator_token=env_str("CARE_OPERATOR_TOKEN"),
        max_requests=env_int("AGENT_MAX_REQUESTS", MAX_REQUESTS, minimum=1, maximum=1024),
    )
