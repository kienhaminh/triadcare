"""Environment configuration loaders, one module per domain."""

from src.infra.config._env import ConfigError
from src.infra.config.agent import AgentSettings, agent_settings
from src.infra.config.database import DatabaseSettings, database_settings
from src.infra.config.evaluation import JudgeSettings, judge_settings
from src.infra.config.fhir import FHIRSettings, fhir_settings
from src.infra.config.imaging import ImagingSettings, imaging_settings
from src.infra.config.llm import LLMSettings, llm_settings

__all__ = [
    "AgentSettings",
    "ConfigError",
    "DatabaseSettings",
    "FHIRSettings",
    "ImagingSettings",
    "JudgeSettings",
    "LLMSettings",
    "agent_settings",
    "database_settings",
    "fhir_settings",
    "imaging_settings",
    "judge_settings",
    "llm_settings",
    "validate_all",
]


def validate_all() -> None:
    """Load every settings object once so invalid values fail at startup."""
    for load in (
        agent_settings,
        database_settings,
        fhir_settings,
        imaging_settings,
        judge_settings,
        llm_settings,
    ):
        load()
