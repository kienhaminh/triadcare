"""Centralized experiment settings for fast ablations and reproducible runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.infra.config import ConfigError
from src.infra.config._env import env_str
from src.infra.config.agent import agent_settings
from src.infra.config.llm import llm_settings


def _env_flag(name: str, default: bool) -> bool:
    raw = env_str(name).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true/false or 1/0.")


def _env_optional_nonneg_int(name: str) -> int | None:
    raw = env_str(name).strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"{name} must be a non-negative integer.") from error
    if value < 0:
        raise ConfigError(f"{name} must be a non-negative integer.")
    return value


@dataclass(frozen=True)
class ExperimentConfig:
    """Single source of truth for prompt, model, and governance ablation knobs."""

    condition: str = "full"
    model: str = ""
    reasoning_effort: str = "medium"
    temperature: float | None = None
    max_requests: int = 64
    governed: bool = True
    single_agent: bool = False
    structured_handback: bool = True
    synthesis_guard: bool = True
    unquoted_retrieved_index: bool = True
    specialist_governance: bool = True
    source_attachment: bool = True
    grounding_verifier: bool = True
    staged_repair: bool = True
    repair: bool = True
    max_final_repair_rounds: int | None = None
    single_self_review_passes: int = 0
    single_self_review_tools: bool = False
    verifier_model: str | None = None
    prompt_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        *,
        condition: str = "full",
        prompt_dir: Path | None = None,
    ) -> ExperimentConfig:
        llm_cfg = llm_settings()
        agent_cfg = agent_settings()
        governed = condition != "full_ungoverned"
        single_agent = condition == "single_agent"
        multi_governed = governed and not single_agent and condition != "multi_same_gov"
        # AGENT_REPAIR=0 keeps every check and logs its issues, but sends no repair request.
        repair = _env_flag("AGENT_REPAIR", True)
        self_review = _env_optional_nonneg_int("AGENT_SINGLE_SELF_REVIEW") if single_agent else None
        return cls(
            condition=condition,
            model=llm_cfg.model,
            reasoning_effort=llm_cfg.reasoning_effort,
            temperature=llm_cfg.temperature,
            max_requests=agent_cfg.max_requests,
            governed=governed,
            single_agent=single_agent,
            structured_handback=(
                multi_governed and _env_flag("AGENT_STRUCTURED_HANDBACK", True)
            ),
            synthesis_guard=governed and _env_flag("AGENT_SYNTHESIS_GUARD", True),
            unquoted_retrieved_index=(
                multi_governed and _env_flag("AGENT_UNQUOTED_INDEX", True)
            ),
            specialist_governance=(
                multi_governed and _env_flag("AGENT_SPECIALIST_GOVERNANCE", True)
            ),
            source_attachment=(
                multi_governed and _env_flag("AGENT_SOURCE_ATTACHMENT", True)
            ),
            grounding_verifier=(
                governed and _env_flag("AGENT_GROUNDING_VERIFIER", True)
            ),
            staged_repair=governed and repair and _env_flag("AGENT_STAGED_REPAIR", True),
            repair=repair,
            max_final_repair_rounds=(
                _env_optional_nonneg_int("AGENT_MAX_FINAL_REPAIR_ROUNDS") if governed else None
            ),
            single_self_review_passes=self_review or 0,
            single_self_review_tools=(
                bool(self_review) and _env_flag("AGENT_SINGLE_SELF_REVIEW_TOOLS", False)
            ),
            verifier_model=env_str("AGENT_VERIFIER_MODEL") or None,
            prompt_dir=prompt_dir,
        )
