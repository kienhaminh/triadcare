"""Radiologist specialist agent backed by imaging catalog and analysis tools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.agents.base import SpecialistAgent, SpecialistConversationView
from src.agents.specs import RADIOLOGIST_SPEC, AgentSpec
from src.guardrails.base import OutputGuard
from src.runtime.llm import LLMGateway
from src.runtime.types import TurnMessage
from src.tools.imaging import build_imaging_tools
from src.tools.registry import ToolRegistry


def _registry(tools: Sequence[Any]) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


class RadiologistAgent(SpecialistAgent):
    """Specialist analyzing MRI, PET, and DTI imaging results."""

    def __init__(
        self,
        conversation: SpecialistConversationView | Sequence[TurnMessage | dict[str, Any]] = (),
        *,
        spec: AgentSpec | None = None,
        guard: OutputGuard | None = None,
        llm: LLMGateway | None = None,
        structured_handback: bool = False,
    ) -> None:
        active_spec = spec or RADIOLOGIST_SPEC
        super().__init__(
            name=active_spec.name,
            system_prompt=active_spec.prompt,
            conversation=conversation,
            tools=_registry(build_imaging_tools()),
            guard=guard,
            llm=llm,
            structured_handback=structured_handback,
        )
