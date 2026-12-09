"""Single-agent ablation baseline combining EHR, imaging, Care, and record tools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.agents.base import BaseAgent
from src.agents.specs import SINGLE_AGENT_SPEC, AgentSpec
from src.guardrails.base import OutputGuard
from src.runtime.llm import LLMGateway
from src.runtime.types import TurnMessage
from src.tools.care import build_care_tools
from src.tools.ehr import build_ehr_tools
from src.tools.imaging import build_imaging_tools
from src.tools.records import build_record_tools
from src.tools.registry import ToolRegistry


class SingleAgentBaseline(BaseAgent):
    """Single-agent baseline calling domain and record tools without consultations."""

    def __init__(
        self,
        conversation: Sequence[TurnMessage | dict[str, Any]] = (),
        *,
        request_id: str | None = None,
        spec: AgentSpec | None = None,
        system_prompt: str | None = None,
        guard: OutputGuard | None = None,
        llm: LLMGateway | None = None,
    ) -> None:
        active_spec = spec or SINGLE_AGENT_SPEC
        registry = ToolRegistry()
        for tool in (
            *build_ehr_tools(cursors={}),
            *build_imaging_tools(),
            *build_care_tools(),
            *build_record_tools(request_id=request_id),
        ):
            registry.register(tool)

        self.conversation = list(conversation)
        super().__init__(
            name=active_spec.name,
            system_prompt=system_prompt if system_prompt is not None else active_spec.prompt,
            tools=registry,
            guard=guard,
            llm=llm,
        )
