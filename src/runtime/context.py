"""Per-agent isolated run context, trace recorder, and bounded observation store."""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from src.guardrails.evidence import EvidenceLedger
from src.runtime.budget import RequestBudget
from src.runtime.types import AgentEvent, ExecutionScope
from src.tools.registry import ToolRegistry

OBSERVATION_LIMIT = 12_000
RESULT_PAGE_LIMIT = 8_000
READ_TOOL_RESULT = "read_tool_result"
NESTED_OBSERVATION_LIMIT = 1_000
MAX_OBSERVATION_STORE_BYTES = 2_000_000

TOOL_OBSERVATION_LIMITS = {
    "list_fhir_records": 32_000,
    "read_check_ins": 40_000,
}


def encoded_prefix(text: str, budget: int) -> str:
    """Return the longest prefix whose JSON string encoding fits in budget characters."""
    used = 0
    for index, character in enumerate(text):
        used += len(json.dumps(character, ensure_ascii=False)) - 2
        if used > budget:
            return text[:index]
    return text


class ObservationStore:
    """Per-agent bounded store of truncated tool results with unguessable result IDs."""

    def __init__(self, *, max_bytes: int = MAX_OBSERVATION_STORE_BYTES) -> None:
        self._max_bytes = max_bytes
        self._entries: OrderedDict[str, str] = OrderedDict()
        self._total_bytes = 0

    @property
    def has_entries(self) -> bool:
        return bool(self._entries)

    @staticmethod
    def limit_for(tool_name: str, explicit_limit: float | None = None) -> float:
        if explicit_limit is not None:
            return explicit_limit
        if tool_name.startswith("consult_"):
            return float("inf")
        return TOOL_OBSERVATION_LIMITS.get(tool_name, OBSERVATION_LIMIT)

    def _put(self, result_id: str, text: str) -> None:
        size = len(text)
        if result_id in self._entries:
            self._total_bytes -= len(self._entries.pop(result_id))
        while self._entries and self._total_bytes + size > self._max_bytes:
            _, dropped = self._entries.popitem(last=False)
            self._total_bytes -= len(dropped)
        self._entries[result_id] = text
        self._total_bytes += size

    def prepare_for_model(
        self,
        tool_name: str,
        observation: Any,
        *,
        explicit_limit: float | None = None,
    ) -> tuple[str, int | None]:
        """Serialize observation for model input, returning (text, truncated_at_offset)."""
        if isinstance(observation, dict):
            observation = {k: v for k, v in observation.items() if not k.startswith("_")}
        text = json.dumps(observation, ensure_ascii=False)
        limit = self.limit_for(tool_name, explicit_limit)
        if len(text) <= limit or tool_name == READ_TOOL_RESULT:
            return text, None

        result_id = f"obs-{uuid.uuid4().hex[:10]}"
        self._put(result_id, text)
        wrapper = {
            "truncated": True,
            "result_id": result_id,
            "total_characters": len(text),
            "content": "",
            "next_offset": len(text),
            "read_with": READ_TOOL_RESULT,
        }
        overhead = len(json.dumps(wrapper, ensure_ascii=False))
        content = encoded_prefix(text, max(0, int(limit) - overhead))
        wrapper.update(content=content, next_offset=len(content))
        return json.dumps(wrapper, ensure_ascii=False), len(content)

    def read_page(
        self, result_id: str, *, offset: int = 0, limit: int = RESULT_PAGE_LIMIT
    ) -> dict[str, Any]:
        """Return one character-offset page of a stored oversized observation."""
        if result_id not in self._entries:
            raise ValueError("Tool result not found in this agent run.")
        text = self._entries[result_id]
        if offset > len(text):
            raise ValueError("offset exceeds the tool result length.")
        self._entries.move_to_end(result_id)
        content = encoded_prefix(text[offset : offset + limit], RESULT_PAGE_LIMIT)
        end = offset + len(content)
        return {
            "result_id": result_id,
            "content": content,
            "content_offset": offset,
            "total_characters": len(text),
            "next_offset": end if end < len(text) else None,
        }


class TraceRecorder:
    """Append-only structured trace for one agent turn or team run."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records: list[dict[str, Any]] = records if records is not None else []

    def append(self, entry: dict[str, Any]) -> None:
        self.records.append(entry)

    def extend(self, entries: list[dict[str, Any]]) -> None:
        self.records.extend(entries)


@dataclass
class AgentRunContext:
    """Isolated runtime state owned by one agent execution."""

    agent_name: str
    tools: ToolRegistry
    budget: RequestBudget
    scope: ExecutionScope = field(default_factory=ExecutionScope)
    observations: ObservationStore = field(default_factory=ObservationStore)
    evidence: EvidenceLedger = field(default_factory=EvidenceLedger)
    trace: TraceRecorder = field(default_factory=TraceRecorder)
    governed: bool = True
    staged_repair: bool = False
    repair: bool = True
    max_final_repair_rounds: int | None = None
    single_self_review_passes: int = 0
    single_self_review_tools: bool = False
    event_sink: Callable[[AgentEvent], Awaitable[None]] | None = None
