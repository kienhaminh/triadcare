"""Core runtime types, events, message kinds, and consultation executor protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from src.guardrails.evidence import ConsultationHandback
    from src.runtime.context import AgentRunContext


class MessageKind(str, Enum):
    """Explicit classification of stored conversation messages."""

    PHYSICIAN = "physician"
    TASK_NOTIFICATION = "task_notification"
    REVIEW_DECISION = "review_decision"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class TurnMessage:
    """Typed conversation message across workspace, memory, and specialist views."""

    id: str
    role: str
    content: str
    kind: MessageKind
    status: str = "done"
    created_at: str | None = None
    events: tuple[dict[str, Any], ...] = ()
    task_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionScope:
    """Authoritative patient, temporal, and audience boundary for one agent run."""

    patient_id: str | None = None
    as_of: str | None = None
    audience: str = "doctor"
    participant_id: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized non-error response from LLMGateway."""

    message: dict[str, Any]
    model: str
    provider: str | None
    usage: dict[str, Any] | None
    finish_reason: str


@dataclass(frozen=True)
class ReasoningEvent:
    """Emitted when the model produces reasoning tokens during streaming."""

    type: str = "reasoning"


@dataclass(frozen=True)
class TextDeltaEvent:
    """Verified user-visible text delta."""

    text: str
    type: str = "content"


@dataclass(frozen=True)
class ToolStartEvent:
    """Emitted right before a tool begins executing."""

    call_id: str
    agent: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None
    type: str = "tool_start"


@dataclass(frozen=True)
class ToolEndEvent:
    """Emitted right after a tool finishes executing."""

    call_id: str
    agent: str
    name: str
    duration_ms: int
    observation: Any = None
    error: str | None = None
    type: str = "tool_end"


@dataclass(frozen=True)
class CitationRepairEvent:
    """Workflow-internal event emitted when CitationGuard triggers a hidden repair step."""

    agent: str
    unresolved: tuple[str, ...]
    type: str = "citation_repair"


@dataclass(frozen=True)
class TurnCompletedEvent:
    """Final event emitted when an AgentLoop run produces a complete answer."""

    response: LLMResponse
    answer: str
    type: str = "result"


AgentEvent = (
    ReasoningEvent
    | TextDeltaEvent
    | ToolStartEvent
    | ToolEndEvent
    | CitationRepairEvent
    | TurnCompletedEvent
)


@dataclass(frozen=True)
class ConsultationRequest:
    """Validated consultation request passed from Doctor to a ConsultationExecutor."""

    specialist: str
    question: str
    why: str | None = None
    scope: dict[str, Any] = field(default_factory=dict)
    expected_return: tuple[str, ...] = ()
    context: tuple[dict[str, Any], ...] = ()
    continues: str | None = None
    run_in_background: bool = False


class ConsultationExecutor(Protocol):
    """Seam between Doctor delegation tools and inline/background execution."""

    background: bool

    async def consult(
        self, specialist: str, raw_args: dict[str, Any], ctx: AgentRunContext
    ) -> ConsultationHandback | dict[str, Any]: ...
