"""Typed specialist consultation and background task-control tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import ConfigDict, Field

from src.guardrails.evidence import ConsultationHandback
from src.runtime.types import ConsultationExecutor
from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext

_CONSULTATION_OBSERVATION_LIMIT = float("inf")
_BACKGROUND_NOTE = (
    " The consultation runs as a task. If it does not end within a short "
    "wait it continues in the background and returns a task_id; its result "
    "arrives later as a task notification. Set run_in_background to true for "
    "work known to be slow, such as imaging analysis."
)

_SPECIALIST_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "ehr",
        "EHR Agent",
        (
            "EHR queries the configured FHIR server. It can count or list accessible patients "
            "without a patient ID, resolve a patient from a name or partial identifier, and "
            "query clinical records. Put the patient ID in scope, or the name in the "
            "question. Name the resource types and dates in scope when known. The supplied chat is "
            "context, not evidence. The specialist cites fhir: source IDs inline and names what EHR "
            "did not read. "
        ),
    ),
    (
        "radiologist",
        "Radiologist Agent",
        (
            "Radiologist can list catalogued MRI/PET/DTI studies and run the configured analysis "
            "services. It receives processed measurements, not image pixels or a visual scan "
            "review. Put the patient ID and any requested study ID in scope. Name the "
            "measurement the question needs in return. The specialist cites the "
            "study and result IDs inline and names what Radiologist did not read. "
        ),
    ),
    (
        "care",
        "Care Agent",
        (
            "Care reviews stored patient and caregiver check-ins. They are separate from the "
            "FHIR record and from the supplied chat. Put patient_id, the period, as_of, "
            "and the reporters in scope. Name the topics. The specialist cites message IDs "
            "inline and names the dates, reporters, or topics Care did not read. "
        ),
    ),
)


class _BackgroundExecutor(ConsultationExecutor, Protocol):
    """Protocol for background-capable consultation executors."""

    async def list_tasks(self) -> dict[str, Any]: ...

    async def read_task(
        self, task_id: str, *, ctx: AgentRunContext | None = None
    ) -> dict[str, Any]: ...

    async def cancel_task(self, task_id: str) -> dict[str, Any]: ...


class ConsultScopeArgs(ToolArguments):
    """Scope object for specialist consultation tools."""

    patient_id: str | None = Field(default=None, min_length=1)
    date_from: str | None = Field(
        default=None,
        description="YYYY-MM-DD. For check-ins, the date of the conversation, not of the event.",
    )
    date_to: str | None = Field(
        default=None,
        description="YYYY-MM-DD. For check-ins, the date of the conversation, not of the event.",
    )
    as_of: str | None = Field(default=None, description="YYYY-MM-DD")
    reporters: list[Literal["patient", "caregiver"]] | None = None
    resource_types: list[Annotated[str, Field(min_length=1)]] | None = None
    study_id: str | None = Field(default=None, min_length=1)


class ConsultContextItemArgs(ToolArguments):
    """Prior specialist statement passed for cross-specialty review."""

    agent: str = Field(min_length=1)
    id: str | None = Field(default=None, min_length=1)
    statement: str = Field(min_length=1)
    sources: list[str]


class ConsultArgs(ToolArguments):
    """Arguments for inline specialist consultation tools."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, populate_by_name=True)

    question: str = Field(
        min_length=1,
        description="The specific question, in one or two sentences.",
    )
    why: str = Field(
        min_length=1,
        description="The part of the request or decision it informs.",
    )
    scope: ConsultScopeArgs
    return_fields: list[Annotated[str, Field(min_length=1)]] = Field(
        alias="return",
        min_length=1,
        max_length=10,
        description="The facts you need, by name.",
    )
    consultation_id: str | None = Field(
        default=None,
        min_length=1,
        description="The consultation_id of an earlier answer of this specialist. "
        "The specialist continues that consultation and keeps what it already read. Use "
        "it to ask for a missing fact, a source, or an explanation of a conflict.",
    )
    context: list[ConsultContextItemArgs] | None = Field(
        default=None,
        description="Earlier specialist statements, with their sources.",
    )


class BackgroundConsultArgs(ConsultArgs):
    """Arguments for background-capable specialist consultation tools."""

    run_in_background: bool | None = None


class ListTasksArgs(ToolArguments):
    """Empty arguments for list_tasks."""


class TaskIdArgs(ToolArguments):
    """Task identifier arguments for read_task and cancel_task."""

    task_id: str = Field(min_length=1)


class ConsultTool(BaseTool[ConsultArgs]):
    """Delegate a bounded clinical consultation to one specialist executor."""

    kind = ToolKind.DELEGATION
    observation_limit = _CONSULTATION_OBSERVATION_LIMIT

    def __init__(
        self,
        *,
        specialist: str,
        agent_name: str,
        consult_guidance: str,
        executor: ConsultationExecutor,
    ) -> None:
        self._specialist = specialist
        self._executor = executor
        self.name = f"consult_{specialist}"
        description = (
            f"Ask {agent_name} to review evidence. "
            + consult_guidance
            + "Pass earlier specialist statements, with their sources, in context when a "
            "cross-specialty review is needed."
        )
        if executor.background:
            description += _BACKGROUND_NOTE
        self.description = description
        self.args_model = BackgroundConsultArgs if executor.background else ConsultArgs

    async def execute(self, args: ConsultArgs, ctx: AgentRunContext) -> dict[str, Any]:
        raw_args = args.model_dump(by_alias=True, exclude_none=True)
        outcome = await self._executor.consult(self._specialist, raw_args, ctx)
        if isinstance(outcome, ConsultationHandback):
            return outcome.to_tool_payload()
        return outcome


class ListTasksTool(BaseTool[ListTasksArgs]):
    """List background consultations of the current conversation."""

    name = "list_tasks"
    description = (
        "List background consultations of this conversation with status and "
        "current activity. Results are not included; use read_task."
    )
    kind = ToolKind.TASK_CONTROL
    args_model = ListTasksArgs

    def __init__(self, executor: _BackgroundExecutor) -> None:
        self._executor = executor

    async def execute(self, args: ListTasksArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return await self._executor.list_tasks()


class ReadTaskTool(BaseTool[TaskIdArgs]):
    """Read the status or completed result of one background consultation."""

    name = "read_task"
    description = (
        "Read one background consultation: status, the answer when completed, "
        "or the error. Reading never starts or repeats a consultation."
    )
    kind = ToolKind.TASK_CONTROL
    args_model = TaskIdArgs

    def __init__(self, executor: _BackgroundExecutor) -> None:
        self._executor = executor

    async def execute(self, args: TaskIdArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return await self._executor.read_task(args.task_id, ctx=ctx)


class CancelTaskTool(BaseTool[TaskIdArgs]):
    """Cancel one queued or running background consultation."""

    name = "cancel_task"
    description = (
        "Cancel a queued or running background consultation, for example when "
        "the physician no longer needs it."
    )
    kind = ToolKind.TASK_CONTROL
    args_model = TaskIdArgs

    def __init__(self, executor: _BackgroundExecutor) -> None:
        self._executor = executor

    async def execute(self, args: TaskIdArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return await self._executor.cancel_task(args.task_id)


def build_consultation_tools(executor: ConsultationExecutor) -> list[BaseTool[Any]]:
    """Build consultation delegation tools and optional background task-control tools."""
    tools: list[BaseTool[Any]] = [
        ConsultTool(
            specialist=specialist,
            agent_name=agent_name,
            consult_guidance=consult_guidance,
            executor=executor,
        )
        for specialist, agent_name, consult_guidance in _SPECIALIST_SPECS
    ]
    if executor.background:
        bg_executor: Any = executor
        tools.extend(
            [
                ListTasksTool(bg_executor),
                ReadTaskTool(bg_executor),
                CancelTaskTool(bg_executor),
            ]
        )
    return tools
