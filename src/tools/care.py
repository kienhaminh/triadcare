"""Typed Care tools wrapping patient and caregiver ledger check-in operations."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Any, Literal

import psycopg
from pydantic import Field, create_model, model_validator

from src.integrations.ledger.store import LedgerStore
from src.integrations.ledger.tools import execute_ledger_operation
from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext

_QUERY_OBSERVATION_LIMIT = 40_000
_ALLOWED_AUDIENCES = frozenset({"doctor", "patient", "caregiver"})


class _CareArgs(ToolArguments):
    """Base arguments for ledger tools rejecting explicit null values."""

    @model_validator(mode="before")
    @classmethod
    def _reject_nulls(cls, data: Any) -> Any:
        if isinstance(data, dict):
            nulls = sorted(key for key, value in data.items() if value is None)
            if nulls:
                joined = ", ".join(nulls)
                raise ValueError(f"null is not a value for: {joined}. Omit fields you do not use.")
        return data


class _BoundFiltersArgs(_CareArgs):
    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)
    speaker: Literal["patient", "caregiver", "care_agent"] | None = None
    date_from: str | None = None
    date_to: str | None = None
    as_of: str | None = None
    text: str | None = Field(default=None, min_length=1, max_length=500)


class _BoundPageArgs(_BoundFiltersArgs):
    session_ids: list[Annotated[str, Field(min_length=1, max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=20
    )
    limit: int = Field(default=200, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


def _require_patient_id(model: type[_CareArgs]) -> type[_CareArgs]:
    return create_model(
        f"Unbound{model.__name__.lstrip('_')}",
        __base__=model,
        patient_id=(str, Field(min_length=1, max_length=128)),
    )


_UNBOUND_MODELS = {
    _BoundPageArgs: _require_patient_id(_BoundPageArgs),
}


class _LedgerTool(BaseTool[_CareArgs]):
    """Shared execution path for Care ledger operations."""

    _operation: str

    def __init__(
        self,
        *,
        args_model: type[_CareArgs],
        store: LedgerStore | None,
        patient_id: str | None,
        audience: str,
        participant_id: str | None,
    ) -> None:
        self.args_model = args_model
        self._store = store
        self._patient_id = patient_id
        self._audience = audience
        self._participant_id = participant_id

    def _resolve_scope(self, ctx: AgentRunContext) -> tuple[str | None, str, str | None]:
        scope = ctx.scope
        if (
            self._patient_id is not None
            and scope.patient_id is not None
            and self._patient_id != scope.patient_id
        ):
            raise ValueError("The scoped patient does not match this conversation's bound patient.")
        effective_patient_id = self._patient_id if self._patient_id is not None else scope.patient_id

        if self._audience != "doctor" and scope.audience not in {"doctor", self._audience}:
            raise ValueError(
                "The scoped audience does not match this conversation's bound audience."
            )
        effective_audience = scope.audience if self._audience == "doctor" else self._audience

        if (
            self._participant_id is not None
            and scope.participant_id is not None
            and self._participant_id != scope.participant_id
        ):
            raise ValueError(
                "The scoped participant does not match this conversation's bound participant."
            )
        effective_participant_id = (
            self._participant_id if self._participant_id is not None else scope.participant_id
        )
        return effective_patient_id, effective_audience, effective_participant_id

    async def execute(self, args: _CareArgs, ctx: AgentRunContext) -> dict[str, Any]:
        effective_patient_id, effective_audience, effective_participant_id = self._resolve_scope(
            ctx
        )
        payload = args.model_dump(exclude_none=True)

        def _run() -> dict[str, Any]:
            try:
                return execute_ledger_operation(
                    type(self)._operation,
                    payload,
                    store=self._store,
                    patient_id=effective_patient_id,
                    audience=effective_audience,
                    participant_id=effective_participant_id,
                )
            except (psycopg.Error, OSError):
                raise ValueError(
                    "The check-in store is unavailable; this is not an empty record."
                ) from None

        return await asyncio.to_thread(_run)


class ReadCheckInsTool(_LedgerTool):
    """Read source check-in messages grouped by session in recording order."""

    name = "read_check_ins"
    description = (
        "Read patient and caregiver home check-in transcripts in recording order, returning each "
        "check-in's session_id, audience, recorded_at, recorded_weekday, and messages with message_id. "
        "Pass patient_id and as_of without date_from/date_to or speaker by default so both reporters "
        "and the full monitoring window stay visible. Keep earlier injuries, symptoms, and care "
        "barriers in view. recorded_at is the conversation date, not the event date."
    )
    kind = ToolKind.EVIDENCE_READ
    observation_limit = _QUERY_OBSERVATION_LIMIT
    _operation = "query"


_TOOL_SPECS: tuple[tuple[type[_LedgerTool], type[_CareArgs]], ...] = (
    (ReadCheckInsTool, _BoundPageArgs),
)


def build_care_tools(
    *,
    store: LedgerStore | None = None,
    patient_id: str | None = None,
    audience: str = "doctor",
    participant_id: str | None = None,
) -> list[BaseTool[Any]]:
    """Build typed Care ledger tools with optional patient and participant scope."""
    if audience not in _ALLOWED_AUDIENCES:
        raise ValueError("Invalid ledger audience.")
    if audience != "doctor" and (not patient_id or not participant_id):
        raise ValueError("Direct Care chat requires a bound patient and participant.")

    require_patient_id = patient_id is None
    return [
        tool_cls(
            args_model=_UNBOUND_MODELS[bound_model] if require_patient_id else bound_model,
            store=store,
            patient_id=patient_id,
            audience=audience,
            participant_id=participant_id,
        )
        for tool_cls, bound_model in _TOOL_SPECS
    ]
