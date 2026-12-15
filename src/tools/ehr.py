"""Typed EHR tools wrapping patient-scoped FHIR indexes and queries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import ConfigDict, Field

from src.integrations.fhir.arguments import (
    PATIENT_SEARCH_LIMIT,
    SORTS,
    PatientId,
    ResourceType,
)
from src.integrations.fhir.tools import (
    list_fhir_records,
    query_fhir,
)
from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext

_TEXT_LIMIT = 200
_LIST_FHIR_OBSERVATION_LIMIT = 32_000


class FhirFiltersArgs(ToolArguments):
    """Optional FHIR search filters."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, populate_by_name=True)

    id: str | list[str] | None = Field(default=None, alias="_id")
    code: str | list[str] | None = None
    category: str | list[str] | None = None
    status: str | list[str] | None = None
    clinical_status: str | list[str] | None = Field(default=None, alias="clinical-status")
    date: str | list[str] | None = None
    name: str | list[str] | None = None


class QueryFhirArgs(ToolArguments):
    """Arguments for query_fhir."""

    resource_type: ResourceType
    patient_id: PatientId | None = Field(
        default=None,
        description="Required for clinical resource types. Optional when resource_type is Patient.",
    )
    search: str | None = Field(
        default=None,
        min_length=1,
        max_length=PATIENT_SEARCH_LIMIT,
        description="Optional patient name to search for when resource_type is Patient.",
    )
    date_from: str | None = Field(
        default=None,
        description="First clinical date to include: YYYY, YYYY-MM, or YYYY-MM-DD.",
    )
    date_to: str | None = Field(
        default=None,
        description="Last clinical date to include: YYYY, YYYY-MM, or YYYY-MM-DD. "
        "2026-06 includes all of June.",
    )
    text: str | None = Field(
        default=None,
        min_length=1,
        max_length=_TEXT_LIMIT,
        description="Words to find in the record text (name, code text, values, notes, "
        "document text); a record matches when it holds all words, in any order, "
        "case-insensitive. Example: 'weight', 'memantine', 'MMSE', 'fall'.",
    )
    sort: Literal[SORTS] | None = Field(
        default=None,
        description="Order by main clinical date. Default newest.",
    )
    count: int | None = Field(default=None, ge=1, le=50)
    filters: FhirFiltersArgs | None = Field(
        default=None,
        description="Optional FHIR search filters. code, category, and status match coded values "
        "only; many records have text without a code, so use text to find a topic. A list "
        "matches any of its values. _id takes a list of record ids to read several records in "
        "one call. date is the main clinical date as prefixed FHIR dates, e.g. "
        '["ge2026-03-02", "le2026-03-11"]; date_from and date_to are simpler.',
    )
    cursor: str | None = Field(
        default=None,
        min_length=24,
        max_length=128,
        description="next_cursor of the previous page. Send it with resource_type and "
        "patient_id; other arguments may be repeated unchanged or left out.",
    )


class ListFhirRecordsArgs(ToolArguments):
    """Arguments for list_fhir_records."""

    patient_id: PatientId
    resource_types: list[ResourceType] | None = Field(
        default=None,
        min_length=1,
        description="Optional resource types to list in full (for example ['Observation', 'Procedure']).",
    )
    keywords: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None,
        min_length=1,
        description="Optional OR-matched keywords to filter record labels case-insensitively.",
    )
    date_from: str | None = Field(
        default=None,
        description="Optional first clinical date to include: YYYY, YYYY-MM, or YYYY-MM-DD.",
    )
    date_to: str | None = Field(
        default=None,
        description="Optional last clinical date to include: YYYY, YYYY-MM, or YYYY-MM-DD.",
    )


class QueryFhirTool(BaseTool[QueryFhirArgs]):
    """Read patient-scoped FHIR records with cursor pagination."""

    name = "query_fhir"
    description = (
        "Read FHIR records of one patient and one resource_type, newest first by main clinical date. "
        "Filter by filters._id (one or multiple known IDs), text (all words must match), date_from/date_to, "
        "or sort ('oldest'). For MedicationRequest reviews, read both active orders (by filters._id "
        "without date filtering when authored earlier than repeat issues) and relevant prior/stopped orders. "
        "When a date-filtered Encounter or DocumentReference search is empty (outside_date_filter > 0), "
        "also fetch the most recent documented Encounter. For Patient name lookup, use resource_type "
        "'Patient' with search. Never extrapolate a filtered or partial page (has_more=true)."
    )
    kind = ToolKind.EVIDENCE_READ
    args_model = QueryFhirArgs

    def __init__(self, cursors: dict[str, Any]) -> None:
        self._cursors = cursors

    async def execute(self, args: QueryFhirArgs, ctx: AgentRunContext) -> dict[str, Any]:
        payload = args.model_dump(by_alias=True, exclude_none=True)
        return await query_fhir(
            payload,
            cursors=self._cursors,
            scope_patient_id=ctx.scope.patient_id,
        )


class ListFhirRecordsTool(BaseTool[ListFhirRecordsArgs]):
    """Return a tiered or filtered label-grouped index of a patient's FHIR record."""

    name = "list_fhir_records"
    description = (
        "Index a patient's FHIR record to plan reads. Call without date_from/date_to first so older "
        "baseline records stay visible. Without filters, returns full labels for core types plus category "
        "counts and newest labels for Observation and Procedure. When Observation or Procedure includes "
        "non-lab categories (such as exam or survey), call with resource_types and no date filter to see "
        "all unique labels. Lab labels often use full clinical terms (such as glomerular) rather than "
        "abbreviations. Never answer clinical values, encounters, or imaging details from this index alone; "
        "read full details with query_fhir."
    )
    kind = ToolKind.INDEX_ONLY
    args_model = ListFhirRecordsArgs
    observation_limit = _LIST_FHIR_OBSERVATION_LIMIT

    async def execute(self, args: ListFhirRecordsArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return await list_fhir_records(
            args.model_dump(exclude_none=True),
            scope_patient_id=ctx.scope.patient_id,
        )


def build_ehr_tools(*, cursors: dict[str, Any] | None = None) -> list[BaseTool[Any]]:
    """Build typed EHR tools with an isolated cursor store."""
    active_cursors = {} if cursors is None else cursors
    return [
        ListFhirRecordsTool(),
        QueryFhirTool(active_cursors),
    ]
