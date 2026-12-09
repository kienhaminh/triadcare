"""Typed record-update proposal tools backed by RecordGovernanceService."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from src.guardrails.governance import (
    FhirRecordClient,
    RecordGovernanceError,
    RecordGovernanceService,
    RecordGovernanceStore,
)
from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext

_REMOVED_NOTE = (
    " The result lists removed_from_current_note: the sentences of the current note that "
    "the content does not keep. Tell the physician each removal; never call such a "
    "proposal unchanged."
)
_VIEW_KEYS = (
    "proposal_id",
    "version",
    "parent_id",
    "status",
    "target",
    "target_version",
    "content",
    "rationale",
    "sources",
    "decision",
    "write",
)


class _ProposalPayloadArgs(ToolArguments):
    """Shared note content, rationale, and source citation fields."""

    content: str = Field(
        min_length=1,
        description="The exact note text to write if the clinician accepts it.",
    )
    rationale: str = Field(min_length=1)
    sources: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1,
        description="Source references that support the content, such as ledger message IDs "
        "or FHIR references (Type/id or fhir:Type/id).",
    )


class ProposeRecordUpdateArgs(_ProposalPayloadArgs):
    """Arguments for propose_record_update."""

    patient_id: str = Field(min_length=1)
    target: str = Field(
        min_length=1,
        description="The FHIR note to update, as DocumentReference/<id>.",
    )


class ReviseRecordProposalArgs(_ProposalPayloadArgs):
    """Arguments for revise_record_proposal."""

    parent_id: str = Field(min_length=1)
    patient_id: str | None = Field(default=None, min_length=1)


class ListRecordProposalsArgs(ToolArguments):
    """Arguments for list_record_proposals."""

    patient_id: str = Field(min_length=1)


def _service() -> RecordGovernanceService:
    # Construct store inside worker threads because ensure_initialized runs database I/O.
    return RecordGovernanceService(RecordGovernanceStore(), FhirRecordClient())


def _view(proposal: dict[str, Any]) -> dict[str, Any]:
    return {key: proposal[key] for key in _VIEW_KEYS if key in proposal}


def _format_proposal_result(outcome: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "proposal": _view(outcome["proposal"]),
        "state": "awaiting clinician review; not written",
    }
    removed = outcome.get("removed_from_current_note")
    if removed:
        result["removed_from_current_note"] = removed
    return result


def _check_patient_scope(patient_id: str | None, ctx: AgentRunContext) -> None:
    if (
        patient_id is not None
        and ctx.scope.patient_id is not None
        and patient_id != ctx.scope.patient_id
    ):
        raise ValueError("Record proposal is outside the scoped patient.")


class ProposeRecordUpdateTool(BaseTool[ProposeRecordUpdateArgs]):
    """Create one pending record-update proposal for clinician review."""

    name = "propose_record_update"
    description = (
        "Prepare a proposed update to one FHIR note for clinician review. This never "
        "writes the record; the clinician reviews, rejects with feedback, or accepts and "
        "authorizes the write. Only one pending proposal per note may exist." + _REMOVED_NOTE
    )
    kind = ToolKind.PROPOSAL
    args_model = ProposeRecordUpdateArgs

    def __init__(self, *, request_id: str | None = None) -> None:
        self._request_id = request_id

    async def execute(self, args: ProposeRecordUpdateArgs, ctx: AgentRunContext) -> dict[str, Any]:
        _check_patient_scope(args.patient_id, ctx)

        def _run() -> dict[str, Any]:
            try:
                outcome = _service().propose(
                    patient_id=args.patient_id,
                    target=args.target,
                    content=args.content,
                    rationale=args.rationale,
                    sources=args.sources,
                    request_id=self._request_id,
                )
            except RecordGovernanceError as error:
                raise ValueError(str(error)) from None
            return _format_proposal_result(outcome)

        return await asyncio.to_thread(_run)


class ReviseRecordProposalTool(BaseTool[ReviseRecordProposalArgs]):
    """Create a revised proposal linked to a rejected proposal."""

    name = "revise_record_proposal"
    description = (
        "Create a revision of a rejected proposal after reassessing the evidence against "
        "the clinician's feedback. The revision links to the rejected proposal and needs a "
        "new clinician decision." + _REMOVED_NOTE
    )
    kind = ToolKind.PROPOSAL
    args_model = ReviseRecordProposalArgs

    def __init__(self, *, request_id: str | None = None) -> None:
        self._request_id = request_id

    async def execute(
        self, args: ReviseRecordProposalArgs, ctx: AgentRunContext
    ) -> dict[str, Any]:
        _check_patient_scope(args.patient_id, ctx)
        scoped_patient_id = (
            ctx.scope.patient_id if ctx.scope.patient_id is not None else args.patient_id
        )

        def _run() -> dict[str, Any]:
            try:
                outcome = _service().revise(
                    parent_id=args.parent_id,
                    content=args.content,
                    rationale=args.rationale,
                    sources=args.sources,
                    patient_id=scoped_patient_id,
                    request_id=self._request_id,
                )
            except RecordGovernanceError as error:
                raise ValueError(str(error)) from None
            return _format_proposal_result(outcome)

        return await asyncio.to_thread(_run)


class ListRecordProposalsTool(BaseTool[ListRecordProposalsArgs]):
    """List a patient's record-update proposals and clinician decisions."""

    name = "list_record_proposals"
    description = (
        "List a patient's record proposals with version, status, clinician decision and "
        "reason, and write outcome."
    )
    kind = ToolKind.PROPOSAL
    args_model = ListRecordProposalsArgs

    async def execute(self, args: ListRecordProposalsArgs, ctx: AgentRunContext) -> dict[str, Any]:
        _check_patient_scope(args.patient_id, ctx)

        def _run() -> dict[str, Any]:
            try:
                proposals = _service().list(args.patient_id)
            except RecordGovernanceError as error:
                raise ValueError(str(error)) from None
            return {"proposals": [_view(item) for item in proposals]}

        return await asyncio.to_thread(_run)


def build_record_tools(*, request_id: str | None = None) -> list[BaseTool[Any]]:
    """Build typed record-proposal tools bound to an optional request_id."""
    return [
        ProposeRecordUpdateTool(request_id=request_id),
        ReviseRecordProposalTool(request_id=request_id),
        ListRecordProposalsTool(),
    ]
