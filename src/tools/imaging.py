"""Typed imaging tools wrapping catalog listing, stored reads, and MRI/PET/DTI analyses."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from src.integrations.imaging.tools import (
    ListStudiesArguments,
    StudyArguments,
    analyze_imaging_study,
    list_imaging_studies,
    read_stored_imaging_results,
)
from src.tools.base import BaseTool, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext


class ListImagingStudiesTool(BaseTool[ListStudiesArguments]):
    """List catalogued MRI, PET, and DTI studies for one patient."""

    name = "list_imaging_studies"
    description = (
        "List catalogued MRI, PET, and DTI studies for an explicit patient_id. "
        "Returns study IDs and modalities only (no scan acquisition dates or hospital radiology reports). "
        "Use only the requested study, and ask when it is unclear. Catalog presence does not confirm "
        "that processing is available. Check data_context for synthetic fixtures."
    )
    kind = ToolKind.EVIDENCE_READ
    args_model = ListStudiesArguments

    async def execute(self, args: ListStudiesArguments, ctx: AgentRunContext) -> dict[str, Any]:
        return await list_imaging_studies(
            args.model_dump(),
            scope_patient_id=ctx.scope.patient_id,
        )


class _StudyTool(BaseTool[StudyArguments]):
    """Shared base for study-level imaging tools."""

    kind = ToolKind.EVIDENCE_READ
    args_model = StudyArguments
    _handler: Callable[..., Awaitable[dict[str, Any]]]

    async def execute(self, args: StudyArguments, ctx: AgentRunContext) -> dict[str, Any]:
        return await type(self)._handler(
            args.model_dump(),
            scope_patient_id=ctx.scope.patient_id,
        )


class ReadStoredImagingResultsTool(_StudyTool):
    """Read stored analysis results for one catalog study."""

    name = "read_imaging_results"
    description = (
        "Read earlier stored analysis results for one listed study (newest first), without running "
        "a new analysis. Reuse a stored result when it answers the question. Results are research "
        "estimates, not hospital radiology reports. analyzed_at is the model run timestamp, not the "
        "scan acquisition date."
    )
    _handler = staticmethod(read_stored_imaging_results)


class AnalyzeImagingStudyTool(_StudyTool):
    """Run an imaging analysis for a listed study and store the result."""

    name = "analyze_imaging_study"
    description = (
        "Run a new MRI, PET, or DTI analysis for a listed study_id and store the result. "
        "Returns execution_mode: fresh_runtime_analysis with processed measurements, units, method, "
        "confidence, and limitations (not hospital diagnoses). analyzed_at is the model run timestamp, "
        "not the scan acquisition date. Run only when no stored result answers the question or "
        "reanalysis is requested."
    )
    _handler = staticmethod(analyze_imaging_study)


def build_imaging_tools() -> list[BaseTool[Any]]:
    """Build typed imaging tools for study listing, stored reads, and analyses."""
    return [
        ListImagingStudiesTool(),
        ReadStoredImagingResultsTool(),
        AnalyzeImagingStudyTool(),
    ]
