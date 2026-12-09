"""Radiologist tools: list catalog studies, run analyses, and read stored results."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import psycopg
from pydantic import AfterValidator, Field, ValidationError
from pydantic_core import PydanticCustomError

from src.guardrails.ownership import valid_fhir_id
from src.integrations.imaging import ImagingError, catalog, gateway
from src.integrations.imaging.catalog import PATIENT_ID_PATTERN, STUDY_ID_PATTERN, Catalog, Study
from src.integrations.imaging.projection import check_size, project
from src.integrations.imaging.results import STORED_RESULT_LIMIT, ImagingResultStore
from src.tools.base import ToolArguments, tool_parameters_schema


def _valid(check):
    def validate(value: str) -> str:
        if not check(value):
            raise PydanticCustomError("invalid_id", "invalid identifier")
        return value

    return AfterValidator(validate)


PatientId = Annotated[
    str,
    _valid(valid_fhir_id),
    Field(json_schema_extra={"pattern": PATIENT_ID_PATTERN, "not": {"enum": [".", ".."]}}),
]
StudyId = Annotated[
    str, _valid(catalog.valid_study_id), Field(json_schema_extra={"pattern": STUDY_ID_PATTERN})
]


class ListStudiesArguments(ToolArguments):
    patient_id: PatientId


class StudyArguments(ToolArguments):
    patient_id: PatientId
    study_id: StudyId


LIST_IMAGING_STUDIES_PARAMETERS = tool_parameters_schema(ListStudiesArguments)
ANALYZE_IMAGING_PARAMETERS = tool_parameters_schema(StudyArguments)
READ_STORED_RESULTS_PARAMETERS = tool_parameters_schema(StudyArguments)

_SHAPE_ERRORS = {"model_type", "missing", "extra_forbidden"}


def _arguments[T: ToolArguments](
    model: type[T], args: Any, *, id_error: str = "Imaging identifiers are invalid."
) -> T:
    try:
        return model.model_validate(args)
    except ValidationError as error:
        problems = [(item["type"], item["loc"][:1]) for item in error.errors()]
    if any(kind in _SHAPE_ERRORS for kind, _ in problems):
        raise ImagingError("Imaging arguments are invalid.") from None
    if any(kind == "string_type" for kind, _ in problems):
        raise ImagingError("Imaging identifiers are invalid.") from None
    raise ImagingError(id_error) from None


def _check_scope_patient(patient_id: str, scope_patient_id: str | None) -> None:
    if scope_patient_id is not None and patient_id != scope_patient_id:
        raise ImagingError("Imaging query is outside the scoped patient.")


async def _study(
    args: StudyArguments, modality: str | None, *, scope_patient_id: str | None = None
) -> tuple[Study, Catalog]:
    _check_scope_patient(args.patient_id, scope_patient_id)
    studies = await catalog.load_async()
    study = studies.studies.get(args.study_id)
    if study is None or study.patient_id != args.patient_id:
        raise ImagingError("Study was not found for this patient in the imaging catalog.")
    if modality is not None and study.modality != modality:
        raise ImagingError(f"Study modality does not match the {modality.upper()} analysis tool.")
    return study, studies


def _result_store() -> ImagingResultStore:
    try:
        return ImagingResultStore()
    except (RuntimeError, OSError) as error:
        raise ImagingError("The imaging result store is unavailable.") from error


async def list_imaging_studies(args: dict, *, scope_patient_id: str | None = None) -> dict:
    patient_id = _arguments(
        ListStudiesArguments, args, id_error="Patient identifier is invalid."
    ).patient_id
    _check_scope_patient(patient_id, scope_patient_id)
    studies = await catalog.load_async()
    matches = [
        {"study_id": study.study_id, "modality": study.modality}
        for study in studies.patient_studies(patient_id)
    ]
    return check_size(
        {
            "source": "imaging_catalog",
            "patient_id": patient_id,
            "data_context": studies.data_context,
            "studies": matches,
            "availability": "not_checked",
            "note": "The catalog has no acquisition date and no clinical report. The FHIR "
            "record (ImagingStudy, DiagnosticReport) holds them. An empty list means no "
            "analyzable study in the catalog; cite it as query:list_imaging_studies.",
        }
    )


async def _analyze_study(
    args: dict, modality: str | None, *, scope_patient_id: str | None = None
) -> dict:
    call = _arguments(StudyArguments, args)
    study, studies = await _study(call, modality, scope_patient_id=scope_patient_id)
    observation = project(await gateway.analyze(study), study, studies.data_context)
    try:
        stored = await asyncio.to_thread(lambda: _result_store().append(observation))
    except psycopg.Error as error:
        raise ImagingError("The analysis ran but its result could not be stored.") from error
    return check_size(
        {
            **stored,
            "execution_mode": "fresh_runtime_analysis",
            "note": (
                "This result was freshly generated by a runtime analysis call now, not a "
                "pre-existing stored result or hospital record. analyzed_at is the model "
                "execution timestamp, not the image acquisition date or a clinical event date."
            ),
        }
    )


async def read_stored_imaging_results(
    args: dict, *, scope_patient_id: str | None = None
) -> dict:
    study, studies = await _study(
        _arguments(StudyArguments, args), None, scope_patient_id=scope_patient_id
    )
    try:
        results = await asyncio.to_thread(
            lambda: _result_store().results(study.patient_id, study.study_id)
        )
    except psycopg.Error as error:
        raise ImagingError("The imaging result store is unavailable.") from error
    return check_size(
        {
            "source": "stored_imaging_results",
            "patient_id": study.patient_id,
            "study_id": study.study_id,
            "modality": study.modality,
            "data_context": studies.data_context,
            "stored_results": results,
            "note": (
                "Stored results are earlier model-generated runtime analyses saved in the "
                "imaging result store, NOT hospital records or chart radiology reports. "
                "analyzed_at is the model execution timestamp, not the image acquisition "
                "date or a clinical event date. The read shows at most the "
                f"{STORED_RESULT_LIMIT} newest results."
            )
            if results
            else "No stored result for this study; an analysis is needed to obtain one.",
        }
    )


async def analyze_imaging_study(args: dict, *, scope_patient_id: str | None = None) -> dict:
    """Run an imaging analysis for the listed study's modality and store the result."""
    return await _analyze_study(args, None, scope_patient_id=scope_patient_id)


async def analyze_mri(args: dict, *, scope_patient_id: str | None = None) -> dict:
    return await _analyze_study(args, "mri", scope_patient_id=scope_patient_id)


async def analyze_pet(args: dict, *, scope_patient_id: str | None = None) -> dict:
    return await _analyze_study(args, "pet", scope_patient_id=scope_patient_id)


async def analyze_dti(args: dict, *, scope_patient_id: str | None = None) -> dict:
    return await _analyze_study(args, "dti", scope_patient_id=scope_patient_id)
