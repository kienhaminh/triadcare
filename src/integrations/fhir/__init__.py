"""FHIR R4 integration client, bundle validation, projection, and read tools."""

from src.integrations.fhir.tools import (
    COUNT_FHIR_PARAMETERS,
    FHIR_RESOURCE_TYPES,
    QUERY_FHIR_PARAMETERS,
    READ_FHIR_PARAMETERS,
    count_fhir_records,
    list_fhir_records,
    query_fhir,
    read_fhir_resource,
    search_patients,
    validate_patient_id,
)

__all__ = [
    "COUNT_FHIR_PARAMETERS",
    "FHIR_RESOURCE_TYPES",
    "QUERY_FHIR_PARAMETERS",
    "READ_FHIR_PARAMETERS",
    "count_fhir_records",
    "list_fhir_records",
    "query_fhir",
    "read_fhir_resource",
    "search_patients",
    "validate_patient_id",
]
