"""Fail-closed FHIR patient ownership and path-safe ID validation."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

ID_PATTERN = r"[A-Za-z0-9.-]{1,64}"
SCHEMA_PATTERN = r"^(?!\.{1,2}$)" + ID_PATTERN + "$"
_ID_RE = re.compile(ID_PATTERN)
_PATH_SEGMENTS = frozenset({".", ".."})

# FHIR R4 resources whose patient reference lives in `patient` instead of `subject`.
PATIENT_FIELD_TYPES = frozenset(
    {
        "AllergyIntolerance",
        "Immunization",
        "FamilyMemberHistory",
        "Consent",
        "DetectedIssue",
        "EpisodeOfCare",
    }
)

ALLOWED_FHIR_TYPES = frozenset(
    {
        "Patient",
        "Condition",
        "Observation",
        "MedicationStatement",
        "MedicationRequest",
        "MedicationAdministration",
        "Medication",
        "AllergyIntolerance",
        "Encounter",
        "Procedure",
        "DiagnosticReport",
        "CarePlan",
        "ImagingStudy",
        "DocumentReference",
        "Immunization",
        "FamilyMemberHistory",
        "Consent",
        "DetectedIssue",
        "EpisodeOfCare",
    }
)


class OwnershipError(ValueError):
    """A FHIR ID, reference, or resource failed patient ownership or path validation."""


def valid_fhir_id(value: object) -> bool:
    """Return True iff value is a safe single-segment FHIR resource or version ID."""
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value)) and value not in _PATH_SEGMENTS


def _same_origin(left, right) -> bool:
    def origin(parts):
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        try:
            port = parts.port
        except ValueError:
            return None
        if port is None:
            port = 443 if scheme == "https" else 80
        return scheme, host, port

    return origin(left) is not None and origin(left) == origin(right)


class PatientOwnershipPolicy:
    """Fail-closed verification of FHIR IDs, version IDs, references, and ownership."""

    @staticmethod
    def validate_id(value: object, *, label: str = "FHIR id") -> str:
        if not valid_fhir_id(value):
            raise OwnershipError(f"Invalid {label}.")
        assert isinstance(value, str)
        return value

    @staticmethod
    def validate_version_id(value: object) -> str:
        if not valid_fhir_id(value):
            raise OwnershipError("FHIR resource versionId is invalid or missing.")
        assert isinstance(value, str)
        return value

    @staticmethod
    def parse_fhir_reference(
        citation: str, *, allowed_types: frozenset[str] = ALLOWED_FHIR_TYPES
    ) -> tuple[str, str] | None:
        """Parse Type/id from a citation or URL, enforcing allowed types and valid_fhir_id."""
        candidate = citation.strip().removeprefix("fhir:")
        if "://" in candidate:
            parts = [seg for seg in candidate.rstrip("/").split("/") if seg]
            if len(parts) < 2:
                return None
            rtype, rid = parts[-2], parts[-1]
        else:
            if candidate.count("/") != 1:
                return None
            rtype, rid = candidate.split("/", 1)
        if rtype not in allowed_types or not valid_fhir_id(rid):
            return None
        return rtype, rid

    @staticmethod
    def patient_reference_matches(reference: object, patient_id: str, fhir_root: str) -> bool:
        """Verify a relative or same-origin absolute Patient/<id> reference."""
        if not isinstance(reference, str) or not reference or any(c.isspace() for c in reference):
            return False
        if not valid_fhir_id(patient_id):
            return False
        try:
            reference_parts = urlsplit(reference)
        except ValueError:
            return False
        patient_path = f"Patient/{patient_id}"
        history_suffix = r"/_history/(?!\.{1,2}\Z)[A-Za-z0-9.-]{1,64}"
        relative_pattern = re.compile(re.escape(patient_path) + rf"(?:{history_suffix})?\Z")
        if not reference_parts.scheme and not reference_parts.netloc:
            return bool(relative_pattern.fullmatch(reference))

        if reference_parts.scheme.lower() not in {"http", "https"} or not reference_parts.netloc:
            return False
        try:
            root_parts = urlsplit(fhir_root)
            root_hostname = root_parts.hostname
        except ValueError:
            return False
        if (
            not _same_origin(reference_parts, root_parts)
            or reference_parts.query
            or reference_parts.fragment
            or reference_parts.username is not None
            or reference_parts.password is not None
        ):
            return False
        root_path = root_parts.path.rstrip("/")
        escaped_patient_path = f"{root_path}/{patient_path}"
        absolute_pattern = re.compile(re.escape(escaped_patient_path) + rf"(?:{history_suffix})?\Z")
        return bool(root_hostname and absolute_pattern.fullmatch(reference_parts.path))

    @classmethod
    def verify_resource_owner(
        cls, resource: dict[str, Any], patient_id: str, fhir_root: str
    ) -> None:
        """Fail closed unless resource explicitly proves ownership by patient_id."""
        if not isinstance(resource, dict):
            raise OwnershipError("FHIR resource payload is invalid.")
        rtype = resource.get("resourceType")
        if not isinstance(rtype, str) or rtype not in ALLOWED_FHIR_TYPES:
            raise OwnershipError("FHIR resource type is not permitted.")
        if rtype == "Patient":
            if resource.get("id") != patient_id:
                raise OwnershipError("Patient resource belongs to another patient.")
            return
        field_name = "patient" if rtype in PATIENT_FIELD_TYPES else "subject"
        holder = resource.get(field_name)
        reference = holder.get("reference") if isinstance(holder, dict) else None
        if not cls.patient_reference_matches(reference, patient_id, fhir_root):
            raise OwnershipError(f"{rtype} does not belong to patient {patient_id}.")
