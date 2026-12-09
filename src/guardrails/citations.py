"""Canonical citation extraction, normalization, and verification guard."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.guardrails.base import GuardDecision

if TYPE_CHECKING:
    from src.guardrails.evidence import EvidenceLedger

_HYPHENS = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)
_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")

_FHIR_TYPES = (
    "Patient|Observation|Condition|MedicationRequest|MedicationStatement|"
    "MedicationAdministration|Medication|Procedure|Encounter|DiagnosticReport|"
    "DocumentReference|AllergyIntolerance|Immunization|CarePlan|CareTeam|Goal|"
    "ServiceRequest|Composition|Practitioner|PractitionerRole|Organization|ImagingStudy|"
    "ClinicalImpression|FamilyMemberHistory|RiskAssessment|Consent|Communication|"
    "Appointment|Task|Provenance|Binary|Media|Device|Specimen|List|Flag|RelatedPerson|"
    "Coverage|EpisodeOfCare|NutritionOrder|QuestionnaireResponse|Questionnaire|Basic|"
    "DetectedIssue|Location|Bundle|AdverseEvent|Person"
)

_REFERENCE = re.compile(
    r"(?:obs:)?imported:[\w.-]+(?::[\w.-]+)*"
    r"|live:[0-9a-fA-F-]{8,}"
    r"|care-[0-9a-f]{64}-(?:user|assistant)"
    rf"|(?:fhir:)?\b(?:{_FHIR_TYPES})/[A-Za-z0-9][\w.-]*"
    r"|imaging-result:[\w-]+"
    r"|imaging:[A-Za-z0-9][\w.-]*"
    r"|query:[A-Za-z0-9_.:/-]+"
    r"|message_id:[A-Za-z0-9_.:/-]+"
    r"|conversation:[A-Za-z0-9_.:/-]+"
)

_MORE_SEQUENCES = re.compile(r"(?:\s*(?:,|;|and|&)\s*:?seq-\d+\b)+")
_PLACEHOLDER = re.compile(r"(?:^|:)(?:day|seq)-[A-Za-z]+(?::|$)")
_IMPORTED_MESSAGE_ID = re.compile(r"imported:[\w.-]+:day-\d+:(?:patient|caregiver):seq-\d+")
_JOINED_IMAGING_REF = re.compile(r"imaging:[A-Za-z0-9][\w.-]*/imaging-result:[\w-]+")
_MALFORMED_QUERY_REF = re.compile(r"fhir:(?:query_fhir/[A-Za-z0-9_.:/-]+|list_imaging_studies\b)")

_AGENT = r"(?:Care|EHR|Radiologist) Agent"
_SPECIALIST = r"(?:Care|EHR|Radiologist)(?: Agent)?"
_AGENT_SOURCE = re.compile(
    rf"\([^()\n{{}}]*(?<!-)\b{_AGENT}\b(?!-)[^()\n{{}}]*\)"
    rf"|\[[^\[\]\n{{}}]*(?<!-)\b{_SPECIALIST}(?:\s+(?:report|consultation))?\b(?!-)[^\[\]\n{{}}]*\]"
    rf"|\b(?:per|according to|source:|via)\s+(?:the\s+)?{_SPECIALIST}"
    rf"(?:\s+(?:report|consultation))?\b(?!-)",
    re.IGNORECASE,
)

CITATION_REPAIR_TEMPLATE = (
    "Your previous draft named these citations or agent attributions that were not "
    "established by retrieved evidence: {issues}. "
    "Rewrite the answer citing only exact verified source IDs returned in this turn "
    "(never cite an agent name as a source), or remove/restate unsupported claims."
)


class CitationCodec:
    """Single canonical parser and normalizer for all TriadCare source citations."""

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize Unicode hyphens and strip zero-width characters."""
        return _ZERO_WIDTH.sub("", text.translate(_HYPHENS))

    @classmethod
    def extract(cls, text: str) -> list[str]:
        """Extract unique canonical source references in order of appearance."""
        normalized = cls.normalize_text(text)
        found: list[str] = []
        for match in _REFERENCE.finditer(normalized):
            raw = match.group(0).rstrip(".-")
            explicit_fhir = raw.startswith("fhir:")
            reference = raw.removeprefix("fhir:").removeprefix("obs:")
            if "/" in reference and not reference.startswith("query:"):
                resource_id = reference.split("/", 1)[1]
                # Bare prose like "Medication/Health" lacks digits; explicit fhir: keeps all IDs.
                if not explicit_fhir and not re.search(r"\d", resource_id):
                    continue
            elif _PLACEHOLDER.search(reference):
                continue

            expanded = [reference]
            head, _, last = reference.rpartition(":")
            more = _MORE_SEQUENCES.match(normalized, match.start() + len(raw))
            if reference.startswith("imported:") and last.startswith("seq-") and more:
                expanded.extend(f"{head}:seq-{n}" for n in re.findall(r"seq-(\d+)", more.group(0)))

            for item in expanded:
                if item not in found:
                    found.append(item)
        return found

    @staticmethod
    def is_valid_imported_message_id(reference: str) -> bool:
        """Whether an imported: citation identifies a single message rather than a session."""
        return bool(_IMPORTED_MESSAGE_ID.fullmatch(reference))

    @classmethod
    def find_agent_attributions(cls, text: str) -> list[str]:
        """Find passages citing a specialist agent name in place of a data source."""
        normalized = cls.normalize_text(text)
        return [match.group(0) for match in _AGENT_SOURCE.finditer(normalized)]


class CitationGuard:
    """OutputGuard verifying every cited ID exists in the agent's EvidenceLedger."""

    def __init__(self, codec: CitationCodec | None = None) -> None:
        self.codec = codec or CitationCodec()

    def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        del agent_name
        known = ledger.known_ids
        normalized = self.codec.normalize_text(answer)
        issues: list[str] = []
        for match in _JOINED_IMAGING_REF.finditer(normalized):
            joined = match.group(0)
            if joined not in issues:
                issues.append(joined)
        for match in _MALFORMED_QUERY_REF.finditer(normalized):
            malformed = match.group(0)
            if malformed not in issues:
                issues.append(malformed)
        for ref in self.codec.extract(normalized):
            invalid_imported = ref.startswith("imported:") and not (
                self.codec.is_valid_imported_message_id(ref)
            )
            if (ref not in known or invalid_imported) and ref not in issues:
                issues.append(ref)
        for attribution in self.codec.find_agent_attributions(normalized):
            if attribution not in issues:
                issues.append(attribution)
        if not issues:
            return GuardDecision(passed=True)
        return GuardDecision(
            passed=False,
            issues=tuple(issues),
            repair_instruction=CITATION_REPAIR_TEMPLATE.format(issues=", ".join(issues)),
        )
