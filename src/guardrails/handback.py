"""Structured extractive specialist handback schema, renderer, and guard."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.guardrails.base import GuardDecision
from src.guardrails.citations import CitationCodec

if TYPE_CHECKING:
    from src.guardrails.evidence import EvidenceLedger

_SECTION_KEYS = frozenset({"findings", "not_established", "conflicts", "not_read"})
_FENCED_JSON = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)

_STRUCTURED_FORMAT_REPAIR = (
    "Return only a single valid JSON object with the four keys: "
    "`findings`, `not_established`, `conflicts`, and `not_read` "
    "(use empty lists for empty sections, with no markdown prose outside JSON)."
)
_STRUCTURED_GROUNDING_REPAIR = (
    "Fix these structured handback issues: {issues}. "
    "Ensure every entry in `findings` lists at least one exact full source ID in `source_ids` "
    "and every entry in `conflicts` lists exact full source IDs in `sources_a` and `sources_b`."
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class StructuredFinding(_StrictModel):
    """Single source-backed clinical finding extracted by a specialist."""

    claim: str = Field(min_length=1)
    relevance: str = "core"
    qualifiers: str | None = None
    verbatim_quote: str | None = None
    event_date: str | None = None
    report_date: str | None = None
    reporter: str | None = None
    source_perspective: str | None = None
    uncertainty: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class NotEstablishedItem(_StrictModel):
    """Explicit gap, negative search, or unverified claim."""

    item: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    checked_sources: list[str] = Field(default_factory=list)


class ConflictItem(_StrictModel):
    """Contradiction between two sources, reporters, or dates."""

    topic: str = Field(min_length=1)
    side_a: str = Field(min_length=1)
    sources_a: list[str] = Field(default_factory=list)
    side_b: str = Field(min_length=1)
    sources_b: list[str] = Field(default_factory=list)


class NotReadItem(_StrictModel):
    """Scope explicitly omitted or not inspected by the specialist."""

    scope: str = Field(min_length=1)
    reason: str = Field(min_length=1)


def _extract_json_candidates(raw_text: str) -> list[str]:
    stripped = raw_text.strip()
    if not stripped:
        return []
    candidates = [stripped]
    for match in _FENCED_JSON.finditer(stripped):
        inner = match.group(1).strip()
        if inner and inner not in candidates:
            candidates.append(inner)
    first = stripped.find("{")
    last = stripped.rfind("}")
    if 0 <= first < last:
        outer = stripped[first : last + 1].strip()
        if outer and outer not in candidates:
            candidates.append(outer)
    return candidates


def _format_ids(ids: list[str]) -> str:
    cleaned: list[str] = []
    for item in ids:
        ref = item.strip() if item else ""
        if not ref:
            continue
        if "/" in ref and not ref.startswith(("fhir:", "query:", "message_id:", "conversation:")):
            ref = f"fhir:{ref}"
        cleaned.append(ref)
    return f" [{', '.join(cleaned)}]" if cleaned else ""


class StructuredSpecialistReport(_StrictModel):
    """Lossless structured report produced by EHR, Radiologist, and Care agents."""

    findings: list[StructuredFinding] = Field(default_factory=list)
    not_established: list[NotEstablishedItem] = Field(default_factory=list)
    conflicts: list[ConflictItem] = Field(default_factory=list)
    not_read: list[NotReadItem] = Field(default_factory=list)

    @classmethod
    def parse(cls, raw_text: str) -> StructuredSpecialistReport | None:
        """Parse a specialist JSON payload (raw or fenced), returning None on failure."""
        for candidate in _extract_json_candidates(raw_text):
            try:
                data: Any = json.loads(candidate)
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict) or not (set(data) & _SECTION_KEYS):
                continue
            try:
                return cls.model_validate(data)
            except ValidationError:
                continue
        return None

    def all_source_ids(self, codec: CitationCodec | None = None) -> list[str]:
        """Collect all unique canonical source IDs across every section."""
        active_codec = codec or CitationCodec()
        chunks: list[str] = []
        for finding in self.findings:
            chunks.extend(finding.source_ids)
            chunks.append(finding.claim)
        for item in self.not_established:
            chunks.extend(item.checked_sources)
            chunks.append(item.item)
            chunks.append(item.reason)
        for conflict in self.conflicts:
            chunks.extend(conflict.sources_a)
            chunks.extend(conflict.sources_b)
        found: list[str] = []
        for chunk in chunks:
            for ref in active_codec.extract(chunk):
                if ref not in found:
                    found.append(ref)
        return found

    def render_prose(self) -> str:
        """Render the structured report deterministically without dropping metadata."""
        lines: list[str] = []
        if self.findings:
            lines.append("Findings:")
            for finding in self.findings:
                details: list[str] = []
                if (finding.relevance or "core").strip().lower() == "background":
                    details.append("background")
                if finding.qualifiers:
                    details.append(finding.qualifiers)
                if finding.verbatim_quote:
                    details.append(f'quote: "{finding.verbatim_quote}"')
                if finding.reporter:
                    details.append(f"reporter: {finding.reporter}")
                if finding.source_perspective:
                    details.append(f"perspective: {finding.source_perspective}")
                if finding.event_date:
                    details.append(f"event date: {finding.event_date}")
                if finding.report_date:
                    details.append(f"reported on {finding.report_date}")
                if finding.uncertainty:
                    details.append(f"uncertainty: {finding.uncertainty}")
                suffix = f" ({'; '.join(details)})" if details else ""
                lines.append(f"- {finding.claim}{suffix}{_format_ids(finding.source_ids)}")

        if self.not_established:
            if lines:
                lines.append("")
            lines.append("Not established:")
            for item in self.not_established:
                lines.append(
                    f"- {item.item}: {item.reason}{_format_ids(item.checked_sources)}"
                )

        if self.conflicts:
            if lines:
                lines.append("")
            lines.append("Conflicts:")
            for conflict in self.conflicts:
                lines.append(
                    f"- {conflict.topic}: {conflict.side_a}{_format_ids(conflict.sources_a)} "
                    f"vs {conflict.side_b}{_format_ids(conflict.sources_b)}"
                )

        if self.not_read:
            if lines:
                lines.append("")
            lines.append("Not read:")
            for item in self.not_read:
                lines.append(f"- {item.scope}: {item.reason}")

        return "\n".join(lines) if lines else "No findings, gaps, or unread scopes reported."


class SpecialistHandbackGuard:
    """OutputGuard verifying structured JSON format and source-ID completeness."""

    def __init__(self, codec: CitationCodec | None = None) -> None:
        self.codec = codec or CitationCodec()

    def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        del agent_name
        report = StructuredSpecialistReport.parse(answer)
        if report is None:
            return GuardDecision(
                passed=False,
                issues=("invalid_structured_handback",),
                repair_instruction=_STRUCTURED_FORMAT_REPAIR,
            )

        issues: list[str] = []
        for idx, finding in enumerate(report.findings, start=1):
            extracted = self.codec.extract(" ".join([*finding.source_ids, finding.claim]))
            if not extracted:
                issues.append(f"uncited_finding:{idx}")
        for idx, conflict in enumerate(report.conflicts, start=1):
            refs_a = self.codec.extract(" ".join(conflict.sources_a))
            refs_b = self.codec.extract(" ".join(conflict.sources_b))
            if not refs_a or not refs_b:
                issues.append(f"uncited_conflict:{idx}")

        care_q_ids = ledger.care_agent_question_ids
        cited_care_q = [ref for ref in report.all_source_ids(self.codec) if ref in care_q_ids]
        for ref in cited_care_q:
            issues.append(f"care_agent_question_cited:{ref}")

        if not issues:
            return GuardDecision(passed=True)
        repair = _STRUCTURED_GROUNDING_REPAIR.format(issues=", ".join(issues))
        if cited_care_q:
            repair += (
                f" Note: {', '.join(cited_care_q)} are Care Agent prompt questions (context only) "
                "and must be replaced with actual patient or caregiver reply `message_id`s."
            )
        return GuardDecision(
            passed=False,
            issues=tuple(issues),
            repair_instruction=repair,
        )
