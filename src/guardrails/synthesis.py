"""Hidden output guard enforcing specialist finding coverage and cited factual claims."""

from __future__ import annotations

import re
from datetime import date

from src.guardrails.base import GuardDecision
from src.guardrails.citations import CitationCodec
from src.guardrails.evidence import EvidenceLedger

_ADVICE_PREFIXES = (
    "advise",
    "recommend",
    "consider",
    "discuss",
    "confirm",
    "ask",
    "monitor",
    "please",
    "review",
    "note:",
    "next step",
    "follow-up:",
    "leave prescribing",
    "in summary",
    "overall",
    "call",
    "seek",
    "arrange",
    "contact",
    "prioritize",
    "escalate",
    "do not",
    "don't",
    "if ",
    "stay with",
    "keep ",
    "khuyến nghị",
    "đề nghị",
    "lưu ý",
    "cần hỏi",
    "bước tiếp theo",
    "tóm tắt",
)
_TABLE_SEPARATOR = re.compile(r"^\|?[\s:-]+(?:\|[\s:-]+)+\|?$")
_HRULE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_FACTUAL_CUE = re.compile(
    r"\b(?:day\s+\d+|\d{4}-\d{2}-\d{2}|"
    r"\d+(?:\.\d+)?\s*(?:mg|mcg|ml|mmhg|bpm|kg|lb|%|cm|mm|days?|weeks?|hours?|times?)|"
    r"patient|caregiver|reported|stated|denied|missed|took|started|stopped|increased|"
    r"decreased|showed|measured|mri|pet|dti|suvr|fhir|check-in|"
    r"bệnh nhân|người chăm sóc|báo cáo|uống thuốc)\b",
    re.IGNORECASE,
)
_WEEKDAY_BEFORE_DATE = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"(?:\s+(?:morning|afternoon|evening|night))?"
    r"(?:\s*,|\s*\()\s*(\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_DATE_BEFORE_WEEKDAY = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})\s*\(\s*(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s*\)",
    re.IGNORECASE,
)


def _find_weekday_date_mismatches(text: str) -> list[tuple[str, str, str]]:
    """Return (claimed_weekday, iso_date, actual_weekday) mismatches in appositive pairs."""
    pairs: list[tuple[str, str]] = [
        (match.group(1), match.group(2)) for match in _WEEKDAY_BEFORE_DATE.finditer(text)
    ]
    pairs.extend(
        (match.group(2), match.group(1)) for match in _DATE_BEFORE_WEEKDAY.finditer(text)
    )
    mismatches: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for weekday, iso_date in pairs:
        key = (weekday.lower(), iso_date)
        if key in seen:
            continue
        seen.add(key)
        try:
            actual = date.fromisoformat(iso_date).strftime("%A")
        except ValueError:
            mismatches.append((weekday, iso_date, "invalid calendar date"))
            continue
        if actual.lower() != weekday.lower():
            mismatches.append((weekday, iso_date, actual))
    return mismatches


def _display_ref(ref: str) -> str:
    if "/" in ref and not ref.startswith(("fhir:", "query:", "message_id:", "conversation:")):
        return f"fhir:{ref}"
    return ref


def _strip_markdown(line: str) -> str:
    return line.strip().lstrip("#>-* ").lstrip("*_`").strip()


def _extract_factual_lines(text: str, codec: CitationCodec) -> list[tuple[str, bool]]:
    """Return (cleaned_line, has_citation) pairs for factual claim lines."""
    lines = text.splitlines()
    entries: list[dict[str, object]] = []
    in_fence = False
    previous_claim_idx: int | None = None

    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            previous_claim_idx = None
            continue
        if in_fence or not stripped:
            previous_claim_idx = None
            continue
        if stripped.startswith("#") or _HRULE.fullmatch(stripped) or _TABLE_SEPARATOR.fullmatch(stripped):
            previous_claim_idx = None
            continue

        refs_on_line = codec.extract(stripped)
        cleaned = _strip_markdown(stripped)
        # Check if line is citation-only continuation for the preceding statement.
        if refs_on_line and len(cleaned) <= sum(len(ref) for ref in refs_on_line) + 12:
            if previous_claim_idx is not None:
                entries[previous_claim_idx]["cited"] = True
            continue

        if cleaned.endswith("?"):
            previous_claim_idx = None
            continue
        lowered = cleaned.casefold()
        if lowered.startswith(_ADVICE_PREFIXES):
            previous_claim_idx = None
            continue
        # Pure section lead-ins like "Medications:" with no numeric/clinical detail.
        if cleaned.endswith(":") and not _FACTUAL_CUE.search(cleaned):
            previous_claim_idx = None
            continue

        is_factual = len(cleaned) >= 40 or bool(_FACTUAL_CUE.search(cleaned))
        if not is_factual:
            previous_claim_idx = None
            continue

        previous_claim_idx = len(entries)
        entries.append({"text": cleaned, "cited": bool(refs_on_line)})

    return [(str(item["text"]), bool(item["cited"])) for item in entries]


_ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_IMAGING_TIME_QUALIFIERS = (
    "execution",
    "model run",
    "runtime",
    "when the model ran",
    "after the review date",
    "after review",
    "not the acquisition",
    "not an acquisition",
    "not the scan date",
    "not a clinical event date",
)


def _find_unqualified_post_review_dates(text: str, review_date: str | None) -> list[str]:
    """Find ISO dates after review_date that lack an imaging runtime-timestamp qualification."""
    if not review_date:
        return []
    later = sorted(
        {m.group(1) for m in _ISO_DATE.finditer(text) if m.group(1) > review_date}
    )
    if not later:
        return []
    lowered = text.casefold()
    if any(phrase in lowered for phrase in _IMAGING_TIME_QUALIFIERS):
        return []
    return later


_SENTENCE_WITH_TRAIL = re.compile(r"[^.!?\n]+(?:[.!?]+(?:\s*\[[^\]]+\])+|[.!?]+|\s*$)")
_CHECKIN_REPORT_DATE_RE = (
    re.compile(
        r"\b(?:reported|stated|said|noted|recorded)\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcheck-?in\s+(?:recorded\s+)?(?:on\s+)?(\d{4}-\d{2}-\d{2})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bon\s+(\d{4}-\d{2}-\d{2})\s*,\s*(?:the\s+)?(?:caregiver|patient|[A-Z][a-z]+)"
        r"\s+(?:reported|stated|said|noted)\b",
        re.IGNORECASE,
    ),
)


def _find_checkin_report_date_mismatches(
    text: str, codec: CitationCodec, ledger: EvidenceLedger
) -> list[tuple[str, tuple[str, ...]]]:
    """Find explicit check-in report dates that disagree with cited message recorded_at dates."""
    mismatches: list[tuple[str, tuple[str, ...]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for line in text.splitlines():
        for chunk in _SENTENCE_WITH_TRAIL.findall(line):
            refs = codec.extract(chunk)
            if not refs:
                continue
            recorded_dates = [ledger.check_in_recorded_date(ref) for ref in refs]
            if not all(recorded_dates):
                continue
            actual = tuple(sorted({d for d in recorded_dates if d is not None}))
            for pattern in _CHECKIN_REPORT_DATE_RE:
                for match in pattern.finditer(chunk):
                    claimed = match.group(1)
                    if claimed not in actual:
                        key = (claimed, actual)
                        if key not in seen:
                            seen.add(key)
                            mismatches.append(key)
    return mismatches


class SynthesisGuard:
    """Verify Doctor Agent cites factual claims and keeps specialist findings, conflicts, and gaps."""

    def __init__(
        self,
        codec: CitationCodec | None = None,
        *,
        max_uncited: int = 5,
        max_omitted_findings: int = 12,
        max_omitted_per_specialist: int = 6,
        max_partial_findings: int = 8,
        max_omitted_conflicts: int = 3,
        max_omitted_gaps: int = 3,
    ) -> None:
        self.codec = codec or CitationCodec()
        self.max_uncited = max_uncited
        self.max_omitted_findings = max_omitted_findings
        self.max_omitted_per_specialist = max_omitted_per_specialist
        self.max_partial_findings = max_partial_findings
        self.max_omitted_conflicts = max_omitted_conflicts
        self.max_omitted_gaps = max_omitted_gaps

    def check(
        self,
        answer: str,
        ledger: EvidenceLedger,
        *,
        agent_name: str,
        include_omissions: bool = True,
    ) -> GuardDecision:
        if agent_name != "Doctor Agent":
            return GuardDecision(passed=True)

        normalized = self.codec.normalize_text(answer)
        cited_set = set(self.codec.extract(normalized))
        issues: list[str] = []
        notes: list[str] = []

        # 1. Flag uncited factual statements when verified evidence was retrieved in this turn.
        if ledger.known_ids:
            uncited = [
                text
                for text, has_citation in _extract_factual_lines(normalized, self.codec)
                if not has_citation
            ][: self.max_uncited]
            for snippet in uncited:
                issues.append(f"uncited_claim:{snippet[:60]}")
            if uncited:
                formatted = "; ".join(f'"{item[:90]}"' for item in uncited)
                notes.append(
                    f"These factual lines lack an inline source ID: {formatted}. "
                    "Attach exact verified inline source IDs from retrieved source records "
                    "(`cited_sources` or tool outputs) on each factual line, or remove/restate "
                    "unsupported claims."
                )

        # 2. Flag omitted findings, conflicts, and checked gaps from specialist handbacks.
        omitted_findings: list[str] = []
        partial_findings: list[str] = []
        omitted_conflicts: list[str] = []
        omitted_gaps: list[str] = []

        if include_omissions:
            for report in ledger.specialist_reports:
                omitted_for_report = 0
                for claim_snippet, source_ids in report.finding_items:
                    if (
                        omitted_for_report < self.max_omitted_per_specialist
                        and len(omitted_findings) < self.max_omitted_findings
                        and source_ids
                        and not any(src in cited_set for src in source_ids)
                    ):
                        issues.append(f"omitted_finding:{source_ids[0]}")
                        omitted_findings.append(
                            f"{report.agent}: {claim_snippet} [{', '.join(_display_ref(s) for s in source_ids)}]"
                        )
                        omitted_for_report += 1
                    elif (
                        len(partial_findings) < self.max_partial_findings
                        and claim_snippet != report.agent
                        and len(source_ids) > 1
                        and any(src in cited_set for src in source_ids)
                    ):
                        missing = [
                            src
                            for src in source_ids
                            if src not in cited_set and src not in ledger.care_agent_question_ids
                        ]
                        if missing:
                            issues.append(f"partial_finding_sources:{missing[0]}")
                            partial_findings.append(
                                f"{report.agent}: {claim_snippet} "
                                f"(missing: [{', '.join(_display_ref(s) for s in missing)}])"
                            )

                for topic, sources_a, sources_b in report.conflict_items:
                    missing_a = bool(sources_a) and not any(src in cited_set for src in sources_a)
                    missing_b = bool(sources_b) and not any(src in cited_set for src in sources_b)
                    if len(omitted_conflicts) < self.max_omitted_conflicts and (
                        missing_a or missing_b
                    ):
                        issues.append(f"omitted_conflict:{topic[:60]}")
                        omitted_conflicts.append(
                            f"{topic} (A: [{', '.join(_display_ref(s) for s in sources_a)}], "
                            f"B: [{', '.join(_display_ref(s) for s in sources_b)}])"
                        )

                for item_snippet, checked_sources in report.not_established_items:
                    if (
                        len(omitted_gaps) < self.max_omitted_gaps
                        and checked_sources
                        and not any(src in cited_set for src in checked_sources)
                    ):
                        issues.append(f"omitted_not_established:{checked_sources[0]}")
                        omitted_gaps.append(
                            f"{item_snippet} [{', '.join(_display_ref(s) for s in checked_sources)}]"
                        )

        if omitted_findings:
            notes.append(
                "Specialist findings were omitted from the answer: "
                + "; ".join(omitted_findings)
                + ". Include every relevant finding with its qualifiers, dates, reporter, "
                "uncertainty, and inline source IDs, or state briefly why an item is out of scope."
            )
        if partial_findings:
            notes.append(
                "Partially cited core specialist findings dropped supporting source IDs: "
                + "; ".join(partial_findings)
                + ". Check those missing records in `cited_sources`; for each claim included in your "
                "answer, preserve all relevant supporting inline source IDs (and any omitted details or "
                "quotes they carry) rather than keeping only a subset of a multi-source finding."
            )
        if omitted_conflicts:
            notes.append(
                "Specialist conflicts were not fully reported: "
                + "; ".join(omitted_conflicts)
                + ". Report both sides of each conflict with their exact inline source IDs."
            )
        if omitted_gaps:
            notes.append(
                "Explicit `not_established` checks were omitted: "
                + "; ".join(omitted_gaps)
                + ". Preserve relevant gaps and cite their checked query/source IDs."
            )

        # 3. Verify appositive weekday-to-ISO-date pairs against calendar reality.
        mismatches = _find_weekday_date_mismatches(normalized)
        if mismatches:
            mismatch_notes: list[str] = []
            for weekday, iso_date, actual in mismatches:
                issues.append(f"weekday_date_mismatch:{iso_date}:{weekday}!={actual}")
                mismatch_notes.append(f"{iso_date} is {actual} (not {weekday})")
            notes.append(
                "Calendar weekday-date mismatches found: "
                + "; ".join(mismatch_notes)
                + ". Verify the retrieved source records and correct the weekday or ISO date."
            )

        # 3b. Verify explicit check-in report dates against cited messages' recorded_at dates.
        date_mismatches = _find_checkin_report_date_mismatches(normalized, self.codec, ledger)
        if date_mismatches:
            date_notes: list[str] = []
            for claimed, actual in date_mismatches:
                actual_str = "/".join(actual)
                issues.append(f"checkin_report_date_mismatch:{claimed}!={actual_str}")
                date_notes.append(f"{claimed} (cited message recorded_at: {actual_str})")
            notes.append(
                "Check-in report dates do not match the cited messages' `recorded_at` dates: "
                + "; ".join(date_notes)
                + ". Align each `reported on YYYY-MM-DD` date with the cited message's actual "
                "check-in recording date, or cite the check-in recorded on that date."
            )

        # 4. Block citing Care Agent prompt question IDs as patient/caregiver statements.
        cited_care_q = sorted(ref for ref in cited_set if ref in ledger.care_agent_question_ids)
        if cited_care_q:
            for ref in cited_care_q:
                issues.append(f"care_agent_question_cited:{ref}")
            notes.append(
                "Care Agent prompt question IDs were cited as evidence: "
                + ", ".join(cited_care_q)
                + ". Care Agent questions are context only, not patient or caregiver statements. "
                "Cite only the reporter's reply `message_id` and state only what the reporter actually said."
            )

        # 5. Require runtime timestamp qualification when citing imaging-result after review_date.
        if any(ref.startswith("imaging-result:") for ref in cited_set):
            unqualified_dates = _find_unqualified_post_review_dates(
                normalized, ledger.review_date
            )
            if unqualified_dates:
                for dt in unqualified_dates:
                    issues.append(f"imaging_timestamp_unqualified:{dt}")
                notes.append(
                    "Imaging runtime timestamp(s) "
                    + ", ".join(unqualified_dates)
                    + f" fall after the review date ({ledger.review_date}) without qualification. "
                    "State explicitly that this date is the model execution timestamp falling "
                    "after the review date, not the scan acquisition date or a clinical event date. "
                    "Do not infer from analyzed_at alone that the study or analysis was "
                    "unavailable as of the review date."
                )

        if not issues:
            return GuardDecision(passed=True)
        return GuardDecision(
            passed=False,
            issues=tuple(issues),
            repair_instruction="\n\n".join(notes),
        )
