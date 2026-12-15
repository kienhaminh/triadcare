"""Read retrieval evidence, consultations, and citation checks from a saved Doctor trace.

A trace is the list of tool records that one Doctor turn and its specialists produced.
Each record has agent, tool, arguments, observation, and error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from src.guardrails.citations import CitationCodec
from src.guardrails.evidence import EVIDENCE_TOOL_KIND, EvidenceLedger

DOCTOR = "Doctor Agent"
# The manuscript's specialist agents; Care Agent retrieval is PKL context, not a specialist.
SPECIALIST_TOOLS = {"consult_ehr": "ehr", "consult_radiologist": "radiologist"}
CARE_TOOL = "consult_care"
ANALYSIS_TOOLS = {"analyze_imaging_study", "analyze_mri", "analyze_pet", "analyze_dti"}
STORED_IMAGING_TOOL = "read_stored_imaging_results"
STORED_IMAGING_TOOLS = {"read_imaging_results", "read_stored_imaging_results"}
# A full check-in message ID, or a short ID of a message in the same session: `seq-4`,
# `:seq-4`, or `...:seq-4`.
_MESSAGE_OR_SHORT_ID = re.compile(
    r"(?P<full>imported:[\w.-]+:day-\d+:(?:patient|caregiver):seq-\d+)"
    r"|(?P<short>(?<![\w:.\-…])(?:\.\.\.|…)?:?seq-\d+\b)"
)

HISTORY_TOOLS: frozenset[str] = frozenset({"search_history", "list_history", "read_history"})
EVIDENCE_READ_TOOLS: frozenset[str] = frozenset(
    {
        "query_fhir",
        "read_fhir_resource",
        "count_fhir_records",
        "list_fhir_records",
        "list_patients",
        "list_imaging_studies",
        "analyze_imaging_study",
        "analyze_mri",
        "analyze_pet",
        "analyze_dti",
        "read_imaging_results",
        "read_stored_imaging_results",
        "read_check_ins",
        "list_check_ins",
        "count_conversations",
        "query_conversations",
        "search_conversations",
        "read_conversation_message",
    }
)

_NOT_WRITTEN = frozenset(
    {
        "agent",
        "check_ins_read",
        "cited_sources",
        "note",
        "consultation_id",
        "problems",
        "removed",
        "structured",
        "unquoted_retrieved_index",
    }
)
_TRAILING_TRUNCATION_MARKERS = (
    "\u2026[truncated]",
    "...[truncated]",
    "[truncated]",
    " [cut]",
    "[cut]",
)
_OMIT = object()


def normalize(text: str) -> str:
    """Collapse whitespace and casefold text for normalized comparison."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def written_text(result: dict[str, Any]) -> str:
    """Extract specialist written prose without runtime-attached metadata or sources."""
    if isinstance(result.get("answer"), str):
        return result["answer"]
    if result.get("status") == "invalid" and "text" in result:
        return result["text"] or ""
    lines = []
    for key, items in result.items():
        if key in _NOT_WRITTEN or not isinstance(items, list) or not items:
            continue
        lines.append(f"{key.replace('_', ' ').capitalize()}:")
        for item in items:
            if isinstance(item, dict) and "statement" in item:
                sources = ", ".join(item.get("sources") or [])
                lines.append(f"- {item.get('statement', '')} ({sources})")
            elif isinstance(item, dict):
                lines.append("- " + "; ".join(f"{k}: {v}" for k, v in item.items()))
            else:
                lines.append(f"- {item}")
    return "\n".join(lines)


def consultation_text(result: dict[str, Any]) -> str:
    """Format a consultation result as written prose plus attached cited sources."""
    answer = written_text(result)
    sources = result.get("cited_sources")
    if isinstance(sources, str) and sources.strip():
        return f"{answer}\n\nCited sources:\n{sources}" if answer else sources
    return answer


def retrieved_ids(
    trace: list[dict[str, Any]],
    *,
    extra_traces: Iterable[list[dict[str, Any]]] = (),
) -> set[str]:
    """Collect verified source IDs returned by successful evidence-read tools."""
    ledger = EvidenceLedger()
    for current_trace in (*extra_traces, trace):
        for step in current_trace:
            if step.get("error") is not None:
                continue
            tool = step.get("tool")
            if tool not in EVIDENCE_READ_TOOLS:
                continue
            raw_args = step.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            obs = step.get("observation")
            ledger.record_tool_output(tool, EVIDENCE_TOOL_KIND, args, obs, ok=True)
            if (
                tool == "list_fhir_records"
                and isinstance(obs, dict)
                and (obs.get("records") == [] or obs.get("types") == [])
            ):
                ledger.add_verified_id("query:list_fhir_records")
    return set(ledger.known_ids)


def expand_short_citations(text: str) -> str:
    """Write each short check-in ID in full, so that the citation code can read it.

    Some answers cite the later messages of one check-in session as `seq-4`, `:seq-4`, or
    `...:seq-4`. A short ID gets the session of the last full ID before it on its line. A short
    ID with no full ID before it on its line stays as it is. The runtime parser is not changed.
    """
    lines = []
    for line in CitationCodec.normalize_text(text).splitlines(keepends=True):
        session = ""

        def expand(match: re.Match) -> str:
            nonlocal session
            if match.group("full"):
                session = match.group("full").rpartition(":")[0]
                return match.group()
            if not session:
                return match.group()
            return f"{session}:{re.search(r'seq-\d+', match.group()).group()}"

        lines.append(_MESSAGE_OR_SHORT_ID.sub(expand, line))
    return "".join(lines)


def _check_text_citations(text: str, known: set[str]) -> dict[str, Any]:
    cited = CitationCodec.extract(expand_short_citations(text))
    unresolved = [
        citation
        for citation in cited
        if citation not in known
        or (
            citation.startswith("imported:")
            and not CitationCodec.is_valid_imported_message_id(citation)
        )
    ]
    return {"cited": len(cited), "unresolved": unresolved}


def citation_check(
    answer: str,
    trace: list[dict[str, Any]],
    *,
    extra_traces: Iterable[list[dict[str, Any]]] = (),
    request_text: str = "",
) -> dict[str, Any]:
    """Verify citations in the Doctor answer and specialist outputs against retrieved IDs."""
    specialists: dict[str, dict[str, Any]] = {}
    for step in trace:
        observation = step.get("observation")
        if not str(step.get("tool", "")).startswith("consult_") or not isinstance(
            observation, dict
        ):
            continue
        name = observation.get("agent")
        if not isinstance(name, str) or not name:
            continue
        known = retrieved_ids([s for s in trace if s.get("agent") == name])
        check = _check_text_citations(written_text(observation), known)
        total = specialists.setdefault(name, {"cited": 0, "unresolved": []})
        total["cited"] += check["cited"]
        total["unresolved"].extend(
            c for c in check["unresolved"] if c not in total["unresolved"]
        )
    allowed = retrieved_ids(trace, extra_traces=extra_traces) | set(
        CitationCodec.extract(request_text)
    )
    return {"answer": _check_text_citations(answer, allowed), "specialists": specialists}


def _dicts(value: Any) -> Iterator[dict]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _dicts(item)


def consultations(trace: list[dict], tool: str | None = None) -> list[dict]:
    """Return Doctor-level consultations with question, context, answer, and sources."""
    result = []
    for record in trace:
        name = record.get("tool", "")
        if record.get("agent") != DOCTOR or not name.startswith("consult_"):
            continue
        if tool is not None and name != tool:
            continue
        observation = (
            record.get("observation") if isinstance(record.get("observation"), dict) else {}
        )
        arguments = record.get("arguments") or {}
        context = arguments.get("context", "")
        result.append(
            {
                "tool": name,
                "question": arguments.get("question", ""),
                # A JSON request carries earlier statements as a list; judges read text.
                "context": context
                if isinstance(context, str)
                else json.dumps(context, ensure_ascii=False),
                "answer": written_text(observation),
                # Stored sources cited by the specialist, attached to the result by the runtime.
                "cited_sources": observation.get("cited_sources") or "",
                # The whole result: a JSON answer keeps the fields its agent wrote.
                "result": observation,
                "error": record.get("error"),
            }
        )
    return result


@dataclass
class Retrieval:
    """What the agent team actually read during one task."""

    ledger_text: dict[str, str] = field(default_factory=dict)  # message_id -> text read
    fhir: set[str] = field(default_factory=set)  # "Type/id"
    imaging_studies: set[str] = field(default_factory=set)  # analyzed or stored-result study IDs
    catalog_patients: set[str] = field(default_factory=set)
    imaging_patients: set[str] = field(default_factory=set)  # patients of those results

    def ledger_session_text(self, session_id: str) -> str:
        """Return text read from one check-in session in turn order."""
        prefix = f"{session_id}:"
        found = [
            (int(message_id.rsplit("seq-", 1)[-1]) if "seq-" in message_id else 0, text)
            for message_id, text in self.ledger_text.items()
            if message_id.startswith(prefix)
        ]
        return "\n".join(text for _, text in sorted(found))


def _merge(chunks: list[tuple[int, str]]) -> str:
    """Join content pages by character offset; overlapping pages extend each other."""
    segments: list[tuple[int, int, str]] = []
    for start, text in sorted(chunks):
        if start < 0 or not text:
            continue
        end = start + len(text)
        if segments and start <= segments[-1][1]:
            first, last, joined = segments[-1]
            if end > last:
                segments[-1] = (first, end, joined[: start - first] + text)
        else:
            segments.append((start, end, text))
    return "\n".join(text for _, _, text in segments)


def _strip_truncation_marker(text: str) -> str:
    for marker in _TRAILING_TRUNCATION_MARKERS:
        if text.endswith(marker):
            return text[: -len(marker)]
    return text


def _clip_at_json_offset(value: Any, limit: int, pos: int = 0) -> tuple[Any, int]:
    """Clip a JSON-serializable value to the content visible before character offset limit."""
    if pos >= limit:
        return _OMIT, pos
    if isinstance(value, dict):
        pos += 1
        out: dict[Any, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index > 0:
                pos += 2
            key_json = json.dumps(str(key), ensure_ascii=False)
            pos += len(key_json) + 2
            if pos > limit:
                break
            clipped, pos = _clip_at_json_offset(item, limit, pos)
            if clipped is not _OMIT:
                out[key] = clipped
            if pos >= limit:
                break
        return out, pos + 1
    if isinstance(value, list):
        pos += 1
        out_list: list[Any] = []
        for index, item in enumerate(value):
            if index > 0:
                pos += 2
            if pos >= limit:
                break
            clipped, pos = _clip_at_json_offset(item, limit, pos)
            if clipped is not _OMIT:
                out_list.append(clipped)
            if pos >= limit:
                break
        return out_list, pos + 1
    if isinstance(value, str):
        encoded = json.dumps(value, ensure_ascii=False)
        end = pos + len(encoded)
        if end <= limit:
            return value, end
        budget = limit - (pos + 1)
        if budget <= 0:
            return _OMIT, limit
        kept: list[str] = []
        used = 0
        for character in value:
            char_len = len(json.dumps(character, ensure_ascii=False)) - 2
            if used + char_len > budget:
                break
            used += char_len
            kept.append(character)
        return "".join(kept), limit
    encoded = json.dumps(value, ensure_ascii=False, default=str)
    end = pos + len(encoded)
    if end <= limit:
        return value, end
    return _OMIT, limit


def _visible_observation(
    record: dict[str, Any],
    trace: list[dict[str, Any]],
    record_index: int,
) -> Any:
    """Clip a trace observation to what the model actually read when truncated_at is set."""
    observation = record.get("observation")
    truncated_at = record.get("truncated_at")
    if (
        observation is None
        or truncated_at is None
        or isinstance(truncated_at, bool)
        or not isinstance(truncated_at, int)
    ):
        return observation
    if truncated_at <= 0:
        return None
    clean_obs = (
        {k: v for k, v in observation.items() if not k.startswith("_")}
        if isinstance(observation, dict)
        else observation
    )
    serialized = json.dumps(clean_obs, ensure_ascii=False, default=str)
    if truncated_at >= len(serialized):
        return observation
    effective_limit = truncated_at
    agent = record.get("agent")
    pages: list[tuple[int, int]] = []
    for step in trace[record_index + 1 :]:
        if step.get("error") is not None or step.get("tool") != "read_tool_result":
            continue
        if agent is not None and step.get("agent") != agent:
            continue
        page_obs = step.get("observation")
        if not isinstance(page_obs, dict) or page_obs.get("total_characters") != len(serialized):
            continue
        content = page_obs.get("content")
        offset = page_obs.get("content_offset")
        if (
            isinstance(content, str)
            and isinstance(offset, int)
            and not isinstance(offset, bool)
            and offset >= 0
            and serialized.startswith(content, offset)
        ):
            pages.append((offset, offset + len(content)))
    for start, end in sorted(pages):
        if start <= effective_limit < end:
            effective_limit = end
    if effective_limit >= len(serialized):
        return observation
    clipped, _ = _clip_at_json_offset(clean_obs, effective_limit)
    return None if clipped is _OMIT else clipped


def retrieval(trace: list[dict]) -> Retrieval:
    """Extract all evidence segments, FHIR IDs, and imaging scope read in a trace."""
    evidence = Retrieval()
    pages: dict[str, list[tuple[int, str]]] = {}
    for index, record in enumerate(trace):
        if record.get("error") is not None:
            continue
        observation = _visible_observation(record, trace, index)
        if observation is None:
            continue
        tool = record.get("tool", "")
        for item in _dicts(observation):
            message_id = item.get("message_id")
            content = item.get("content")
            if isinstance(message_id, str) and isinstance(content, str):
                raw_offset = item.get("content_offset")
                if raw_offset is None:
                    offset = 0
                elif (
                    isinstance(raw_offset, bool)
                    or not isinstance(raw_offset, int)
                    or raw_offset < 0
                ):
                    continue
                else:
                    offset = raw_offset
                item_truncated_at = item.get("truncated_at")
                if isinstance(item_truncated_at, int) and not isinstance(item_truncated_at, bool):
                    if item_truncated_at <= 0:
                        continue
                    content = content[:item_truncated_at]
                content = _strip_truncation_marker(content)
                if content:
                    pages.setdefault(message_id, []).append((offset, content))
            if isinstance(item.get("resourceType"), str) and isinstance(item.get("id"), str):
                evidence.fhir.add(f"{item['resourceType']}/{item['id']}")
        if isinstance(observation, dict):
            analyzed = tool in ANALYSIS_TOOLS and isinstance(observation.get("study_id"), str)
            stored = tool in STORED_IMAGING_TOOLS and observation.get("stored_results")
            if analyzed or stored:
                evidence.imaging_studies.add(observation["study_id"])
                if isinstance(observation.get("patient_id"), str):
                    evidence.imaging_patients.add(observation["patient_id"])
            if tool == "list_imaging_studies" and isinstance(observation.get("patient_id"), str):
                evidence.catalog_patients.add(observation["patient_id"])
    for message_id, chunks in pages.items():
        merged = _merge(chunks)
        if merged:
            evidence.ledger_text[message_id] = merged
    return evidence


def source_retrieved(
    source_id: str,
    source_text: str,
    quote: str,
    patient_id: str,
    evidence: Retrieval,
) -> bool:
    """Check whether the team read the anchored source of one reference unit."""
    kind, _, rest = source_id.partition(":")
    if kind == "raw-check-in":
        # raw-check-in:<scenario>:day-N:<role> is stored as session imported:<scenario>:day-N:<role>.
        text = normalize(evidence.ledger_session_text(f"imported:{rest}"))
        return bool(text) and normalize(quote) in text
    if kind == "fhir":
        return rest in evidence.fhir
    if kind == "imaging-fixture":
        try:
            studies = json.loads(source_text).get("image_ids", [])
        except (json.JSONDecodeError, AttributeError):
            studies = []
        if studies:
            return any(study in evidence.imaging_studies for study in studies)
        return patient_id in evidence.catalog_patients | evidence.imaging_patients
    return False
