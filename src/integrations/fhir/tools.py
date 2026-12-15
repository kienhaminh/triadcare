"""EHR tools: bounded, patient-scoped FHIR reads, counts, and paginated queries."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from dataclasses import dataclass

from src.integrations.fhir import bundle, server
from src.integrations.fhir.arguments import (
    CLINICAL_DATE_FILTERS,
    COUNT_FHIR_PARAMETERS,
    FHIR_RESOURCE_TYPES,
    QUERY_FHIR_PARAMETERS,
    READ_FHIR_PARAMETERS,
    main_date_parameter,
    prepare_query_args,
    validate_count_args,
    validate_patient_id,
    validate_read_args,
    validate_search,
)
from src.integrations.fhir.projection import project_resource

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

_TOOL_OUTPUT_LIMIT = 64 * 1024
MODEL_PAGE_CHARS = 10_000
RECORD_PAGE_OUTPUT_LIMIT = server.RESPONSE_LIMIT
_CURSOR_STORE_LIMIT = 32
_CURSOR_PAGE_LIMIT = 100
_PATIENT_LIST_COUNT = 50


def _enforce_scope_patient(patient_id: str | None, scope_patient_id: str | None) -> None:
    if scope_patient_id is None:
        return
    if patient_id is not None and patient_id != validate_patient_id(scope_patient_id):
        raise ValueError("FHIR query is scoped to a different patient.")


async def search_patients(args: dict, *, scope_patient_id: str | None = None) -> dict:
    """Search a bounded Patient page by name or exact FHIR id."""
    if not isinstance(args, dict):
        raise ValueError("FHIR patient search arguments must be an object.")  # noqa: TRY004
    if set(args) - {"search", "patient_id"}:
        raise ValueError("FHIR patient search contains an unsupported argument.")

    patient_id = validate_patient_id(args["patient_id"]) if "patient_id" in args else None
    _enforce_scope_patient(patient_id, scope_patient_id)
    search = args.get("search")
    if search is not None:
        search = validate_search(search)
    if patient_id is not None and search is not None:
        raise ValueError("FHIR patient search accepts a name or exact id, not both.")
    if patient_id is None and scope_patient_id is not None:
        patient_id = validate_patient_id(scope_patient_id)

    root = server.root()
    params = [("_count", str(_PATIENT_LIST_COUNT))]
    if patient_id is not None:
        params.append(("_id", patient_id))
    elif search is not None:
        params.append(("name", search))

    payload, request_url = await server.request_json(f"{root}/Patient", params=params)
    resources, total, raw_next_url = bundle.validated_bundle(
        payload, "Patient", patient_id, _PATIENT_LIST_COUNT, root
    )
    next_url = None
    if raw_next_url is not None:
        next_url = bundle.validate_next_url(raw_next_url, request_url, root, "Patient")

    projected = _project_resources(resources)
    result = {
        "resources": projected,
        "total": total,
        "has_more": (
            next_url is not None
            or (total is not None and total > len(projected))
            or (total is None and len(projected) == _PATIENT_LIST_COUNT)
        ),
    }
    _check_tool_output(result)
    return result


def _check_tool_output(result: dict, limit: int = _TOOL_OUTPUT_LIMIT) -> None:
    try:
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        raise ValueError(
            "FHIR server returned a resource that could not be processed safely."
        ) from None
    if len(encoded) > limit:
        raise ValueError(
            f"FHIR tool output exceeded {limit // 1024} KiB; use a smaller query or lower count."
        )


def _project_resources(resources: list[dict]) -> list[dict]:
    return [project_resource(resource) for resource in resources]


def _model_view(resource: dict, patient_id: str | None) -> dict:
    view = dict(resource)
    for key in ("subject", "patient"):
        if (view.get(key) or {}).get("reference") == f"Patient/{patient_id}":
            del view[key]
    notes = view.get("_projection") or {}
    if not (
        notes.get("clinical_text_omitted") or notes.get("source_subsetted") or notes.get("truncated")
    ):
        view.pop("_projection", None)
    resource_type = view.get("resourceType")
    resource_id = view.get("id")
    if isinstance(resource_type, str) and isinstance(resource_id, str) and resource_id:
        return {"source_id": f"fhir:{resource_type}/{resource_id}", **view}
    return view


def _fit_page(result: dict, resources: list[dict], budget: int | None) -> int:
    if budget is None or not resources:
        return len(resources)
    used = len(json.dumps({**result, "resources": []}, ensure_ascii=False))
    for index, resource in enumerate(resources):
        used += len(json.dumps(resource, ensure_ascii=False)) + (2 if index else 0)
        if used > budget:
            return max(1, index)
    return len(resources)


@dataclass(frozen=True)
class _Cursor:
    root: str
    patient_id: str | None
    resource_type: str
    count: int
    next_url: str | None
    seen_urls: tuple[str, ...]
    consumed: int
    total: int | None
    buffered: tuple[dict, ...]
    arguments: dict
    scan_complete: bool = True
    scanned_count: int = 0


def _resume(
    cursors: dict | None, cursor: str, root: str, resource_type: str, patient_id: str | None
) -> _Cursor:
    if cursors is None:
        raise ValueError("FHIR cursor is unavailable outside its original Doctor turn.")
    state = cursors.get(cursor)
    if state is None:
        raise ValueError("FHIR cursor is unknown or expired.")
    if (state.root, state.patient_id, state.resource_type) != (root, patient_id, resource_type):
        raise ValueError("FHIR cursor does not match this server, patient, or resource type.")
    if not state.buffered and len(state.seen_urls) >= _CURSOR_PAGE_LIMIT:
        raise ValueError("FHIR cursor state is invalid or expired.")
    # Pop atomically before awaiting so concurrent calls cannot consume the same cursor twice.
    cursors.pop(cursor, None)
    return state


async def _fetch_page(
    endpoint: str,
    params: list[tuple[str, str]] | None,
    resource_type: str,
    patient_id: str | None,
    count: int,
    root: str,
    seen_urls: tuple[str, ...],
) -> tuple[list[dict], int | None, str | None, tuple[str, ...]]:
    payload, request_url = await server.request_json(endpoint, params=params)
    resources, total, raw_next_url = bundle.validated_bundle(
        payload, resource_type, patient_id, count, root
    )
    next_url = None
    if raw_next_url is not None:
        next_url = bundle.validate_next_url(raw_next_url, request_url, root, resource_type)
    seen_urls = (*seen_urls, bundle.canonical_url(request_url))
    if next_url is not None and bundle.canonical_url(next_url) in seen_urls:
        raise ValueError("FHIR pagination repeated a page and was stopped safely.")
    if len(seen_urls) > _CURSOR_PAGE_LIMIT:
        raise ValueError("FHIR pagination exceeded the safe page limit.")
    return _project_resources(resources), total, next_url, seen_urls


def _search_params(
    resource_type: str, patient_id: str | None, count: int, filters: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    params = [("_count", str(count)), ("_total", "accurate")]
    if resource_type == "Patient":
        if patient_id is not None:
            params.append(("_id", patient_id))
    else:
        params.append(("patient", f"Patient/{patient_id}"))
    return [*params, *filters]


_SCAN_COUNT = 200
_SCAN_LIMIT = 2_000


async def _scan(
    root: str, resource_type: str, patient_id: str | None, filters: list[tuple[str, str]]
) -> tuple[list[dict], int | None, bool]:
    records: list[dict] = []
    endpoint = f"{root}/{resource_type}"
    params = _search_params(resource_type, patient_id, _SCAN_COUNT, filters)
    seen: tuple[str, ...] = ()
    total = None
    while True:
        page, page_total, next_url, seen = await _fetch_page(
            endpoint, params, resource_type, patient_id, _SCAN_COUNT, root, seen
        )
        total = page_total if total is None else total
        records += page
        if next_url is None:
            return records, total, True
        if len(records) >= _SCAN_LIMIT:
            return records, total, False
        endpoint, params = next_url, None


_NOT_TEXT = frozenset(
    {"id", "reference", "system", "url", "resourceType", "meta", "_projection", "contentType"}
)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in _NOT_TEXT:
                yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _matches(resource: dict, words: tuple[str, ...]) -> bool:
    text = " ".join(_strings(resource)).lower()
    return all(word in text for word in words)


_MED_STATUS_PRIORITY = {"active": 0, "stopped": 1, "on-hold": 1}


def _prioritize_medication_requests(records: list[dict]) -> list[dict]:
    """Order active and stopped/on-hold orders ahead of historical completed refills."""
    return sorted(
        records,
        key=lambda r: _MED_STATUS_PRIORITY.get(str(r.get("status") or "").lower(), 2),
    )


async def query_fhir(
    args: dict,
    *,
    cursors: dict[str, _Cursor] | None = None,
    output_limit: int = _TOOL_OUTPUT_LIMIT,
    page_chars: int | None = MODEL_PAGE_CHARS,
    scope_patient_id: str | None = None,
) -> dict:
    """Search patient resources with per-agent cursor state and optional patient scope."""
    query = prepare_query_args(args)
    resource_type, patient_id, count = query.resource_type, query.patient_id, query.count
    _enforce_scope_patient(patient_id, scope_patient_id)
    if patient_id is None and scope_patient_id is not None:
        patient_id = validate_patient_id(scope_patient_id)
    filters, cursor = query.filters, query.cursor
    root = server.root()

    previous = None
    scan_complete = True
    scanned_count = 0
    prioritize_meds = (
        cursor is None
        and resource_type == "MedicationRequest"
        and query.arguments.get("sort", "newest") != "oldest"
        and not any(name in {"status", "_id"} for name, _ in filters)
    )
    if cursor is None and query.words:
        consumed = 0
        scanned, _, scan_complete = await _scan(root, resource_type, patient_id, filters)
        scanned_count = len(scanned)
        projected = [record for record in scanned if _matches(record, query.words)]
        if prioritize_meds:
            projected = _prioritize_medication_requests(projected)
        total = len(projected) if scan_complete else None
        next_url, seen_urls = None, ()
    elif cursor is None and prioritize_meds:
        consumed = 0
        scanned, total, scan_complete = await _scan(root, resource_type, patient_id, filters)
        scanned_count = len(scanned)
        projected = _prioritize_medication_requests(scanned)
        if total is None and scan_complete:
            total = len(projected)
        next_url, seen_urls = None, ()
    elif cursor is None:
        consumed = 0
        projected, total, next_url, seen_urls = await _fetch_page(
            f"{root}/{resource_type}",
            _search_params(resource_type, patient_id, count, filters),
            resource_type,
            patient_id,
            count,
            root,
            (),
        )
    else:
        previous = _resume(cursors, cursor, root, resource_type, patient_id)
        if any(previous.arguments.get(k) != v for k, v in query.arguments.items()):
            cursors[cursor] = previous
            raise ValueError(
                "A continuation must repeat the first call's arguments unchanged or leave "
                "them out. Start a new query to change them."
            )
        count, consumed = previous.count, previous.consumed
        scan_complete = previous.scan_complete
        scanned_count = previous.scanned_count
        projected = list(previous.buffered)
        total, next_url, seen_urls = previous.total, previous.next_url, previous.seen_urls
        if next_url is not None and len(projected) < count:
            endpoint = bundle.validate_next_url(next_url, root, root, resource_type)
            if bundle.canonical_url(endpoint) in seen_urls:
                raise ValueError("FHIR pagination repeated a page and was stopped safely.")
            page, total, next_url, seen_urls = await _fetch_page(
                endpoint, None, resource_type, patient_id, count, root, seen_urls
            )
            projected += page

    result = {
        "source": "fhir",
        "resource_type": resource_type,
        "patient_id": patient_id,
        **(
            {"sort": (previous.arguments if previous is not None else query.arguments).get("sort", "newest")}
            if resource_type != "Patient"
            else {}
        ),
        "resources": [],
        "total": total,
        "returned": 0,
        "has_more": False,
        "next_cursor": None,
    }
    if not scan_complete:
        result["text_scan"] = f"Only the first {scanned_count} records in sort order were searched."
    if cursor is None and not query.words and any(n in CLINICAL_DATE_FILTERS for n, _ in filters):
        result["outside_date_filter"] = None
        kept = [(n, v) for n, v in filters if n not in CLINICAL_DATE_FILTERS and n != "_sort"]
        try:
            if total is not None:
                result["outside_date_filter"] = max(
                    await _count(root, resource_type, patient_id, kept) - total, 0
                )
        except ValueError:
            pass
        if total == 0 and (result["outside_date_filter"] or 0) > 0 and resource_type != "Patient":
            try:
                preview_filters = [*kept, ("_sort", f"-{main_date_parameter(resource_type)}")]
                preview_records, _, _, _ = await _fetch_page(
                    f"{root}/{resource_type}",
                    _search_params(resource_type, patient_id, 3, preview_filters),
                    resource_type,
                    patient_id,
                    3,
                    root,
                    (),
                )
                preview_rows = _index_rows([_index_entry(r) for r in preview_records])[:3]
                if preview_rows:
                    result["nearest_outside_window"] = preview_rows
                    result["nearest_outside_window_note"] = (
                        "Index preview of newest records outside the date filter; "
                        "call query_fhir with filters._id to read full clinical details."
                    )
            except ValueError:
                pass
    if page_chars is not None:
        projected = [_model_view(resource, patient_id) for resource in projected]
    fitted = _fit_page(result, projected, page_chars)
    page, remaining = projected[:fitted], projected[fitted:]
    returned = consumed + len(page)
    result.update(
        resources=page,
        returned=len(page),
        has_more=bool(remaining)
        or next_url is not None
        or (total is not None and total > returned),
    )
    next_state = None
    if (remaining or next_url is not None) and cursors is not None:
        next_state = _Cursor(
            root,
            patient_id,
            resource_type,
            count,
            next_url,
            seen_urls,
            returned,
            total,
            tuple(remaining),
            previous.arguments if previous is not None else query.arguments,
            scan_complete=scan_complete,
            scanned_count=scanned_count,
        )
        result["next_cursor"] = secrets.token_urlsafe(32)
        while result["next_cursor"] in cursors:
            result["next_cursor"] = secrets.token_urlsafe(32)

    _check_tool_output(result, output_limit)
    if next_state is not None and cursors is not None:
        cursors[result["next_cursor"]] = next_state
        while len(cursors) > _CURSOR_STORE_LIMIT:
            del cursors[next(iter(cursors))]
    return result


async def _count(
    root: str, resource_type: str, patient_id: str | None, filters: list[tuple[str, str]]
) -> int:
    params = [("_summary", "count"), ("_total", "accurate")]
    if patient_id is not None:
        params.append(
            ("_id", patient_id)
            if resource_type == "Patient"
            else ("patient", f"Patient/{patient_id}")
        )
    params.extend(filters)
    payload, _ = await server.request_json(f"{root}/{resource_type}", params=params)
    _, total, _ = bundle.validated_bundle(payload, resource_type, patient_id, 50, root)
    if total is None:
        raise ValueError("FHIR server did not report a total.")
    return total


_INDEX_DATES = (
    "recordedDate",
    "onsetDateTime",
    "effectiveDateTime",
    "effectivePeriod",
    "authoredOn",
    "period",
    "performedDateTime",
    "performedPeriod",
    "started",
    "date",
    "issued",
)
_INDEX_LABELS = ("code", "medicationCodeableConcept", "type", "description", "title", "category")


def _first_text(value) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("text") or value.get("start") or value.get("display")
    return value if isinstance(value, str) and value else None


def _index_entry(resource: dict) -> dict:
    entry = {"reference": f"{resource['resourceType']}/{resource['id']}"}
    for name, keys in (("date", _INDEX_DATES), ("label", _INDEX_LABELS)):
        found = next((_first_text(resource[k]) for k in keys if _first_text(resource.get(k))), None)
        if found:
            entry[name] = found
    status = _first_text(resource.get("clinicalStatus")) or resource.get("status")
    if isinstance(status, str):
        entry["status"] = status
    return entry


def _index_rows(entries: list[dict]) -> list[str]:
    groups: dict[str, list[dict]] = {}
    for entry in sorted(entries, key=lambda e: e.get("date", ""), reverse=True):
        groups.setdefault((entry.get("label") or "").lower(), []).append(entry)
    rows = []
    for members in groups.values():
        newest = members[0]
        label = newest.get("label") or "(no label)"
        date = newest.get("date", "no date")[:10]
        status = f" ({newest['status']})" if newest.get("status") else ""
        if len(members) == 1:
            rows.append(f"{label} | {date} | {newest['reference']}{status}")
        else:
            oldest = members[-1].get("date", "no date")[:10]
            active_refs = [
                f"{m['reference']} ({m.get('date', 'no date')[:10]})"
                for m in members
                if m is not newest and (m.get("status") or "").lower() == "active"
            ]
            active_part = f"; active {', '.join(active_refs)}" if active_refs else ""
            rows.append(
                f"{label} | {len(members)} records {oldest}..{date} | newest "
                f"{newest['reference']}{status}{active_part}"
            )
    return rows


_CORE_INDEX_TYPES = (
    "DocumentReference",
    "Condition",
    "MedicationRequest",
    "MedicationStatement",
    "AllergyIntolerance",
    "CarePlan",
    "ImagingStudy",
    "DiagnosticReport",
    "Encounter",
)
_LARGE_INDEX_TYPES = ("Observation", "Procedure")
_INDEX_ORDER = (*_CORE_INDEX_TYPES, *_LARGE_INDEX_TYPES)
_PLAIN_DATE_RE = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?")


def _category_text(resource: dict) -> str:
    raw = resource.get("category")
    first = _first_text(raw)
    if first:
        return first
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if isinstance(raw, dict):
        coding = raw.get("coding")
        if isinstance(coding, list) and coding and isinstance(coding[0], dict):
            return coding[0].get("display") or coding[0].get("code") or "uncategorized"
    return "uncategorized"


def _date_in_range(entry_date: str, date_from: str | None, date_to: str | None) -> bool:
    if not entry_date:
        return False
    if date_from is not None and entry_date < date_from:
        return False
    return date_to is None or entry_date <= date_to or entry_date.startswith(date_to)


def _validate_index_date(name: str, value: object) -> str:
    if not isinstance(value, str) or not _PLAIN_DATE_RE.fullmatch(value.strip()):
        raise ValueError(f"list_fhir_records {name} must be YYYY, YYYY-MM, or YYYY-MM-DD.")
    return value.strip()


def _has_records(entry: dict) -> bool:
    if "unique_labels" in entry:
        return (entry.get("total") or 0) > 0 or entry["unique_labels"] > 0
    if entry["total"] is not None:
        return entry["total"] > 0
    return bool(entry.get("labels"))


async def list_fhir_records(args: dict, *, scope_patient_id: str | None = None) -> dict:
    """Tiered or filtered index of a patient's FHIR record: total and newest reference per label."""
    allowed = {"patient_id", "resource_types", "keywords", "date_from", "date_to"}
    if not isinstance(args, dict) or set(args) - allowed or "patient_id" not in args:
        raise ValueError(
            "list_fhir_records accepts patient_id and optional resource_types, keywords, date_from, date_to."
        )
    patient_id = validate_patient_id(args["patient_id"])
    _enforce_scope_patient(patient_id, scope_patient_id)

    raw_types = args.get("resource_types")
    if raw_types is not None:
        if (
            not isinstance(raw_types, list)
            or not raw_types
            or any(not isinstance(t, str) or t not in _INDEX_ORDER for t in raw_types)
        ):
            raise ValueError("list_fhir_records resource_types must be a non-empty list of FHIR types.")
        selected_types = tuple(dict.fromkeys(raw_types))
    else:
        selected_types = _INDEX_ORDER

    raw_keywords = args.get("keywords")
    keywords: tuple[str, ...] = ()
    if raw_keywords is not None:
        if (
            not isinstance(raw_keywords, list)
            or not raw_keywords
            or any(not isinstance(k, str) or not k.strip() for k in raw_keywords)
        ):
            raise ValueError("list_fhir_records keywords must be a non-empty list of strings.")
        keywords = tuple(k.strip().lower() for k in raw_keywords)

    date_from = _validate_index_date("date_from", args["date_from"]) if args.get("date_from") is not None else None
    date_to = _validate_index_date("date_to", args["date_to"]) if args.get("date_to") is not None else None
    filtered_mode = bool(raw_types is not None or keywords or date_from is not None or date_to is not None)

    root = server.root()

    async def one(resource_type: str) -> dict:
        sort = [("_sort", f"-{main_date_parameter(resource_type)}")]
        records, total, complete = await _scan(root, resource_type, patient_id, sort)
        entries = [_index_entry(r) for r in records]
        if date_from is not None or date_to is not None:
            entries = [
                e for e in entries if _date_in_range(e.get("date", "")[:10], date_from, date_to)
            ]
        rows = _index_rows(entries)
        if keywords:
            rows = [row for row in rows if any(kw in row.lower() for kw in keywords)]

        listed: dict[str, object] = {"resource_type": resource_type}
        if not complete:
            listed["note"] = f"Only the {len(records)} newest records are indexed."

        if not filtered_mode and resource_type in _LARGE_INDEX_TYPES:
            categories: dict[str, int] = {}
            for r in records:
                cat = _category_text(r)
                categories[cat] = categories.get(cat, 0) + 1
            listed.update(
                total=total,
                unique_labels=len(rows),
                categories=categories,
                newest_labels=rows[:5],
                hint="Pass resource_types or keywords to list matching labels.",
            )
            return listed

        listed["total"] = len(entries) if (date_from is not None or date_to is not None) else total
        listed["labels"] = rows
        return listed

    indexed = await asyncio.gather(*(one(t) for t in selected_types))
    if filtered_mode:
        non_empty = [t for t in indexed if t.get("labels")]
        empty = [t["resource_type"] for t in indexed if not t.get("labels")]
    else:
        non_empty = [t for t in indexed if _has_records(t)]
        empty = [t["resource_type"] for t in indexed if not _has_records(t)]

    result = {
        "source": "fhir_index",
        "patient_id": patient_id,
        "note": (
            "Index summary only; call query_fhir (by filters._id, text, or date range) to read "
            "full clinical details before answering."
        ),
        "empty_types": empty,
        "types": non_empty,
    }
    _check_tool_output(result)
    return result


async def count_fhir_records(args: dict, *, scope_patient_id: str | None = None) -> dict:
    """Count patient-scoped records concurrently."""
    patient_id, queries = validate_count_args(args)
    _enforce_scope_patient(patient_id, scope_patient_id)
    if patient_id is None and scope_patient_id is not None:
        patient_id = validate_patient_id(scope_patient_id)
    root = server.root()

    async def count_one(resource_type: str, filters: list[tuple[str, str]]) -> tuple[str, int | None, str | None]:
        try:
            return resource_type, await _count(root, resource_type, patient_id, filters), None
        except ValueError as error:
            return resource_type, None, str(error)

    outcomes = await asyncio.gather(*(count_one(rt, flt) for rt, flt in queries.items()))
    counts = {rt: count for rt, count, _ in outcomes}
    errors = {rt: err for rt, _, err in outcomes if err is not None}
    return {
        "source": "fhir",
        "patient_id": patient_id,
        "counts": counts,
        "errors": errors,
        "complete": not errors,
    }


async def read_fhir_resource(args: dict, *, scope_patient_id: str | None = None) -> dict:
    """Read one patient-owned resource and project it before returning."""
    resource_type, patient_id, resource_id, version_id = validate_read_args(args)
    _enforce_scope_patient(patient_id, scope_patient_id)
    root = server.root()
    endpoint = f"{root}/{resource_type}/{resource_id}"
    if version_id is not None:
        endpoint = f"{endpoint}/_history/{version_id}"
    payload, _ = await server.request_json(endpoint, not_found=True)
    if not isinstance(payload, dict):
        raise ValueError("FHIR server returned an invalid resource.")  # noqa: TRY004
    if payload.get("resourceType") == "OperationOutcome":
        raise ValueError("FHIR server returned an OperationOutcome.")
    if payload.get("resourceType") != resource_type:
        raise ValueError("FHIR server returned a resource of the wrong type.")
    if payload.get("id") != resource_id:
        raise ValueError("FHIR server returned a resource with the wrong id.")
    if version_id is not None:
        meta = payload.get("meta")
        if not isinstance(meta, dict) or meta.get("versionId") != version_id:
            raise ValueError("FHIR server returned a different resource version.")
    if resource_type == "Patient":
        if resource_id != patient_id:
            raise ValueError("FHIR server returned a different patient.")
    elif not bundle.patient_reference_matches(
        bundle.read_reference(payload, resource_type), patient_id, root
    ):
        raise ValueError("FHIR server returned a resource with an unresolved or different patient.")
    projected = project_resource(payload)
    source_id = f"fhir:{resource_type}/{resource_id}"
    result = {
        "source": "fhir",
        "source_id": source_id,
        "resource_type": resource_type,
        "patient_id": patient_id,
        "resource": {"source_id": source_id, **projected},
    }
    _check_tool_output(result)
    return result
