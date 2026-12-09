"""Ledger check-in query, read, and count operations."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.integrations.ledger.store import LedgerStore
from src.integrations.ledger.values import recorded_weekday


class ScopeFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)
    speaker: Literal["patient", "caregiver", "care_agent"] | None = None
    date_from: str | None = None
    date_to: str | None = None
    as_of: str | None = None


class Filters(ScopeFilters):
    text: str | None = Field(default=None, min_length=1, max_length=500)


class Page(Filters):
    session_ids: list[Annotated[str, Field(min_length=1, max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=20
    )
    limit: int = Field(default=200, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class Read(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    message_id: str = Field(min_length=1, max_length=256)
    as_of: str | None = None
    content_offset: int = Field(default=0, ge=0)


def parse_ledger_args(model: type[BaseModel], args: dict[str, Any]) -> dict[str, Any]:
    nulls = sorted(key for key, value in args.items() if value is None)
    if nulls:
        raise ValueError(
            f"null is not a value for: {', '.join(nulls)}. Omit fields you do not use."
        )
    try:
        return model.model_validate(args).model_dump(exclude_none=True)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
        raise ValueError(f"Invalid check-in tool arguments: {fields}.") from None


def published_schema(model: type[BaseModel], *, require_patient_id: bool) -> dict[str, Any]:
    schema = model.model_json_schema()
    for name, spec in schema["properties"].items():
        if "anyOf" in spec:
            (kept,) = [option for option in spec["anyOf"] if option.get("type") != "null"]
            schema["properties"][name] = {**kept, "title": spec["title"]}
    if require_patient_id:
        schema.setdefault("required", []).append("patient_id")
        schema["properties"]["patient_id"] = {"type": "string", "minLength": 1}
    return schema


def project_message(message: dict, *, size: int = 600, offset: int = 0) -> dict:
    keys = (
        "message_id",
        "patient_id",
        "session_id",
        "speaker",
        "participant_id",
        "audience",
        "recorded_at",
        "reporting_precision",
        "sequence",
    )
    result = {key: message[key] for key in keys if key in message}
    if "recorded_at" in result:
        result["recorded_weekday"] = recorded_weekday(result["recorded_at"])
    raw = message.get("content", "")
    if offset > len(raw):
        raise ValueError("content_offset exceeds the source message length.")
    end = min(len(raw), offset + size)
    result["content"] = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw[offset:end])
    result["content_offset"] = offset
    source_truncated = bool(message.get("content_truncated") or message.get("truncated"))
    result["next_content_offset"] = end if end < len(raw) or source_truncated else None
    result["content_truncated"] = offset > 0 or end < len(raw) or source_truncated
    return result


_CHECK_IN = ("session_id", "audience", "recorded_at", "recorded_weekday", "reporting_precision")
_HIDDEN = ("patient_id", "participant_id", "sequence")
_OFFSETS = ("content_offset", "next_content_offset", "content_truncated")
_CHECK_IN_MESSAGES = 200


def group_by_check_in(messages: list[dict]) -> list[dict]:
    check_ins: dict[str, dict] = {}
    for message in messages:
        check_in = check_ins.setdefault(
            message.get("session_id"),
            {k: message[k] for k in _CHECK_IN if k in message} | {"messages": []},
        )
        hidden = set(_CHECK_IN) | set(_HIDDEN)
        if not message.get("content_truncated"):
            hidden |= set(_OFFSETS)
        check_in["messages"].append({k: v for k, v in message.items() if k not in hidden})
    return list(check_ins.values())


def execute_ledger_operation(
    operation: str,
    args: dict[str, Any],
    *,
    store: LedgerStore | None = None,
    patient_id: str | None = None,
    audience: str = "doctor",
    participant_id: str | None = None,
) -> dict[str, Any]:
    """Execute one validated ledger operation within the caller's server-owned scope."""
    if audience not in {"doctor", "patient", "caregiver"}:
        raise ValueError("Invalid ledger audience.")
    if audience != "doctor" and (not patient_id or not participant_id):
        raise ValueError("Direct Care chat requires a bound patient and participant.")

    model = {
        "count": Filters,
        "query": Page,
        "read": Read,
    }[operation]
    parameters = parse_ledger_args(model, args)
    requested = parameters.pop("patient_id", None)
    if patient_id and requested and requested != patient_id:
        raise ValueError("The requested patient is outside this conversation.")
    selected = patient_id or requested
    if not selected or not selected.strip():
        raise ValueError("Supply the patient's explicit patient_id to query stored check-ins.")
    access = {"audience": audience, "participant_id": participant_id}

    if store is None:
        try:
            store = LedgerStore()
        except RuntimeError as exc:
            raise ValueError(
                "The check-in store is not configured; this is not an empty record."
            ) from exc

    if operation == "count":
        result = store.counts(selected, **access, **parameters)
        return {
            "source": "stored_check_ins",
            "patient_id": selected,
            **result,
            "unit": "messages_and_sessions_not_clinical_events",
        }

    if operation == "read":
        message_id = parameters.pop("message_id")
        offset = parameters.pop("content_offset", 0)
        row = store.read_message(selected, message_id, **access, **parameters)
        if row is None:
            raise ValueError("Source message not found within the permitted scope.")
        return {
            "source": "stored_check_ins",
            "patient_id": selected,
            "message": project_message(row, size=4000, offset=offset),
        }

    session_ids = parameters.pop("session_ids", None)
    if session_ids is not None:
        if "session_id" in parameters:
            raise ValueError("Use session_id or session_ids, not both.")
        parameters.update(limit=_CHECK_IN_MESSAGES, offset=0)
        rows = [
            row
            for sid in dict.fromkeys(session_ids)
            for row in store.query_messages(selected, **access, **parameters, session_id=sid)[
                "messages"
            ]
        ]
        result: dict[str, Any] = {
            "messages": rows,
            "total": len(rows),
            "has_more": False,
            "next_offset": None,
        }
    else:
        if "session_id" in parameters:
            parameters.setdefault("limit", _CHECK_IN_MESSAGES)
            parameters.setdefault("offset", 0)
        result = store.query_messages(selected, **access, **parameters)

    check_ins = group_by_check_in(
        [project_message(row, size=2000) for row in result.pop("messages")]
    )
    result.pop("model", None)
    return {
        "source": "stored_check_ins",
        "patient_id": selected,
        "check_ins": check_ins,
        **result,
    }
