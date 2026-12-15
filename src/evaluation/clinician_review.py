"""Export the clinician review data for the review web app (clinician-review/).

The app shows the test scenarios of the release that the compared runs used: the check-ins, the
authored record, the doctor tasks, the reference units with their priority per task, and the
rationale of each task.
The core scenarios are required, and the reviewer can also rate the others. The software
answers show two final answers per core task, one from `full` and one from `single_agent` (run r1 of the final
cohort), as System A and System B. The exporter removes citation layouts and agent names that
identify a system. The A/B key and the log of the changed lines go to output/clinician_review/, outside
the app.

    poetry run python -m src.evaluation.clinician_review
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import yaml

from src.evaluation import judge as J
from src.evaluation.release import _dropped

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "scenarios/cases"
APP_DATA = ROOT / "clinician-review/public/review-data.json"
# One file per case with its whole health record, for the record viewer. The app loads it on demand.
APP_RECORDS = ROOT / "clinician-review/public/fhir"
KEY = ROOT / "output/clinician_review/blind-key.json"
MASKING_LOG = ROOT / "output/clinician_review/masking-log.json"

# The review settings: core cases with their theme, the software answer tasks, and the compared runs.
CORE = {
    "pill_organizer_error": "Medication adherence",
    "slow_pulse_dizziness": "Falls (collapse with a possible blackout)",
    "progression_review": "Cognitive change",
    "post_discharge_meds": "Temporal uncertainty",
}
OUTPUT_TASKS = {
    "pill_organizer_error": ["C1", "T1", "C4"],
    "slow_pulse_dizziness": ["C1", "T1", "C4"],
    "progression_review": ["C1", "S2", "C4"],
    "post_discharge_meds": ["C1", "T1", "F1"],
}
# The names of the imaging analysis measurements, as the drawer of a cited analysis shows them.
MEASUREMENT_LABELS = {
    "hippocampus_left_ml": "Left hippocampal volume",
    "hippocampus_right_ml": "Right hippocampal volume",
}
SYSTEMS = {
    "full": ROOT / "output/evaluation/test-v19/full-r1/openai-gpt-6-luna",
    "single_agent": ROOT / "output/evaluation/test-v19/single-sr-r1/openai-gpt-6-luna",
}
BLIND_SALT = "clinician-review-v1"
PRIORITY_RULE = (
    "An essential unit is a fact the clinician needs to act on for that task. A supporting "
    "unit is context. Each unit has a default priority, and a task can set its own priority "
    "for a unit: a unit can be essential for one task and supporting for another."
)
# The check-in transcripts show the Care agent to both systems, so only the names of the
# record, imaging, and orchestrating agents identify a system.
SYSTEM_NAMES = re.compile(r"\b(?:the\s+)?(?:EHR|Radiologist|Radiology|Doctor)[ -]?Agent\b|\bEHR(?:\s+record)?\b", re.I)
# The hyphens and zero-width characters that a model can write inside a source ID. The en and em
# dashes of the prose stay, so "2026-12-11—not the scan date" does not become "2026-12-11-not".
ID_HYPHENS = str.maketrans(
    {"‐": "-", "‑": "-", "‒": "-", "−": "-", "​": None, "‌": None, "‍": None, "﻿": None}
)


def _run_release() -> Path:
    """The release that the compared runs used. Their answers cite its sources, so the app shows it."""
    used = {
        json.loads((path / scenario_id / "run.json").read_text())["release_manifest_sha256"]
        for path in SYSTEMS.values()
        for scenario_id in OUTPUT_TASKS
    }
    releases = [
        manifest.parent
        for manifest in (ROOT / "eval/reference_units/releases").glob("*/manifest.json")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() in used
    ]
    if len(used) != 1 or len(releases) != 1:
        raise SystemExit(f"The compared runs do not use one release on disk: {sorted(used)}")
    return releases[0]


RELEASE = _run_release()


def _fhir_key(source_id: str) -> str:
    """fhir:Type/p206-med-x -> Type/med-x, the authored record key."""
    kind, _, rest = source_id.removeprefix("fhir:").partition("/")
    return f"{kind}/{rest.split('-', 1)[1] if re.match(r'p\d+-', rest) else rest}"


def _fhir_entry(source_id: str, text: str) -> dict:
    """A readable record entry for a FHIR resource that the case file does not list: one
    that the builder derives from the baseline or the imaging, or a background entry."""
    r = json.loads(text)
    title = (
        r.get("code", {}).get("text")
        or r.get("medicationCodeableConcept", {}).get("text")
        or r.get("description")
        or (r.get("type") or [{}])[0].get("text")
    )
    value = r.get("valueQuantity")
    entry = {
        "key": _fhir_key(source_id),
        "type": r["resourceType"],
        "id": r["id"],
        "title": title or r["resourceType"],
        "value": value and f"{value.get('value')} {value.get('unit', '')}".strip(),
        "dosage": (r.get("dosageInstruction") or [{}])[0].get("text"),
        "status": r.get("status") or r.get("clinicalStatus", {}).get("text"),
        "date": next(
            (str(r[k])[:10] for k in ("effectiveDateTime", "started", "onsetDateTime", "recordedDate", "authoredOn", "date") if r.get(k)),
            (r.get("period") or {}).get("start"),
        ),
        "origin": "Background history (synthetic)" if "-bg-" in r["id"] else "Built from the scenario baseline",
    }
    return {k: str(v) for k, v in entry.items() if v}


def _first(value: list | dict | None) -> dict:
    """The first item of a FHIR list, or the value itself when it is not a list."""
    if isinstance(value, list):
        return value[0] if value else {}
    return value or {}


def _record_row(source_id: str, text: str, scenario: bool) -> dict:
    """One FHIR resource as a row of the record viewer, with the field names of the record entries."""
    r = json.loads(text)
    value = r.get("valueQuantity") or {}
    document = _first(r.get("content")).get("attachment", {}).get("data")
    row = {
        "key": _fhir_key(source_id),
        "type": r["resourceType"],
        "title": (
            r.get("code", {}).get("text")
            or r.get("medicationCodeableConcept", {}).get("text")
            or _first(r.get("type")).get("text")
            or r.get("description")
        ),
        "date": next(
            (str(r[k])[:10] for k in ("effectiveDateTime", "performedDateTime", "started", "onsetDateTime", "authoredOn", "date", "recordedDate") if r.get(k)),
            (r.get("period") or {}).get("start"),
        ),
        "end": (r.get("period") or {}).get("end"),
        "status": r.get("clinicalStatus", {}).get("text") or r.get("status"),
        "category": _first(r.get("category")).get("text"),
        "value": (
            value and f"{value.get('value')} {value.get('unit', '')}".strip()
            or r.get("valueString")
            or r.get("valueCodeableConcept", {}).get("text")
        ),
        "quantity": value.get("value"),
        "unit": value.get("unit"),
        "dosage": _first(r.get("dosageInstruction")).get("text"),
        "reason": _first(r.get("reasonCode")).get("text") or r.get("statusReason", {}).get("text"),
        "setting": r.get("class", {}).get("display"),
        "modality": _first(r.get("modality")).get("code"),
        "author": _first(r.get("author")).get("display"),
        "note": " ".join(n["text"] for n in r.get("note") or []),
        "text": document and base64.b64decode(document).decode(),
        "scenario": scenario,
    }
    if row["end"] == row["date"]:
        row["end"] = None
    return {k: v for k, v in row.items() if v not in (None, "", False)}


def _days(reference: dict, case: dict) -> list[dict]:
    names = {"patient": case["patient"]["name"], "caregiver": case["caregiver"]["name"]}
    days: dict[int, dict] = {}
    for source in reference["sources"]:
        if not source["id"].startswith("raw-check-in:"):
            continue
        _, scenario, day, reporter = source["id"].split(":")
        number = int(day.removeprefix("day-"))
        lines = source["text"].splitlines()
        # scenarios/build.py writes (Care agent question, reporter answer) pairs.
        messages = [
            {
                "id": f"imported:{scenario}:{day}:{reporter}:seq-{k}",
                "speaker": "Care agent" if k % 2 else names[reporter],
                "text": text,
            }
            for k, text in enumerate(lines, start=1)
        ]
        entry = days.setdefault(number, {"day": number, "date": source["reported_at"], "sessions": []})
        entry["sessions"].append(
            {"source_id": source["id"], "reporter": reporter, "name": names[reporter], "messages": messages}
        )
    for entry in days.values():
        entry["sessions"].sort(key=lambda s: s["reporter"] != "patient")
    return [days[n] for n in sorted(days)]


def _anchor_label(source_id: str, case: dict, record: dict) -> str:
    """A short name of a source: "Lorna, check-in day 6" or the title of a record entry."""
    if source_id.startswith("raw-check-in:"):
        _, _, day, reporter = source_id.split(":")
        return f"{case[reporter]['name']}, check-in {day.replace('-', ' ')}"
    if source_id.startswith("fhir:"):
        item = record.get(_fhir_key(source_id))
        title = item and (item.get("title") or item.get("code") or item.get("medication") or item.get("type"))
        return title or _fhir_key(source_id)
    if source_id.startswith("imaging"):
        return "Imaging catalog"
    return source_id


def _units(reference: dict, plan: dict, case: dict, record: dict) -> list[dict]:
    per_unit: dict[str, list] = {}
    for row in reference["requirements"]:
        if row["required"] and row["stage"] == "source_to_final":
            per_unit.setdefault(row["unit_id"], []).append(row)
    units = []
    for unit in reference["units"]:
        rows = per_unit.get(unit["id"], [])
        if not rows:  # a unit that only the left-out tasks use
            continue
        units.append(
            {
                "id": unit["id"].split(":", 1)[1],
                "content": unit["content"],
                "reporter": unit["reporter"],
                "event_time": unit["event_time"],
                "reported_at": unit["reported_at"],
                "uncertainty": unit["uncertainty"],
                "must_state": unit["must_state"],
                "essential_limit": unit["essential_limit"],
                "priority": unit["priority"],
                "anchors": [
                    {**anchor, "label": _anchor_label(anchor["source_id"], case, record)}
                    for anchor in unit["anchors"]
                ],
                "tasks": [_task_use(row, unit) for row in rows],
            }
        )
    return units


def _task_use(row: dict, unit: dict) -> dict:
    """The priority of a unit for one task, and the key points and limit that the task sets for itself."""
    use = {"task": row["task_id"].split(":")[1], "priority": row.get("priority", unit["priority"])}
    if row.get("must_state") and row["must_state"] != unit["must_state"]:
        use["must_state"] = row["must_state"]
    if "essential_limit" in row and row["essential_limit"] != unit["essential_limit"]:
        use["essential_limit"] = row["essential_limit"]
    return use


def _tasks(plan: dict, units: list[dict]) -> list[dict]:
    by_task: dict[str, list] = {}
    for unit in units:
        for use in unit["tasks"]:
            by_task.setdefault(use["task"], []).append({"unit": unit["id"], **{k: v for k, v in use.items() if k != "task"}})
    return [
        {
            "id": task["question_id"],
            "kind": task["kind"],
            "as_of": task["as_of"],
            "prompt": task["prompt"],
            "depends_on": task["depends_on"] and task["depends_on"].split(":")[1],
            # Why the task needs its essential facts. Some tasks do not have one yet.
            "rationale": task.get("clinical_criteria", {}).get("rationale", ""),
            "units": by_task.get(task["question_id"], []),
        }
        for task in plan["tasks"]
    ]


def export_case(scenario_id: str) -> dict:
    case = yaml.safe_load((CASES / f"{scenario_id}.yaml").read_text())
    reference = json.loads((RELEASE / "test" / f"{scenario_id}.reference.json").read_text())
    plan = json.loads((RELEASE / "test" / f"{scenario_id}.plan.json").read_text())
    # The experiment leaves out the note-update tasks (release.DROPPED_TASKS); so does the review.
    plan["tasks"] = [t for t in plan["tasks"] if not _dropped(t["id"])]
    reference["requirements"] = [r for r in reference["requirements"] if not _dropped(r["task_id"])]
    record = {f"{item['type']}/{item['id']}": item for item in case["record"]}
    anchored = {a["source_id"] for unit in reference["units"] for a in unit["anchors"]}
    for source in reference["sources"]:
        sid = source["id"]
        if sid.startswith("fhir:") and not sid.startswith("fhir:Patient/") and _fhir_key(sid) not in record:
            if "-bg-" not in sid or sid in anchored:
                record[_fhir_key(sid)] = _fhir_entry(sid, source["text"])
    units = _units(reference, plan, case, record)
    # The whole record for the viewer. The entries of the record tab are the scenario's own entries.
    rows = [
        _record_row(s["id"], s["text"], _fhir_key(s["id"]) in record)
        for s in reference["sources"]
        if s["id"].startswith("fhir:") and not s["id"].startswith("fhir:Patient/")
    ]
    return {
        "id": scenario_id,
        "core": scenario_id in CORE,
        "theme": CORE.get(scenario_id, ""),
        "title": case["title"],
        "summary": case["summary"],
        "start_date": str(case["start_date"]),
        "patient": {k: case["patient"][k] for k in ("name", "gender", "birth_year", "persona")},
        "caregiver": case["caregiver"],
        "baseline": {k: str(v) for k, v in case["baseline"].items()},
        "record": [{"key": key, **{k: str(v) for k, v in item.items()}} for key, item in record.items()],
        "fhir": {s["id"]: s["text"] for s in reference["sources"] if s["id"].startswith("fhir:")},
        "imaging": [{k: str(v) for k, v in s.items() if k != "source_series"} for s in case.get("imaging") or []],
        "days": _days(reference, case),
        "units": units,
        "tasks": _tasks(plan, units),
        "health_record": sorted(rows, key=lambda row: row.get("date", ""), reverse=True),
    }


SHORT_SEQ = re.compile(r"`(imported:[^`]+?:)seq-\d+`|`:?(seq-\d+)`")


def _expand_short_cites(line: str) -> str:
    """Some answers shorten the next messages of one check-in session to `seq-4` or `:seq-4`.

    Each short ID gets the session of the full ID before it.
    """
    session = ""

    def expand(match: re.Match) -> str:
        nonlocal session
        if match.group(1):
            session = match.group(1)
            return match.group()
        return f"`{session}{match.group(2)}`" if session else match.group()

    return SHORT_SEQ.sub(expand, line)


def _clean_line(line: str) -> tuple[str, list[str], str]:
    """The line without citation tokens, wrappers, or agent names, and the IDs it cites."""
    cites: list[str] = []

    def take(match: re.Match) -> str:
        cites.append(match.group().strip("[]().,;:`"))
        return "\x00"

    def drop_group(match: re.Match) -> str:
        """A bracket group of only citations, separators, and labels such as "Kenneth:" goes."""
        inner = match.group(1)
        rest = re.sub(r"[^\x00:,;]{0,60}:", "", inner)
        return "" if "\x00" in inner and not re.sub(r"[\x00\s,;.`]", "", rest) else match.group()

    text = J._STATEMENT_CITATION.sub(take, _expand_short_cites(line.translate(ID_HYPHENS)))
    text = text.replace("`\x00`", "\x00")
    text = re.sub(r"\s*[\(\[【]([^()\[\]【】]*)[\)\]】]", drop_group, text)
    text = re.sub(r"[\[【]\s*[\]】]", "", text)
    text = re.sub(r"\s*\x00(?:[\s,;]*\x00)*[\s,;]*", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text).rstrip(" ,;")
    unmasked = text
    text = SYSTEM_NAMES.sub(lambda m: "the system" if "agent" in m.group().lower() else "record", text)
    text = re.sub(r"(^|[.!?]\s+|\*\*|- )(the system|record)\b", lambda m: m.group(1) + m.group(2).capitalize(), text)
    return text, list(dict.fromkeys(c for c in cites if c)), unmasked


def _answer(path: Path, log: list[dict], where: dict) -> list[dict]:
    answer = json.loads(path.read_text())["answer"]
    lines = []
    for raw in answer.splitlines():
        text, cites, unmasked = _clean_line(raw)
        if text != unmasked:
            log.append({**where, "before": unmasked, "shown": text})
        if text.strip() or not cites:
            lines.append({"text": text, "cites": cites})
        elif lines:
            lines[-1]["cites"] = list(dict.fromkeys(lines[-1]["cites"] + cites))
    return lines


def _imaging_analysis(run: Path, result_id: str) -> dict:
    """The cited imaging analysis.

    The result ID and the run time differ per system, so they go.
    """
    entry = next(r for r in json.loads((run / "imaging-results.json").read_text()) if r["result_id"] == result_id)
    result = entry["result"]
    return {
        "study_id": result["study_id"],
        "method": result["method"],
        "measurements": {
            MEASUREMENT_LABELS[name]: f"{m['value']} {m['unit']}" for name, m in result["measurements"].items()
        },
        "confidence": f"{result['confidence']:.3f}",
        "data": {"synthetic_fixture": "Synthetic test data"}[result["data_context"]],
        "date": entry["analyzed_at"][:10],
        "limitations": result["limitations"],
    }


def export_outputs(cases: dict[str, dict]) -> tuple[list[dict], dict, list[dict]]:
    items, key, log = [], {}, []
    for scenario_id, task_ids in OUTPUT_TASKS.items():
        tasks = {task["id"]: task for task in cases[scenario_id]["tasks"]}
        for task_id in task_ids:
            order = list(SYSTEMS)
            digest = hashlib.sha256(f"{BLIND_SALT}:{scenario_id}:{task_id}".encode()).digest()
            if digest[0] % 2:
                order.reverse()
            answers = [
                {
                    "label": label,
                    "lines": _answer(
                        SYSTEMS[system] / scenario_id / "tasks" / f"{task_id}.json",
                        log,
                        {"case": scenario_id, "task": task_id, "label": label, "system": system},
                    ),
                }
                for label, system in zip("AB", order, strict=True)
            ]
            key[f"{scenario_id}:{task_id}"] = dict(zip("AB", order, strict=True))
            case = cases[scenario_id]
            known = {item["key"] for item in case["record"]}
            for system, answer in zip(order, answers, strict=True):
                for line in answer["lines"]:
                    for cite in line["cites"]:
                        sid = cite.removeprefix("obs:")
                        if sid in case["fhir"] and _fhir_key(sid) not in known:
                            case["record"].append(_fhir_entry(sid, case["fhir"][sid]))
                            known.add(_fhir_key(sid))
                        if sid.startswith("imaging-result:"):
                            analysis = _imaging_analysis(SYSTEMS[system] / scenario_id, sid)
                            # Both systems run the same pipeline on the same study, so a case has one analysis.
                            if case.setdefault("imaging_analysis", analysis) != analysis:
                                raise ValueError(f"{scenario_id}: the imaging analyses of the systems differ")
            task = tasks[task_id]
            items.append(
                {"case": scenario_id, "task": task_id, "kind": task["kind"], "as_of": task["as_of"],
                 "prompt": task["prompt"], "answers": answers}
            )
    return items, key, log


def main() -> int:
    ids = sorted(p.name.removesuffix(".plan.json") for p in (RELEASE / "test").glob("*.plan.json"))
    ids.sort(key=lambda i: (i not in CORE, list(CORE).index(i) if i in CORE else 0, i))
    cases = {scenario_id: export_case(scenario_id) for scenario_id in ids}
    outputs, key, log = export_outputs(cases)
    APP_RECORDS.mkdir(parents=True, exist_ok=True)
    for case in cases.values():
        del case["fhir"]
        rows = case.pop("health_record")
        (APP_RECORDS / f"{case['id']}.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    data = {
        "release": RELEASE.name,
        "priority_rule": PRIORITY_RULE,
        "cases": list(cases.values()),
        "outputs": outputs,
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    data["version"] = hashlib.sha256(text.encode()).hexdigest()[:12]
    APP_DATA.parent.mkdir(parents=True, exist_ok=True)
    APP_DATA.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {APP_DATA.relative_to(ROOT)} ({RELEASE.name}, {len(cases)} cases, {len(outputs)} output tasks)")
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"version": data["version"], "systems": key}, indent=1))
    MASKING_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"wrote {KEY.relative_to(ROOT)} and {MASKING_LOG.name} ({len(log)} changed lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
