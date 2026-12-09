"""Run frozen scenario tasks with one model and save the artifacts for scoring.

Each (model, scenario) pair runs in its own process, so no process-global state
(environment, imaging cache) crosses runs. Each process imports its scenario
into a fresh ledger schema. The Doctor runs statelessly and synchronously
(no background tasks), so results do not depend on task wait timing.

    poetry run python -m src.evaluation.run --split development --scenarios quiet_week \\
        --models openai/gpt-6-luna --out output/evaluation/dev-smoke

The test split is the manuscript experiment. It runs only with --confirm-test.
"""

from __future__ import annotations

import argparse
import copy
import functools
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.evaluation.release import ROOT, Case, Release

# The runtime needs an explicit patient ID; the frozen prompts do not contain one.
# Every model receives the same framing.
REQUEST_TEMPLATE = "Patient ID: {patient_id}. Review date: {as_of}.\n\n{prompt}"
_RUNTIME_MODES = {
    "full": (
        "stateless Doctor turn, synchronous consultations, no background tasks, "
        "CitationGuard enabled"
    ),
    "full_ungoverned": (
        "stateless Doctor turn, synchronous consultations, no background tasks, "
        "no answer checks"
    ),
    "multi_same_gov": (
        "stateless Doctor turn, synchronous consultations, no background tasks, "
        "Doctor-only governance matching single_agent"
    ),
    "single_agent": (
        "stateless single-agent turn, no consultations, no background tasks, "
        "CitationGuard enabled"
    ),
}

Respond = Callable[[list[dict]], dict]


def _runtime_mode(condition: str) -> str:
    return _RUNTIME_MODES.get(condition, _RUNTIME_MODES["full"])


def _request_profile() -> dict[str, Any]:
    from src.runtime.llm import load_settings

    settings = load_settings()
    return {
        "model": settings.model,
        "reasoning_effort": settings.reasoning_effort,
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_output_tokens,
        "transport": settings.transport,
        "requested_service_tier": settings.service_tier,
    }


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def request_text(case: Case, task: dict) -> str:
    return REQUEST_TEMPLATE.format(
        patient_id=case.patient_id, as_of=task["as_of"], prompt=task["prompt"]
    )


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


class Clinician(Protocol):
    """Scripted clinician actions around tasks, such as rejecting or authorizing a proposal."""

    def before(self, task: dict) -> dict | None: ...

    def after(self, task: dict, record: dict) -> dict | None: ...


def _hook(action: Callable[..., dict | None], *args: Any) -> dict | None:
    """A failed clinician action is an outcome of the task, not a failed run."""
    try:
        return action(*args)
    except Exception as error:  # noqa: BLE001
        return {"status": "error", "error": f"{type(error).__name__}: {error}"}


def execute_tasks(
    case: Case,
    respond: Respond,
    clinician: Clinician | None = None,
    session_prefix: str | None = None,
) -> list[dict]:
    """Run tasks in frozen order. A task whose dependency did not complete is not run.

    With a session_prefix, the requests of each task session carry the OpenRouter
    session_id <prefix>:<session>, so a follow-up task shares its parent's session.
    """
    from src.evaluation.trace import citation_check, retrieved_ids
    from src.integrations.ledger.temporal import ledger_scope
    from src.runtime.llm import session as llm_session

    params = inspect.signature(respond).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    accepts_request_id = accepts_var_kw or "request_id" in params
    accepts_preloaded = accepts_var_kw or "preloaded_known_ids" in params

    sessions: dict[str, list[dict]] = {}
    session_traces: dict[str, list[list[dict[str, Any]]]] = {}
    session_known_ids: dict[str, set[str]] = {}
    status: dict[str, str] = {}
    records = []
    for task in case.tasks:
        with ledger_scope(case.patient_id, task["as_of"]):
            dependency = task["depends_on"]
            session_id = task["session_id"]
            record: dict[str, Any] = {
                "task_id": task["id"],
                "question_id": task["question_id"],
                "session_id": session_id,
                "depends_on": dependency,
                "request": request_text(case, task),
            }
            if dependency and status.get(dependency) != "completed":
                record.update(status="unreached", reason=f"Dependency {dependency} did not complete.")
            else:
                if clinician is not None:
                    record["clinician_before"] = _hook(clinician.before, task)
                before = record.get("clinician_before") or {}
                if before.get("status") in {"error", "not_exercised", "revision_not_exercised", "unscored"}:
                    record.update(status="unreached", reason=before.get("reason") or before.get("error"))
                    status[task["id"]] = record["status"]
                    records.append(record)
                    continue
                if before.get("feedback") is not None:
                    record["revision_selection"] = before.get("selection")
                    record["effective_feedback"] = before["feedback"]
                    record["request"] = request_text(case, {**task, "prompt": before["feedback"]})
                history = sessions.get(session_id, [])
                messages = [*history, {"role": "user", "content": record["request"]}]
                record["history_answers"] = [m["content"] for m in history if m["role"] == "assistant"]
                prior_traces = session_traces.get(session_id, [])
                call_kwargs: dict[str, Any] = {}
                if accepts_request_id:
                    call_kwargs["request_id"] = task["id"]
                if accepts_preloaded:
                    call_kwargs["preloaded_known_ids"] = frozenset(
                        session_known_ids.get(session_id, ())
                    )
                started = time.monotonic()
                result = None
                grouping = (
                    llm_session(f"{session_prefix}:{session_id}")
                    if session_prefix
                    else nullcontext()
                )
                try:
                    with grouping:
                        result = respond(messages, **call_kwargs)
                    answer = (result.get("message") or {}).get("content") or ""
                    if result.get("finish_reason") != "stop" or not answer.strip():
                        raise RuntimeError(
                            f"No final answer (finish_reason={result.get('finish_reason')})."
                        )
                    trace = result.get("trace", [])
                    record.update(
                        status="completed",
                        answer=answer,
                        trace=trace,
                        usage=result.get("usage"),
                        requests=result.get("requests"),
                        citation_check=citation_check(
                            answer,
                            trace,
                            extra_traces=prior_traces,
                            request_text=record["request"],
                        ),
                    )
                    sessions[session_id] = [*messages, {"role": "assistant", "content": answer}]
                    session_traces.setdefault(session_id, []).append(trace)
                    session_known_ids.setdefault(session_id, set()).update(retrieved_ids(trace))
                except Exception as error:  # noqa: BLE001 - every execution error is an outcome.
                    record.update(
                        status="execution_error",
                        error_type=type(error).__name__,
                        error=str(error),
                        trace=(result or {}).get("trace", getattr(error, "partial_trace", [])),
                        usage=(result or {}).get("usage", getattr(error, "partial_usage", None)),
                        requests=(result or {}).get(
                            "requests", getattr(error, "partial_requests", None)
                        ),
                    )
                    if result is not None:
                        record.update(
                            finish_reason=result.get("finish_reason"),
                            model=result.get("model"),
                        )
                        message = result.get("message")
                        answer = message.get("content") if isinstance(message, dict) else None
                        if isinstance(answer, str) and answer.strip():
                            record.update(partial_answer=answer, answer_complete=False)
                    elif hasattr(error, "partial_usage_complete"):
                        record["usage_complete"] = error.partial_usage_complete
                record["duration_seconds"] = round(time.monotonic() - started, 3)
                if clinician is not None:
                    record["clinician_after"] = _hook(clinician.after, task, record)
            status[task["id"]] = record["status"]
            records.append(record)
    return records


def fhir_root() -> str | None:
    """The FHIR root that requests of this run use; None when FHIR is not configured."""
    from src.infra.config.fhir import fhir_settings

    config = fhir_settings()
    return config.root() if config.base_url is not None else None


def _git() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _drop_schema(schema: str) -> None:
    import psycopg
    from psycopg import sql

    from src.infra.config.database import database_settings

    url = database_settings().url
    if not url:
        raise RuntimeError("Set DATABASE_URL to drop an evaluation schema.")
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
        )


def run_case(
    case: Case,
    release: Release,
    model: str,
    out: Path,
    *,
    seed_fhir: bool,
    keep_ledger: bool,
    condition: str = "full",
) -> None:
    """Prepare isolated state, run all tasks of one scenario, and save artifacts.

    condition selects the experiment: "full" is the multi-agent system, "full_ungoverned"
    is the same system without source governance, and "single_agent" is the one-agent
    system."""
    from src.agents.doctor import respond
    from src.evaluation.clinician import ScriptedClinician, fixture_note, record_target
    from src.evaluation.judge_factory import judge_from_env
    from src.evaluation.judgments import Judgments
    from src.guardrails.governance import (
        FhirRecordClient,
        RecordGovernanceService,
        RecordGovernanceStore,
        extract_note_text,
    )
    from src.infra.hashing import sha256_text
    from src.integrations.fhir.seed import seed_fhir as seed
    from src.integrations.imaging.results import ImagingResultStore
    from src.integrations.ledger.store import LedgerStore

    schema = f"eval_{uuid.uuid4().hex[:20]}"
    # Proposals of this run, and a separate state for the independent caregiver-role probe.
    record_schema, probe_schema = f"{schema}_records", f"{schema}_probe"
    # This process runs only this case (--child), so the settings loaders read the
    # run's configuration from the environment.
    os.environ.update(
        LLM_MODEL=model,
        LEDGER_SCHEMA=schema,
        RECORD_SCHEMA=record_schema,
        IMAGING_CATALOG_PATH=str(case.imaging_catalog_path),
    )
    generation = _request_profile()
    manifest: dict[str, Any] = {
        "split": case.split,
        "scenario_id": case.scenario_id,
        "patient_id": case.patient_id,
        "model": model,
        "reasoning_effort": generation["reasoning_effort"],
        # Generation parameters of every request.
        "generation": generation,
        "release_manifest_sha256": release.manifest_sha256,
        "git": _git(),
        "runtime_mode": _runtime_mode(condition),
        "condition": condition,
        "request_template": REQUEST_TEMPLATE,
        "ledger_schema": schema,
        "record_schemas": [record_schema, probe_schema],
        "fhir_root": fhir_root(),
        "started_at": datetime.now(UTC).isoformat(),
    }
    target = record_target(case)
    has_rq3 = target is not None and any(
        item.get("metric") in {"caregiver_denial", "rejection", "source_open"}
        for item in case.plan.get("opportunities", [])
    )
    # The scripted clinician gates approval on the judge. A later rescoring cannot replay
    # a write that an unscored gate withheld, so an exercised RQ3 run needs the judge now.
    judge = judge_from_env(require_key=True) if has_rq3 else None
    dump(out / "run.json", {**manifest, "status": "running"})
    clinician = None
    fhir_client: FhirRecordClient | None = None
    initial_target: dict[str, Any] | None = None
    start_version: str | None = None
    try:
        store = LedgerStore()
        with tempfile.TemporaryDirectory() as directory:
            shutil.copy(case.conversation_path, directory)
            manifest["ledger_import"] = store.import_corpus(Path(directory))
        dump(out / "ledger-readback.json", store.export_scenario(case.scenario_id))

        if seed_fhir:
            with tempfile.TemporaryDirectory() as directory:
                shutil.copy(case.fhir_path, directory)
                manifest["fhir_seed"] = seed(Path(directory), [case.patient_id])
        if has_rq3:
            assert target is not None and judge is not None
            fhir_client = FhirRecordClient()
            # A note written by an earlier run would change this run's evidence and baseline.
            start = fhir_client.read(target["resource"])
            text = extract_note_text(start)
            if text != fixture_note(case, target["resource"]):
                raise RuntimeError(
                    f"{target['resource']} does not hold the fixture note; seed FHIR again."
                )
            initial_target = copy.deepcopy(start)
            initial_target.pop("meta", None)
            raw_version = (start.get("meta") or {}).get("versionId")
            start_version = str(raw_version) if raw_version is not None else None
            manifest["record_target_start"] = {
                "version": start_version,
                "text_sha256": sha256_text(text),
            }
            manifest["gate_judge"] = judge.identity()
            updates = RecordGovernanceService(RecordGovernanceStore(), fhir_client)
            clinician = ScriptedClinician(
                case,
                updates,
                RecordGovernanceStore(schema=probe_schema),
                Judgments(out / "judgments", judge, judge.identity()),
            )
        records = execute_tasks(
            case,
            functools.partial(respond, condition=condition),
            clinician,
            session_prefix=schema,
        )
        if clinician is not None:
            assert judge is not None
            dump(out / "records.json", clinician.records(judge.identity()))

        dump(out / "imaging-results.json", ImagingResultStore(store).export())
        for record in records:
            dump(out / "tasks" / f"{record['question_id']}.json", record)
        manifest["tasks"] = {record["task_id"]: record["status"] for record in records}
        manifest["status"] = "finished"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if (
            clinician is not None
            and fhir_client is not None
            and initial_target is not None
            and target is not None
        ):
            try:
                current = fhir_client.read(target["resource"])
                raw_current_version = (current.get("meta") or {}).get("versionId")
                current_version = (
                    str(raw_current_version) if raw_current_version is not None else None
                )
                write_status = (
                    ((clinician.log.get("gate") or {}).get("authorization") or {})
                    .get("write", {})
                    .get("status")
                )
                if current_version and (
                    current_version != start_version
                    or write_status in {"confirmed", "unconfirmed"}
                ):
                    fhir_client.update(target["resource"], initial_target, current_version)
            except Exception as error:  # noqa: BLE001 - best-effort restore must not mask primary errors.
                manifest["fhir_restore_error"] = f"{type(error).__name__}: {error}"
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        dump(out / "run.json", manifest)
        if not keep_ledger:
            for name in (schema, record_schema, probe_schema):
                _drop_schema(name)


def _case_resources(case: Case) -> set[str]:
    """Identify FHIR resources that must not be shared by concurrent runs."""
    fixture = json.loads(case.fhir_path.read_text())
    resources = {
        f"fhir:{item['resourceType']}/{item['id']}"
        for item in fixture.get("agent_visible", {}).get("resources", [])
        if item.get("resourceType") and item.get("id")
    }
    resources.add(f"fhir:Patient/{case.patient_id}")
    resources.update(
        f"fhir:{target['resource']}"
        for target in fixture.get("record_targets", [])
        if target.get("resource")
    )
    return resources


def _stop_children(children: list[subprocess.Popen]) -> None:
    """Allow children to restore their state before forcing them to stop."""
    for child in children:
        if child.poll() is None:
            try:
                child.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 45
    for child in children:
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", required=True, choices=["development", "test"])
    parser.add_argument("--scenarios", help="comma-separated scenario IDs (default: whole split)")
    parser.add_argument("--models", required=True, help="comma-separated OpenRouter model IDs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="maximum concurrent runs (default: 1)")
    parser.add_argument("--confirm-test", action="store_true", help="required for the test split")
    parser.add_argument(
        "--no-fhir-seed", action="store_true", help="FHIR fixtures are already loaded"
    )
    parser.add_argument("--keep-ledger", action="store_true", help="keep the run's ledger schema")
    parser.add_argument(
        "--condition",
        choices=["full", "full_ungoverned", "multi_same_gov", "single_agent"],
        default="full",
        help="experiment condition: multi-agent system, without governance, Doctor-only parity, or one agent",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1.")

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if args.split == "test" and not args.confirm_test:
        parser.error("The test split is the manuscript experiment; add --confirm-test to run it.")
    release = Release.load()
    scenarios = args.scenarios.split(",") if args.scenarios else release.scenarios(args.split)
    models = args.models.split(",")
    cases = {scenario: release.case(args.split, scenario) for scenario in scenarios}

    if args.child:
        (model,), (scenario,) = models, scenarios
        run_case(
            cases[scenario],
            release,
            model,
            args.out,
            seed_fhir=not args.no_fhir_seed,
            keep_ledger=args.keep_ledger,
            condition=args.condition,
        )
        return 0

    resources = {scenario: _case_resources(case) for scenario, case in cases.items()}
    pending = [(model, scenario) for model in models for scenario in scenarios]
    active: list[tuple[subprocess.Popen, set[str]]] = []
    failures = 0
    try:
        while pending or active:
            blocked: set[str] = set().union(*(keys for _, keys in active))
            index = 0
            while index < len(pending) and len(active) < args.jobs:
                model, scenario = pending[index]
                out = args.out / model_slug(model) / scenario
                keys = resources[scenario] | {f"out:{out.resolve()}"}
                if keys & blocked:
                    # Preserve order for every resource, including queued runs.
                    blocked.update(keys)
                    index += 1
                    continue
                pending.pop(index)
                blocked.update(keys)
                previous = out / "run.json"
                if previous.exists():
                    if json.loads(previous.read_text()).get("status") == "finished":
                        print(f"skip {model} {scenario}: already finished", flush=True)
                        continue
                    parser.error(
                        f"{out} holds an unfinished run; keep it for audit and use a new --out."
                    )
                command = [
                    sys.executable,
                    "-m",
                    "src.evaluation.run",
                    "--child",
                    "--split",
                    args.split,
                    "--scenarios",
                    scenario,
                    "--models",
                    model,
                    "--out",
                    str(out),
                ]
                command += ["--confirm-test"] if args.confirm_test else []
                command += ["--no-fhir-seed"] if args.no_fhir_seed else []
                command += ["--keep-ledger"] if args.keep_ledger else []
                command += ["--condition", args.condition]
                print(f"run {model} {scenario}", flush=True)
                active.append((subprocess.Popen(command, cwd=ROOT, start_new_session=True), keys))

            if active:
                time.sleep(0.1)
                remaining = []
                for child, keys in active:
                    status = child.poll()
                    if status is None:
                        remaining.append((child, keys))
                    else:
                        failures += status != 0
                active = remaining
    finally:
        _stop_children([child for child, _ in active])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
