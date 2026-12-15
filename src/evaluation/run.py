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
import asyncio
import concurrent.futures
import copy
import fcntl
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
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
_IMAGING_PROMPT_RE = re.compile(r"\b(?:mri|scans?|imaging|pet|dti)\b", re.IGNORECASE)
_IMAGING_LOCK_PATH = Path(tempfile.gettempdir()) / "medical-agent-imaging.lock"
IMAGING_SEED_CACHE_PATH = ROOT / "data" / "imaging_seed_cache.json"


def _reuse_study_ids(case: Case) -> list[str]:
    """Return sorted unique study IDs required for imaging_reuse opportunities."""
    return sorted(
        {
            study_id
            for opp in case.opportunities("imaging_reuse")
            for study_id in re.findall(r"CASE-[A-Z0-9-]+", opp.get("reason", ""))
        }
    )


def _load_or_generate_imaging_projection(case: Case, study_id: str) -> dict[str, Any]:
    """Return a cached imaging projection for study_id, or analyze and cache it once."""
    from src.integrations.imaging import catalog, gateway
    from src.integrations.imaging.projection import project

    with _imaging_lock():
        cache: dict[str, Any] = {}
        if IMAGING_SEED_CACHE_PATH.exists():
            cache = json.loads(IMAGING_SEED_CACHE_PATH.read_text(encoding="utf-8"))
        if study_id in cache:
            return copy.deepcopy(cache[study_id])

        studies = catalog.load(case.imaging_catalog_path)
        study = studies.studies[study_id]
        observation = project(asyncio.run(gateway.analyze(study)), study, studies.data_context)
        cache[study_id] = observation
        IMAGING_SEED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = IMAGING_SEED_CACHE_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, IMAGING_SEED_CACHE_PATH)
        return copy.deepcopy(observation)


def _seed_imaging_reuse(case: Case, imaging_store: Any) -> list[dict[str, Any]]:
    """Pre-seed stored imaging results for imaging_reuse scenarios."""
    study_ids = _reuse_study_ids(case)
    if not study_ids:
        return []
    seed_as_of = min((t["as_of"] for t in case.tasks if t.get("as_of")), default=None)
    seeded: list[dict[str, Any]] = []
    for study_id in study_ids:
        observation = _load_or_generate_imaging_projection(case, study_id)
        stored = imaging_store.append(observation, analyzed_at=seed_as_of)
        seeded.append(
            {
                "result_id": stored["result_id"],
                "study_id": study_id,
                "patient_id": stored["patient_id"],
                "modality": stored["modality"],
            }
        )
    return seeded


@contextmanager
def _imaging_lock():
    """Serialize imaging model tasks across all worker pools and scenario processes."""
    with _IMAGING_LOCK_PATH.open("a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _is_imaging_task(task: dict[str, Any]) -> bool:
    """Return True if a task requires serialized imaging execution for cache reuse."""
    return bool(task.get("imaging_check") or _IMAGING_PROMPT_RE.search(task.get("prompt") or ""))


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


def _execute_one_task(
    case: Case,
    task: dict[str, Any],
    respond: Respond,
    history: list[dict],
    prior_traces: list[list[dict[str, Any]]],
    preloaded_known_ids: frozenset[str],
    session_prefix: str | None,
    *,
    request_id: str | None,
    accepts_request_id: bool,
    accepts_preloaded: bool,
    use_imaging_lock: bool = False,
) -> tuple[dict[str, Any], list[dict] | None, list[dict[str, Any]] | None]:
    """Run one task inside its scoped ledger/session context and return its record."""
    from src.evaluation.trace import citation_check
    from src.integrations.ledger.temporal import ledger_scope
    from src.runtime.llm import session as llm_session

    session_id = task["session_id"]
    record: dict[str, Any] = {
        "task_id": task["id"],
        "question_id": task["question_id"],
        "session_id": session_id,
        "depends_on": task["depends_on"],
        "request": request_text(case, task),
    }
    messages = [*history, {"role": "user", "content": record["request"]}]
    record["history_answers"] = [m["content"] for m in history if m["role"] == "assistant"]
    call_kwargs: dict[str, Any] = {}
    if accepts_request_id and request_id is not None:
        call_kwargs["request_id"] = request_id
    if accepts_preloaded:
        call_kwargs["preloaded_known_ids"] = preloaded_known_ids

    started = time.monotonic()
    result = None
    next_history = None
    trace_out: list[dict[str, Any]] | None = None
    grouping = llm_session(f"{session_prefix}:{session_id}") if session_prefix else nullcontext()
    img_guard = _imaging_lock() if use_imaging_lock else nullcontext()
    with img_guard, ledger_scope(case.patient_id, task["as_of"]):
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
            next_history = [*messages, {"role": "assistant", "content": answer}]
            trace_out = trace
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
                record.update(finish_reason=result.get("finish_reason"), model=result.get("model"))
                message = result.get("message")
                answer = message.get("content") if isinstance(message, dict) else None
                if isinstance(answer, str) and answer.strip():
                    record.update(partial_answer=answer, answer_complete=False)
            elif hasattr(error, "partial_usage_complete"):
                record["usage_complete"] = error.partial_usage_complete
        record["duration_seconds"] = round(time.monotonic() - started, 3)
    return record, next_history, trace_out


def execute_tasks(
    case: Case,
    respond: Respond,
    session_prefix: str | None = None,
    *,
    task_jobs: int = 1,
    task_retries: int = 2,
    on_task_done: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict]:
    """Run tasks in frozen or DAG-concurrent order. Blocked dependents are not run.

    With a session_prefix, the requests of each task session carry the OpenRouter
    session_id <prefix>:<session>, so a follow-up task shares its parent's session.
    """
    from src.evaluation.trace import retrieved_ids

    params = inspect.signature(respond).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    accepts_request_id = accepts_var_kw or "request_id" in params
    accepts_preloaded = accepts_var_kw or "preloaded_known_ids" in params

    sessions: dict[str, list[dict]] = {}
    session_traces: dict[str, list[list[dict[str, Any]]]] = {}
    session_known_ids: dict[str, set[str]] = {}
    status: dict[str, str] = {}
    records_by_idx: dict[int, dict[str, Any]] = {}

    def _record_result(
        idx: int,
        task: dict[str, Any],
        record: dict[str, Any],
        next_history: list[dict] | None,
        trace: list[dict[str, Any]] | None,
    ) -> None:
        session_id = task["session_id"]
        if next_history is not None and trace is not None:
            sessions[session_id] = next_history
            session_traces.setdefault(session_id, []).append(trace)
            session_known_ids.setdefault(session_id, set()).update(retrieved_ids(trace))
        status[task["id"]] = record["status"]
        records_by_idx[idx] = record
        if on_task_done is not None:
            on_task_done(record)

    if task_jobs <= 1:
        for idx, task in enumerate(case.tasks):
            dependency = task["depends_on"]
            session_id = task["session_id"]
            if dependency and status.get(dependency) != "completed":
                record = {
                    "task_id": task["id"],
                    "question_id": task["question_id"],
                    "session_id": session_id,
                    "depends_on": dependency,
                    "request": request_text(case, task),
                    "status": "unreached",
                    "reason": f"Dependency {dependency} did not complete.",
                }
                _record_result(idx, task, record, None, None)
                continue
            use_lock = _is_imaging_task(task)
            for attempt in range(task_retries + 1):
                if attempt > 0:
                    time.sleep(3.0 * attempt)
                record, next_history, trace = _execute_one_task(
                    case,
                    task,
                    respond,
                    list(sessions.get(session_id, [])),
                    list(session_traces.get(session_id, [])),
                    frozenset(session_known_ids.get(session_id, ())),
                    session_prefix,
                    request_id=task["id"],
                    accepts_request_id=accepts_request_id,
                    accepts_preloaded=accepts_preloaded,
                    use_imaging_lock=use_lock,
                )
                if record["status"] != "execution_error":
                    break
            _record_result(idx, task, record, next_history, trace)
        return [records_by_idx[i] for i in range(len(case.tasks))]

    pending = list(enumerate(case.tasks))
    imaging_order = [idx for idx, task in pending if _is_imaging_task(task)]
    imaging_set = set(imaging_order)
    active_sessions: set[str] = set()
    attempts: dict[str, int] = {}
    retry_after: dict[str, float] = {}
    imaging_running = False
    running: dict[concurrent.futures.Future, tuple[int, dict[str, Any]]] = {}

    def _next_imaging_idx() -> int | None:
        return next(
            (idx for idx in imaging_order if case.tasks[idx]["id"] not in status),
            None,
        )

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=task_jobs) as pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as imaging_pool,
    ):
        while pending or running:
            progressed = True
            while progressed:
                progressed = False
                now = time.monotonic()
                next_pending: list[tuple[int, dict[str, Any]]] = []
                next_img = _next_imaging_idx()
                regular_active = sum(1 for i, _ in running.values() if i not in imaging_set)
                for idx, task in pending:
                    dependency = task["depends_on"]
                    session_id = task["session_id"]
                    tid = task["id"]
                    is_img = idx in imaging_set
                    if dependency and dependency in status and status[dependency] != "completed":
                        record = {
                            "task_id": tid,
                            "question_id": task["question_id"],
                            "session_id": session_id,
                            "depends_on": dependency,
                            "request": request_text(case, task),
                            "status": "unreached",
                            "reason": f"Dependency {dependency} did not complete.",
                        }
                        _record_result(idx, task, record, None, None)
                        progressed = True
                        continue
                    img_ready = not is_img or (not imaging_running and idx == next_img)
                    slot_ready = (not is_img and regular_active < task_jobs) or (
                        is_img and not imaging_running
                    )
                    deps_ready = not dependency or dependency in status
                    backoff_ready = now >= retry_after.get(tid, 0.0)
                    if deps_ready and session_id not in active_sessions and img_ready and slot_ready and backoff_ready:
                        active_sessions.add(session_id)
                        if is_img:
                            imaging_running = True
                            target_pool = imaging_pool
                        else:
                            regular_active += 1
                            target_pool = pool
                        future = target_pool.submit(
                            _execute_one_task,
                            case,
                            task,
                            respond,
                            list(sessions.get(session_id, [])),
                            list(session_traces.get(session_id, [])),
                            frozenset(session_known_ids.get(session_id, ())),
                            session_prefix,
                            request_id=tid,
                            accepts_request_id=accepts_request_id,
                            accepts_preloaded=accepts_preloaded,
                            use_imaging_lock=is_img,
                        )
                        running[future] = (idx, task)
                        progressed = True
                    else:
                        next_pending.append((idx, task))
                pending = next_pending

            if running:
                done, _ = concurrent.futures.wait(
                    running, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    idx, task = running.pop(future)
                    tid = task["id"]
                    active_sessions.discard(task["session_id"])
                    if idx in imaging_set:
                        imaging_running = False
                    record, next_history, trace = future.result()
                    if (
                        record["status"] == "execution_error"
                        and attempts.get(tid, 0) < task_retries
                    ):
                        attempt = attempts.get(tid, 0) + 1
                        attempts[tid] = attempt
                        retry_after[tid] = time.monotonic() + 3.0 * attempt
                        pending.append((idx, task))
                    else:
                        _record_result(idx, task, record, next_history, trace)
            elif pending:
                time.sleep(0.5)
    return [records_by_idx[i] for i in range(len(case.tasks))]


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
    task_jobs: int = 1,
    task_retries: int = 2,
) -> None:
    """Prepare isolated state, run all tasks of one scenario, and save artifacts.

    condition selects the experiment: "full" is the multi-agent system, "full_ungoverned"
    is the same system without source governance, and "single_agent" is the one-agent
    system."""
    from src.agents.doctor import respond
    from src.integrations.fhir.seed import seed_fhir as seed
    from src.integrations.imaging.results import ImagingResultStore
    from src.integrations.ledger.store import LedgerStore

    schema = f"eval_{uuid.uuid4().hex[:20]}"
    # The record governance state of this run.
    record_schema = f"{schema}_records"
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
        "record_schemas": [record_schema],
        "fhir_root": fhir_root(),
        "started_at": datetime.now(UTC).isoformat(),
    }
    dump(out / "run.json", {**manifest, "status": "running"})
    try:
        store = LedgerStore()
        with tempfile.TemporaryDirectory() as directory:
            shutil.copy(case.conversation_path, directory)
            manifest["ledger_import"] = store.import_corpus(Path(directory))
        dump(out / "ledger-readback.json", store.export_scenario(case.scenario_id))
        seeded_imaging = _seed_imaging_reuse(case, ImagingResultStore(store))
        if seeded_imaging:
            manifest["seeded_imaging_results"] = seeded_imaging

        if seed_fhir:
            with tempfile.TemporaryDirectory() as directory:
                shutil.copy(case.fhir_path, directory)
                manifest["fhir_seed"] = seed(Path(directory), [case.patient_id])
        records = execute_tasks(
            case,
            functools.partial(respond, condition=condition),
            session_prefix=schema,
            task_jobs=task_jobs,
            task_retries=task_retries,
            on_task_done=lambda rec: dump(out / "tasks" / f"{rec['question_id']}.json", rec),
        )
        dump(out / "imaging-results.json", ImagingResultStore(store).export())
        manifest["tasks"] = {record["task_id"]: record["status"] for record in records}
        manifest["status"] = "finished"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        dump(out / "run.json", manifest)
        if not keep_ledger:
            for name in (schema, record_schema):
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
    parser.add_argument(
        "--task-jobs",
        type=int,
        default=1,
        help="maximum concurrent non-imaging tasks per scenario (default: 1)",
    )
    parser.add_argument(
        "--task-retries",
        type=int,
        default=2,
        help="automatic retries queued on task execution_error (default: 2)",
    )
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
    if args.task_jobs < 1:
        parser.error("--task-jobs must be at least 1.")
    if args.task_retries < 0:
        parser.error("--task-retries must be non-negative.")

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
            task_jobs=args.task_jobs,
            task_retries=args.task_retries,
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
                if args.task_jobs > 1:
                    command += ["--task-jobs", str(args.task_jobs)]
                if args.task_retries != 2:
                    command += ["--task-retries", str(args.task_retries)]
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
