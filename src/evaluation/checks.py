"""Deterministic checks of saved task records, without a judge.

    poetry run python -m src.evaluation.checks output/evaluation/dev-smoke [more roots]

Per task: the source IDs the answer cites that no record tool of the task returned,
specialist agent names given as the source of a statement, and revision tasks answered
without a consultation. The counts are regression gates; they need no judge.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.evaluation.release import Release
from src.evaluation.run import dump
from src.evaluation.score import REVISION_GROUPS, load_tasks, run_directories
from src.evaluation.trace import DOCTOR, expand_short_citations, retrieved_ids
from src.guardrails.citations import CitationCodec


def check_task(
    task: dict,
    record: dict,
    revision: bool,
    *,
    prior_traces: Iterable[list[dict[str, Any]]] = (),
    single_agent: bool = False,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "task_id": task["id"],
        "question_id": task["question_id"],
        "status": record["status"],
    }
    if record["status"] != "completed":
        return entry
    cited = CitationCodec.extract(expand_short_citations(record["answer"]))
    trace = record.get("trace", [])
    allowed = retrieved_ids(trace, extra_traces=prior_traces) | set(
        CitationCodec.extract(record.get("request", ""))
    )
    consultations = [
        s
        for s in trace
        if s.get("agent") == DOCTOR and str(s.get("tool", "")).startswith("consult_")
    ]
    entry.update(
        citations=len(cited),
        unknown_citations=[c for c in cited if c not in allowed],
        agent_as_source=CitationCodec.find_agent_attributions(record["answer"]),
        consultations=len(consultations),
        revision_without_consultation=None if (single_agent or not revision) else (not consultations),
    )
    return entry


def check_run(run_dir: Path, release: Release) -> dict[str, Any]:
    manifest = json.loads((run_dir / "run.json").read_text())
    case = release.case(manifest["split"], manifest["scenario_id"])
    groups = release.question_groups()
    tasks = load_tasks(run_dir, case)
    single_agent = manifest.get("condition") == "single_agent"
    prior_by_session: dict[str, list[list[dict[str, Any]]]] = {}
    task_entries: list[dict[str, Any]] = []
    for task in case.tasks:
        session_id = task["session_id"]
        record = tasks[task["id"]]
        entry = check_task(
            task,
            record,
            groups.get(task["question_id"]) in REVISION_GROUPS,
            prior_traces=prior_by_session.get(session_id, ()),
            single_agent=single_agent,
        )
        task_entries.append(entry)
        if record.get("status") == "completed":
            prior_by_session.setdefault(session_id, []).append(record.get("trace", []))
    result = {
        "model": manifest["model"],
        "scenario_id": case.scenario_id,
        "system": manifest.get("git"),
        "tasks": task_entries,
    }
    dump(run_dir / "checks.json", result)
    return result


def summarize(results: list[dict]) -> dict[str, Any]:
    tasks = [entry for result in results for entry in result["tasks"]]
    done = [entry for entry in tasks if entry["status"] == "completed"]
    revisions = [e for e in done if e["revision_without_consultation"] is not None]
    return {
        "tasks": dict(Counter(entry["status"] for entry in tasks)),
        "citations": sum(e["citations"] for e in done),
        "unknown_citations": sum(len(e["unknown_citations"]) for e in done),
        "tasks_with_unknown_citations": sum(bool(e["unknown_citations"]) for e in done),
        "tasks_with_agent_as_source": sum(bool(e["agent_as_source"]) for e in done),
        "revisions": len(revisions),
        "revisions_without_consultation": sum(
            e["revision_without_consultation"] for e in revisions
        ),
    }


def markdown(rows: dict[str, dict[str, Any]]) -> str:
    lines = [
        (
            "| Run | Tasks done | Unknown citations (tasks) | Agent as source | "
            "Revisions w/o consult |"
        ),
        "|---|---|---|---|---|",
    ]
    for name, s in rows.items():
        lines.append(
            f"| {name} | {s['tasks'].get('completed', 0)}/{sum(s['tasks'].values())} "
            f"| {s['unknown_citations']}/{s['citations']} ({s['tasks_with_unknown_citations']}) "
            f"| {s['tasks_with_agent_as_source']} "
            f"| {s['revisions_without_consultation']}/{s['revisions']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("roots", nargs="+", type=Path, help="output directories of runs")
    parser.add_argument("--by-run", action="store_true", help="one row per (model, scenario)")
    args = parser.parse_args(argv)
    release = Release.load()
    rows = {}
    for root in args.roots:
        results = [check_run(run_dir, release) for run_dir in run_directories(root)]
        if args.by_run:
            for run_dir, result in zip(run_directories(root), results, strict=True):
                rows[f"{root.name}/{run_dir.relative_to(root)}"] = summarize([result])
        else:
            rows[root.name] = summarize(results)
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
