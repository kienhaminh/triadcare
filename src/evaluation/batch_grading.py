"""Grade runs through the OpenRouter Batch API at about half the sync price.

submit runs the scoring with a judge that records each question it is asked and answers
nothing. It sends the questions that have no cached answer as one batch and saves the
batch state. collect reads the finished batch and writes each answer into the judgment
cache of its run, under the same judge identity as the sync judge. Then `score` reads
the cache and asks the sync judge only for the questions the batch did not answer.
Some questions depend on earlier answers, so repeat submit and collect until submit
finds no new question.

    poetry run python -m src.evaluation.batch_grading submit <out> <state.json> [--votes 3]
    poetry run python -m src.evaluation.batch_grading collect <state.json>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from src.evaluation.judge import OPENROUTER_URL, PROVIDER, Judge, JudgeError
from src.evaluation.judge_usage import record_usage, usage_target

BATCHES_URL = f"{OPENROUTER_URL}/batches"
# The batch carries the provider choice; a request body cannot.
BATCH_PROVIDER = {key: PROVIDER[key] for key in ("only", "allow_fallbacks") if key in PROVIDER}


@dataclass(frozen=True)
class RecordingJudge(Judge):
    """Keeps the sync judge identity; a call records the question and fails."""

    questions: dict = field(default_factory=dict)

    def __call__(self, system: str, user: str, schema: dict | None = None) -> dict:
        usage_path, key = usage_target.get()
        target = str(usage_path.parent / f"{key}.json")
        self.questions[target] = {"system": system, "user": user, "schema": schema}
        raise JudgeError("The recording judge answers nothing.")


def _headers(judge: Judge) -> dict[str, str]:
    return {"Authorization": f"Bearer {judge.api_key}"}


def submit(out: Path, state_path: Path, votes: int) -> int:
    from src.evaluation.release import Release
    from src.evaluation.score import run_directories, score_run

    base = Judge.from_env()
    judge = RecordingJudge(
        model=base.model, api_key=base.api_key, reasoning_effort=base.reasoning_effort
    )
    release = Release.load()
    for run_dir in run_directories(out):
        score_run(run_dir, release, judge, judge.identity(), votes=votes)
    questions = [{"target": target, **q} for target, q in judge.questions.items()]
    if not questions:
        return 0
    requests = []
    for index, q in enumerate(questions):
        body = judge.request_body(q["system"], q["user"], q["schema"])
        for key in ("model", "provider", "usage"):
            body.pop(key)
        requests.append({"custom_id": f"q{index}", "body": body})
    # OpenRouter reads the body as a stream: the batch settings come before requests.
    payload = {
        "endpoint": "/v1/chat/completions",
        "model": judge.model,
    }
    if BATCH_PROVIDER:
        payload["provider"] = BATCH_PROVIDER
    payload["requests"] = requests
    response = httpx.post(BATCHES_URL, headers=_headers(judge), json=payload, timeout=600)
    if response.status_code != 202:
        raise JudgeError(f"Batch submit failed: {response.status_code} {response.text[:500]}")
    batch = response.json()
    state = {"batch_id": batch["id"], "created_at": batch["created_at"], "questions": questions}
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False))
    return len(questions)


def collect(state_path: Path) -> dict:
    judge = Judge.from_env()
    state = json.loads(state_path.read_text())
    response = httpx.get(
        f"{BATCHES_URL}/{state['batch_id']}", headers=_headers(judge), timeout=600
    )
    response.raise_for_status()
    batch = response.json()
    summary = {"status": batch["status"], "counts": batch.get("request_counts"),
               "usage": batch.get("usage")}  # fmt: skip
    if batch["status"] != "completed":
        summary["error"] = batch.get("error")
        return summary
    identity = judge.identity()
    written = failed = 0
    for result in batch["results"]:
        q = state["questions"][int(result["custom_id"][1:])]
        target = Path(q["target"])
        try:
            body = result["response"]["body"]
            choice = body["choices"][0]
            answer = json.loads(choice["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            failed += 1
            continue
        token = usage_target.set((target.parent / "usage.jsonl", target.stem))
        record_usage(judge.model, body.get("usage"), choice.get("finish_reason"))
        usage_target.reset(token)
        if not isinstance(answer, dict):
            failed += 1
            continue
        record = {"judge": identity, "system": q["system"], "user": q["user"], "answer": answer}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, ensure_ascii=False))
        written += 1
    return {**summary, "written": written, "failed": failed}


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    from src.evaluation.score import ROOT

    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    submitting = commands.add_parser("submit")
    submitting.add_argument("out", type=Path)
    submitting.add_argument("state", type=Path)
    submitting.add_argument("--votes", type=int, default=3)
    collecting = commands.add_parser("collect")
    collecting.add_argument("state", type=Path)
    args = parser.parse_args(argv)
    if args.command == "submit":
        print(f"{submit(args.out, args.state, args.votes)} questions submitted")
    else:
        print(json.dumps(collect(args.state), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
