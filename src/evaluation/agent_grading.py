"""Grade the runs with subagents of a coding session, by the same judge questions.

export runs the scoring once with a judge that answers nothing: it records each judge
question (system prompt, question, answer schema) and puts the questions of each run in
bundle directories under <jobs>, one file q<i>.txt per question. The bundle names hide
the condition. A subagent answers each question of a bundle and writes a<i>.json. import
writes the answers into each run's judgment cache, and `score --cached-only --votes 1`
with JUDGE_TRANSPORT=subagent then scores the runs.

    poetry run python -m src.evaluation.agent_grading export <out> <jobs>
    poetry run python -m src.evaluation.agent_grading import <jobs>
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.judge import Judge, JudgeError
from src.evaluation.judge_usage import usage_target
from src.infra.config.evaluation import judge_settings

# Questions per bundle: one subagent answers one bundle in its context.
BUNDLE_SIZE = 12


@dataclass(frozen=True)
class AgentJudge(Judge):
    """Answers come from the cache only; a call records the question and fails."""

    questions: list = field(default_factory=list)

    def identity(self) -> dict[str, Any]:
        return {**super().identity(), "transport": "subagent"}

    def __call__(self, system: str, user: str, schema: dict | None = None) -> dict:
        usage_path, key = usage_target.get()
        target = str(usage_path.parent / f"{key}.json")
        self.questions.append({"target": target, "system": system, "user": user, "schema": schema})
        raise JudgeError("The agent judge answers from the cache only.")


def agent_judge() -> AgentJudge:
    settings = judge_settings()
    return AgentJudge(model=settings.model, api_key="", reasoning_effort=settings.reasoning_effort)


def export(out: Path, jobs: Path) -> int:
    from src.evaluation.release import Release
    from src.evaluation.score import run_directories, score_run

    release = Release.load()
    bundles = []
    for run_dir in run_directories(out):
        judge = agent_judge()
        score_run(run_dir, release, judge, judge.identity(), votes=1)
        # Judgments asks twice before it gives up; keep each question once.
        questions = list({q["target"]: q for q in judge.questions}.values())
        for start in range(0, len(questions), BUNDLE_SIZE):
            bundles.append(questions[start : start + BUNDLE_SIZE])
    # A random order hides the condition and the run from the bundle name.
    random.Random(0).shuffle(bundles)
    for number, bundle in enumerate(bundles):
        directory = jobs / f"{number:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        for index, q in enumerate(bundle):
            (directory / f"q{index}.txt").write_text(
                f"SYSTEM PROMPT\n{q['system']}\n\nQUESTION\n{q['user']}\n\n"
                f"ANSWER JSON SCHEMA\n{json.dumps(q['schema'], indent=1)}\n"
            )
        (directory / "questions.json").write_text(json.dumps(bundle, ensure_ascii=False))
    return len(bundles)


def import_answers(jobs: Path) -> dict[str, int]:
    identity = agent_judge().identity()
    counts = {"imported": 0, "missing": 0, "invalid": 0}
    for questions_path in sorted(jobs.glob("*/questions.json")):
        for index, q in enumerate(json.loads(questions_path.read_text())):
            answer_path = questions_path.parent / f"a{index}.json"
            if not answer_path.exists():
                counts["missing"] += 1
                continue
            try:
                answer = json.loads(answer_path.read_text())
            except ValueError:
                answer = None
            if not isinstance(answer, dict):
                counts["invalid"] += 1
                continue
            record = {"judge": identity, "system": q["system"], "user": q["user"],
                      "answer": answer}  # fmt: skip
            Path(q["target"]).parent.mkdir(parents=True, exist_ok=True)
            Path(q["target"]).write_text(json.dumps(record, ensure_ascii=False))
            counts["imported"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export")
    exporting.add_argument("out", type=Path)
    exporting.add_argument("jobs", type=Path)
    importing = commands.add_parser("import")
    importing.add_argument("jobs", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        print(f"{export(args.out, args.jobs)} bundles")
    else:
        print(import_answers(args.jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
