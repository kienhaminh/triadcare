"""Record provider usage without storing prompts or credentials."""

import json
import logging
import os
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

usage_target: ContextVar[tuple[Path, str] | None] = ContextVar("judge_usage_target", default=None)


def record_usage(model: str, usage: object, stop_reason: object) -> None:
    target = usage_target.get()
    if target is None:
        return
    path, question_key = target
    entry = {
        "time": datetime.now(UTC).isoformat(), "question_key": question_key,
        "model": model, "usage": usage, "stop_reason": stop_reason,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(entry, ensure_ascii=False) + "\n").encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    except OSError:
        logging.getLogger(__name__).warning("Could not record judge usage in %s", path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize recorded Claude judge usage.")
    parser.add_argument("run", type=Path, help="Run directory containing judgments/usage.jsonl")
    args = parser.parse_args()
    path = args.run / "judgments" / "usage.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    fields = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
    totals = {}
    for field in fields:
        values = [entry.get("usage", {}).get(field) for entry in entries if isinstance(entry.get("usage"), dict)]
        totals[field] = sum(values) if entries and len(values) == len(entries) and all(
            isinstance(value, int) for value in values
        ) else None
    print(json.dumps({"responses": len(entries), "tokens": totals}, indent=2))


if __name__ == "__main__":
    main()
