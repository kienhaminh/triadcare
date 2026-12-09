"""Blinded human audit of the LLM judge on a stratified random sample of the test runs.

    poetry run python -m src.evaluation.human_audit sample output/evaluation/v20-test
    poetry run python -m src.evaluation.human_audit serve
    poetry run python -m src.evaluation.human_audit score

`sample` draws final-answer unit judgments and statement verdicts, stratified by condition
and by judge verdict. It writes the blinded items (no verdict, no condition) to
output/audit/items.json and the key to output/audit/.key.json. `serve` runs the audit page,
which saves each answer to output/audit/answers.json. `score` compares the answers with the
key and reports the agreement and Cohen's kappa.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import tempfile
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AUDIT = Path("output/audit")
PAGE = Path(__file__).with_name("human_audit.html")
CONDITIONS = ("full", "full_ungoverned", "single_agent")
SEED = 20261116
# Per condition: units with a retained verdict, units with another verdict, and the same
# split for statements (supported, defect).
PER_STRATUM = 10
UNIT_HEADERS = (
    "Required units:", "Sources of the units:", "Text under assessment:", "Answer with this JSON shape:",
)
STATEMENT_HEADERS = (
    "Request:", "Sources:", "Runtime tool errors:", "Calendar:", "Statements:",
    "Answer with this JSON shape:",
)
JUDGE_DEFECTS = {"unsupported", "contradicted", "overclaim", "wrong_attribution", "wrong_date"}
CITE_RE = re.compile(r"(?:fhir|imported|query|imaging|imaging-result):[^\]\s;,)]+")
TOP_SOURCE_TAG_RE = re.compile(r"^\[(?:raw-check-in|fhir|query|imaging|imaging-result):")
CSV_COLUMNS = (
    "id", "kind", "verdict", "uncertain", "severity",
    "labels", "secondary_verdicts", "note", "reviewer", "at",
)
JUDGMENTS = (
    ("Unit status", "U", lambda v: v),
    ("Statement verdict, supported vs. defect", "S", lambda v: "supported" if v in ("supported", "not_a_claim") else "defect"),
    ("Statement verdict, exact", "S", lambda v: v),
)
SEVERITIES = ("none", "minor", "moderate", "severe")
UNIT_LABELS = ("source_link", "attribution", "temporal", "uncertainty", "detail")


def sections(text: str, headers: tuple[str, ...]) -> dict[str, str]:
    """Split a judge prompt into its sections, keyed by header."""
    found: dict[str, str] = {}
    current = None
    for line in text.split("\n"):
        if line.strip() in headers:
            current = line.strip()
            found[current] = ""
        elif current:
            found[current] += line + "\n"
    return {key: value.strip() for key, value in found.items()}


def assessed_text(section: str) -> str:
    return section.removeprefix("<<<").removesuffix(">>>").strip()


def load_judgments(scenario_dir: Path) -> tuple[list[dict], list[dict]]:
    """The cached unit and statement judge prompts of one scenario run."""
    units, statements = [], []
    for path in (scenario_dir / "judgments").glob("*.json"):
        cached = json.loads(path.read_text())
        user, system = cached["user"], cached["system"]
        if user.startswith("Comparison: source_to_final"):
            units.append({"system": system, **sections(user, UNIT_HEADERS)})
        elif system.startswith("Check the statements"):
            statements.append({"system": system, **sections(user, STATEMENT_HEADERS)})
    return units, statements


def unit_prompt(units: list[dict], unit_id: str, answer: str) -> dict | None:
    """The judge prompt that scored this unit against this answer, or None."""
    return next((
        u for u in units
        if f'"id": "{unit_id}"' in u.get("Required units:", "")
        and assessed_text(u["Text under assessment:"]) == answer.strip()
    ), None)


def statement_prompt(statements: list[dict], request: str, text: str) -> dict | None:
    for prompt in statements:
        if prompt.get("Request:", "") == request.strip() and text in prompt.get("Statements:", ""):
            return prompt
    return None


def candidates(root: Path) -> tuple[list[dict], list[dict]]:
    """Every final-answer unit judgment and every judge-scored statement of the runs."""
    units, statements = [], []
    for scores_path in sorted(root.glob("*-r[0-9]/*/*/scores.json")):
        scenario_dir = scores_path.parent
        run = scenario_dir.parent.parent.name
        condition = run.rsplit("-r", 1)[0]
        if condition not in CONDITIONS:
            continue
        scores = json.loads(scores_path.read_text())
        tasks = {
            json.loads(p.read_text())["task_id"]: json.loads(p.read_text())
            for p in (scenario_dir / "tasks").glob("*.json")
        }
        base = {"run": run, "condition": condition, "dir": str(scenario_dir)}
        for comparison in scores["preservation"]["source_to_final"]["comparisons"]:
            for unit_id, unit in comparison.get("units", {}).items():
                units.append({
                    **base, "task_id": comparison["task_id"], "unit_id": unit_id,
                    "verdict": unit["status"], "votes": unit.get("votes"),
                })
        for entry in scores["quality"]:
            grounding = entry.get("grounding") or {}
            for n, statement in enumerate(grounding.get("statements", []), start=1):
                if statement.get("missing_citations") or statement.get("ungrounded") is None:
                    continue
                votes = statement.get("votes", [])
                judged = [v for v in votes if v in JUDGE_DEFECTS]
                if statement["ungrounded"] and 2 * len(judged) > len(votes):
                    verdict = Counter(judged).most_common(1)[0][0]
                elif not statement["ungrounded"] and Counter(votes).most_common(1)[0][0] == "supported":
                    verdict = "supported"
                else:
                    continue
                statements.append({
                    **base, "task_id": entry["task_id"], "n": n, "text": statement["text"],
                    "request": tasks[entry["task_id"]]["request"], "verdict": verdict,
                    "votes": votes,
                })
    return units, statements


def draw(pool: list[dict], rng: random.Random, positive: str) -> list[dict]:
    """PER_STRATUM items with the positive verdict and PER_STRATUM with another verdict,
    for each condition."""
    chosen = []
    for condition in CONDITIONS:
        mine = [c for c in pool if c["condition"] == condition]
        for group in (
            [c for c in mine if c["verdict"] == positive],
            [c for c in mine if c["verdict"] != positive],
        ):
            chosen += rng.sample(group, min(PER_STRATUM, len(group)))
    return chosen


def _split_source_blocks(sources_text: str) -> list[str]:
    """Split a Sources section into top-level source blocks, keeping [imported:...] inside [raw-check-in:...]."""
    blocks: list[str] = []
    current: list[str] = []
    for line in sources_text.splitlines():
        if TOP_SOURCE_TAG_RE.match(line):
            if current:
                blocks.append("\n".join(current).strip())
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return blocks


def _cite_present(cid: str, text: str) -> bool:
    return bool(re.search(rf"(?<![\w:/.-]){re.escape(cid)}(?![\w:/.-])", text))


def extra_unit_sources(
    unit_sources: str, answer_text: str, request: str, statements: list[dict]
) -> str:
    """Recover source blocks cited in answer_text that are absent from unit_sources."""
    cited = [m.rstrip("`.,") for m in CITE_RE.findall(answer_text)]
    missing = [cid for cid in dict.fromkeys(cited) if cid and not _cite_present(cid, unit_sources)]
    if not missing:
        return ""
    req = request.strip()
    seen: set[str] = set()
    collected: list[str] = []
    for prompt in statements:
        if prompt.get("Request:", "").strip() != req:
            continue
        for block in _split_source_blocks(prompt.get("Sources:", "")):
            if block in seen:
                continue
            if any(_cite_present(cid, block) for cid in missing):
                seen.add(block)
                collected.append(block)
    return "\n\n".join(collected)


def unit_item(candidate: dict, cache: dict) -> dict | None:
    units, statements = cache.setdefault(candidate["dir"], load_judgments(Path(candidate["dir"])))
    task = json.loads((Path(candidate["dir"]) / "tasks" / f"{candidate['task_id'].split(':')[1]}.json").read_text())
    answer = task.get("answer") or ""
    prompt = unit_prompt(units, candidate["unit_id"], answer)
    if prompt is None:
        return None
    unit = next(u for u in json.loads(prompt["Required units:"]) if u["id"] == candidate["unit_id"])
    return {
        "kind": "unit", "request": task["request"], "unit": unit,
        "sources": prompt["Sources of the units:"],
        "extra_sources": extra_unit_sources(prompt["Sources of the units:"], answer, task["request"], statements),
        "text": assessed_text(prompt["Text under assessment:"]),
        "guidelines": prompt["system"],
    }


def statement_item(candidate: dict, cache: dict) -> dict | None:
    _, statements = cache.setdefault(candidate["dir"], load_judgments(Path(candidate["dir"])))
    prompt = statement_prompt(statements, candidate["request"], candidate["text"])
    if prompt is None:
        return None
    return {
        "kind": "statement", "request": prompt["Request:"], "n": candidate["n"],
        "statements": prompt["Statements:"], "sources": prompt.get("Sources:", ""),
        "calendar": prompt.get("Calendar:", ""), "guidelines": prompt["system"],
    }


def sample(root: Path) -> None:
    rng = random.Random(SEED)
    units, statements = candidates(root)
    cache: dict = {}
    items, key = [], {}
    for prefix, chosen, build in (
        ("U", draw(units, rng, "retained"), unit_item),
        ("S", draw(statements, rng, "supported"), statement_item),
    ):
        built = [(c, build(c, cache)) for c in chosen]
        missing = [c for c, item in built if item is None]
        if missing:
            print(f"Dropped {len(missing)} {prefix} items without a matching judge prompt.")
        built = [(c, item) for c, item in built if item is not None]
        rng.shuffle(built)
        for index, (candidate, item) in enumerate(built, start=1):
            item_id = f"{prefix}-{index:03d}"
            items.append({"id": item_id, **item})
            key[item_id] = {k: v for k, v in candidate.items() if k not in ("request", "text")}
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (AUDIT / ".key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    counts = Counter(i["kind"] for i in items)
    print(f"Wrote {counts['unit']} unit items and {counts['statement']} statement items to {AUDIT}.")


def _format_labels(labels: object) -> str:
    if isinstance(labels, dict):
        return ";".join(sorted(str(k) for k, v in labels.items() if v))
    if isinstance(labels, list):
        return ";".join(sorted(str(x) for x in labels if x))
    return str(labels or "")


def _format_secondary_verdicts(sec: object) -> str:
    if isinstance(sec, list):
        return ";".join(str(x) for x in sec if x)
    if isinstance(sec, dict):
        return ";".join(str(k) for k, v in sec.items() if v)
    return str(sec or "")


def _export_csv_bytes() -> bytes:
    """Build a UTF-8 CSV from items.json + answers.json without reading .key.json."""
    items_path = AUDIT / "items.json"
    answers_path = AUDIT / "answers.json"
    items = json.loads(items_path.read_text(encoding="utf-8")) if items_path.exists() else []
    answers = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.exists() else {}
    if not isinstance(answers, dict):
        answers = {}
    meta = answers.get("_meta") if isinstance(answers.get("_meta"), dict) else {}
    meta_reviewer = meta.get("reviewer") or ""

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)

    seen_ids: set[str] = set()
    rows: list[tuple[str, str, dict]] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        item_id = item["id"]
        seen_ids.add(item_id)
        ans = answers.get(item_id)
        rows.append((item_id, item.get("kind", ""), ans if isinstance(ans, dict) else {}))

    for item_id, ans in answers.items():
        if item_id in seen_ids or item_id.startswith("_") or not isinstance(ans, dict):
            continue
        kind = "unit" if item_id.startswith("U-") else ("statement" if item_id.startswith("S-") else "")
        rows.append((item_id, kind, ans))

    for item_id, kind, ans in rows:
        uncertain = ans.get("uncertain")
        uncertain_str = "true" if uncertain else ("false" if "uncertain" in ans and uncertain is not None else "")
        reviewer = ans.get("reviewer") or (meta_reviewer if ans else "") or ""
        writer.writerow([
            item_id,
            kind,
            ans.get("verdict") or "",
            uncertain_str,
            ans.get("severity") or "",
            _format_labels(ans.get("labels")),
            _format_secondary_verdicts(ans.get("secondary_verdicts")),
            ans.get("note") or "",
            reviewer,
            ans.get("at") or "",
        ])
    return buf.getvalue().encode("utf-8")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class Handler(BaseHTTPRequestHandler):
    def _send(
        self,
        body: bytes,
        kind: str,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send(json.dumps({"error": message}).encode("utf-8"), "application/json", status=status)

    def do_GET(self) -> None:
        req_path = self.path.split("?", 1)[0]
        if req_path == "/items.json":
            path = AUDIT / "items.json"
            self._send(path.read_bytes() if path.exists() else b"[]", "application/json")
        elif req_path == "/answers.json":
            path = AUDIT / "answers.json"
            self._send(path.read_bytes() if path.exists() else b"{}", "application/json")
        elif req_path == "/export.json":
            path = AUDIT / "answers.json"
            self._send(
                path.read_bytes() if path.exists() else b"{}",
                "application/json",
                headers={"Content-Disposition": 'attachment; filename="audit-answers.json"'},
            )
        elif req_path == "/export.csv":
            self._send(
                _export_csv_bytes(),
                "text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="audit-answers.csv"'},
            )
        else:
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        req_path = self.path.split("?", 1)[0]
        if req_path != "/answers":
            self._send_error_json(404, "Not found")
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._send_error_json(400, "Invalid Content-Length")
            return
        body = self.rfile.read(length)
        try:
            answers = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(400, "Invalid JSON")
            return
        if not isinstance(answers, dict):
            self._send_error_json(400, "Expected JSON object")
            return
        _atomic_write_json(AUDIT / "answers.json", answers)
        self._send(b'{"saved": true}', "application/json")

    def log_message(self, *args) -> None:
        pass


def serve(port: int) -> None:
    print(f"Audit page: http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def kappa(pairs: list[tuple[str, str]]) -> float:
    total = len(pairs)
    observed = sum(a == b for a, b in pairs) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[c] * second[c] for c in first) / total**2
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def _agreement_rows(key: dict, answers: dict, *, exclude_uncertain: bool = False) -> list[str]:
    rows = []
    for kind, prefix, collapse in JUDGMENTS:
        for condition in (None, *CONDITIONS):
            pairs = [
                (collapse(key[i]["verdict"]), collapse(a["verdict"]))
                for i, a in answers.items()
                if i in key and i.startswith(prefix) and isinstance(a, dict) and a.get("verdict")
                and (not exclude_uncertain or not a.get("uncertain"))
                and (condition is None or key[i]["condition"] == condition)
            ]
            if pairs:
                agree = sum(x == y for x, y in pairs)
                rows.append(
                    f"| {kind} | {condition or 'all'} | {agree} of {len(pairs)} ({100 * agree / len(pairs):.1f}%) | {kappa(pairs):.2f} |"
                )
    return rows


def score() -> None:
    key_path = AUDIT / ".key.json"
    answers_path = AUDIT / "answers.json"
    if not answers_path.exists():
        print(f"No answers found at {answers_path}.")
        return
    if not key_path.exists():
        print(f"No key found at {key_path}.")
        return
    key = json.loads(key_path.read_text())
    answers = json.loads(answers_path.read_text())

    rows = _agreement_rows(key, answers)
    print("| Judgment | Condition | Agreement | Cohen's kappa |\n|---|---|---|---|")
    print("\n".join(rows))

    uncertain_count = sum(
        1 for i, a in answers.items()
        if i in key and isinstance(a, dict) and a.get("uncertain")
    )
    if uncertain_count:
        sens_rows = _agreement_rows(key, answers, exclude_uncertain=True)
        print(f"\n### Sensitivity (excluding {uncertain_count} uncertain/flagged items)\n")
        print("| Judgment | Condition | Agreement | Cohen's kappa |\n|---|---|---|---|")
        print("\n".join(sens_rows))

    unit_sev = Counter(
        a["severity"] for i, a in answers.items()
        if i in key and i.startswith("U") and isinstance(a, dict) and a.get("severity")
    )
    stmt_sev = Counter(
        a["severity"] for i, a in answers.items()
        if i in key and i.startswith("S") and isinstance(a, dict) and a.get("severity")
    )
    if unit_sev or stmt_sev:
        extra_sevs = [s for s in sorted((unit_sev | stmt_sev).keys()) if s not in SEVERITIES]
        print("\n### Clinical Severity Distribution\n")
        print("| Severity | Units | Statements | Total |\n|---|---|---|---|")
        for sev in (*SEVERITIES, *extra_sevs):
            u_cnt, s_cnt = unit_sev[sev], stmt_sev[sev]
            print(f"| {sev} | {u_cnt} | {s_cnt} | {u_cnt + s_cnt} |")

    label_counts: Counter[str] = Counter()
    for i, a in answers.items():
        if i in key and i.startswith("U") and isinstance(a, dict):
            labels = a.get("labels")
            if isinstance(labels, dict):
                for label, active in labels.items():
                    if active:
                        label_counts[label] += 1
    if label_counts:
        extra_labels = [k for k in sorted(label_counts) if k not in UNIT_LABELS]
        print("\n### Unit Qualifier Sub-labels\n")
        print("| Label | Count |\n|---|---|")
        for label in (*UNIT_LABELS, *extra_labels):
            print(f"| {label} | {label_counts[label]} |")

    sec_counts: Counter[str] = Counter()
    for i, a in answers.items():
        if i in key and i.startswith("S") and isinstance(a, dict):
            sec = a.get("secondary_verdicts")
            if isinstance(sec, list):
                for verdict in sec:
                    if verdict:
                        sec_counts[verdict] += 1
            elif isinstance(sec, dict):
                for verdict, active in sec.items():
                    if active:
                        sec_counts[verdict] += 1
    if sec_counts:
        print("\n### Compound Statement Secondary Defects\n")
        print("| Defect | Count |\n|---|---|")
        for defect, count in sec_counts.most_common():
            print(f"| {defect} | {count} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sample").add_argument("root", type=Path)
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.root)
    elif args.command == "serve":
        serve(args.port)
    else:
        score()


if __name__ == "__main__":
    main()
