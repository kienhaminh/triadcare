"""Persistent storage of imaging analysis results in the Patient Knowledge Ledger."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from psycopg.types.json import Jsonb

from src.integrations.ledger.store import LedgerStore
from src.integrations.ledger.temporal import scope_as_of

STORED_RESULT_LIMIT = 5


def _resolve_analyzed_at(patient_id: str, analyzed_at: str | None) -> str:
    """Resolve analysis timestamp: explicit, active ledger_scope as_of, or current UTC."""
    if analyzed_at is not None:
        return f"{analyzed_at}T00:00:00+00:00" if len(analyzed_at) == 10 else analyzed_at
    scoped = scope_as_of(patient_id)
    if scoped is not None:
        return (
            f"{scoped}T{datetime.now(UTC).strftime('%H:%M:%S.%f')}+00:00"
            if len(scoped) == 10
            else scoped
        )
    return datetime.now(UTC).isoformat()


def _create_imaging_table(connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS imaging_results (
            result_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL REFERENCES patients(patient_id),
            study_id TEXT NOT NULL,
            modality TEXT NOT NULL,
            method TEXT,
            result JSONB NOT NULL,
            analyzed_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """CREATE INDEX IF NOT EXISTS imaging_results_patient_study
           ON imaging_results (patient_id, study_id, analyzed_at DESC)"""
    )


class ImagingResultStore:
    """Append-only table of projected imaging analyses."""

    def __init__(self, ledger: LedgerStore | None = None) -> None:
        self.ledger = ledger or LedgerStore()
        self.ledger.ensure_table("imaging_results", _create_imaging_table)

    def append(
        self, result: dict[str, Any], *, analyzed_at: str | None = None
    ) -> dict[str, Any]:
        row = {
            "result_id": f"imaging-result:{uuid.uuid4()}",
            "analyzed_at": _resolve_analyzed_at(result["patient_id"], analyzed_at),
        }
        with self.ledger._connect() as connection:
            connection.execute(
                "INSERT INTO patients(patient_id) VALUES (%s) ON CONFLICT DO NOTHING",
                (result["patient_id"],),
            )
            connection.execute(
                """INSERT INTO imaging_results
                   (result_id, patient_id, study_id, modality, method, result, analyzed_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    row["result_id"],
                    result["patient_id"],
                    result["study_id"],
                    result["modality"],
                    result.get("method"),
                    Jsonb(result),
                    row["analyzed_at"],
                ),
            )
        return {**result, **row}

    def results(self, patient_id: str, study_id: str) -> list[dict[str, Any]]:
        with self.ledger._connect() as connection:
            rows = connection.execute(
                """SELECT result_id, analyzed_at, result FROM imaging_results
                   WHERE patient_id = %s AND study_id = %s
                   ORDER BY analyzed_at DESC LIMIT %s""",
                (patient_id, study_id, STORED_RESULT_LIMIT),
            ).fetchall()
        return [
            {
                **_json(row["result"]),
                "result_id": row["result_id"],
                "analyzed_at": row["analyzed_at"],
            }
            for row in rows
        ]

    def get_by_id(self, patient_id: str, result_id: str) -> dict[str, Any] | None:
        """Fetch one imaging result scoped explicitly to patient_id."""
        with self.ledger._connect() as connection:
            row = connection.execute(
                """SELECT result_id, analyzed_at, result FROM imaging_results
                   WHERE patient_id = %s AND result_id = %s LIMIT 1""",
                (patient_id, result_id),
            ).fetchone()
        if row is None:
            return None
        return {
            **_json(row["result"]),
            "result_id": row["result_id"],
            "analyzed_at": row["analyzed_at"],
        }

    def export(self) -> list[dict[str, Any]]:
        with self.ledger._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM imaging_results ORDER BY analyzed_at"
            ).fetchall()
        return json.loads(json.dumps([dict(row) for row in rows], default=str))


def _json(value: Any) -> dict[str, Any]:
    return json.loads(value) if isinstance(value, str) else value
