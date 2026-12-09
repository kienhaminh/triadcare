"""Record-update proposal governance with write-ahead logging and fail-closed ownership."""

from __future__ import annotations

import base64
import copy
import json
import re
import uuid
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import Any

import httpx
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from src.guardrails.ownership import (
    ALLOWED_FHIR_TYPES,
    OwnershipError,
    PatientOwnershipPolicy,
)
from src.infra.config import ConfigError
from src.infra.config.database import database_settings
from src.infra.config.fhir import fhir_settings
from src.infra.db_pool import DatabasePool, get_pool, require_schema_name
from src.infra.hashing import sha256_text

MAX_CONTENT = 20_000
CLINICIAN = "clinician"
INSUFFICIENT_PERMISSION = "insufficient_permission"
CONFIRMATION_REQUIRED = "confirmation_required"
PROPOSAL_NOT_PENDING = "proposal_not_pending"
STALE_PROPOSAL_VERSION = "stale_proposal_version"
PATIENT_MISMATCH = "patient_mismatch"
CONTENT_MISMATCH = "content_mismatch"
TARGET_MISMATCH = "target_mismatch"


class RecordGovernanceError(ValueError):
    """A proposal or governance action failed; the message is safe to return to callers."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(row), default=str))


def extract_note_text(resource: dict[str, Any]) -> str | None:
    """Decode UTF-8 clinical note text from a FHIR DocumentReference."""
    try:
        data = resource["content"][0]["attachment"]["data"]
        return base64.b64decode(data).decode("utf-8")
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def compute_removed_sentences(current_text: str, proposed_text: str) -> list[str]:
    """Return sentences from current_text omitted by proposed_text."""
    sentences = re.split(r"\n+|(?<=[.!?])\s+", current_text)
    return [
        item.strip()
        for item in sentences
        if item.strip() and item.strip() not in proposed_text
    ]


def _fhir_root_and_headers() -> tuple[str, dict[str, str]]:
    try:
        cfg = fhir_settings()
        root = cfg.root()
    except ConfigError as error:
        raise RecordGovernanceError(str(error)) from None
    headers = {"Accept": "application/fhir+json"}
    if cfg.bearer_token:
        headers["Authorization"] = f"Bearer {cfg.bearer_token}"
    return root, headers


class FhirRecordClient:
    """Read and write target FHIR records with validated paths and wrapped errors."""

    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 10.0) -> None:
        self.transport = transport
        self.timeout = timeout

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout,
            transport=self.transport,
            follow_redirects=False,
        )

    @staticmethod
    def root() -> str:
        root, _ = _fhir_root_and_headers()
        return root

    def read(self, target_path: str) -> dict[str, Any]:
        root, headers = _fhir_root_and_headers()
        url = f"{root}/{target_path.lstrip('/')}"
        try:
            with self._client() as client:
                response = client.get(url, headers=headers)
        except httpx.HTTPError as error:
            raise RecordGovernanceError(f"FHIR read failed: {type(error).__name__}.") from None
        if response.status_code == 404:
            raise RecordGovernanceError(f"Target record {target_path} does not exist.")
        if response.status_code != 200:
            raise RecordGovernanceError(f"FHIR server returned HTTP {response.status_code}.")
        try:
            payload = response.json()
        except ValueError:
            raise RecordGovernanceError("FHIR server returned invalid JSON.") from None
        if not isinstance(payload, dict):
            raise RecordGovernanceError("FHIR server returned an invalid resource.")
        return payload

    def update(self, target: str, resource: dict[str, Any], version: str) -> httpx.Response:
        root, base_headers = _fhir_root_and_headers()
        headers = {
            **base_headers,
            "Content-Type": "application/fhir+json",
            "If-Match": f'W/"{version}"',
        }
        with self._client() as client:
            return client.put(f"{root}/{target.lstrip('/')}", headers=headers, json=resource)


def _create_governance_tables(connection: psycopg.Connection[dict[str, Any]]) -> None:
    for statement in (
        """CREATE TABLE IF NOT EXISTS proposals (
            proposal_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            target TEXT NOT NULL,
            target_version TEXT NOT NULL,
            content TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            rationale TEXT NOT NULL,
            sources JSONB NOT NULL,
            parent_id TEXT REFERENCES proposals(proposal_id),
            version INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'rejected', 'accepted')),
            request_id TEXT,
            created_at TEXT NOT NULL
        )""",
        """CREATE UNIQUE INDEX IF NOT EXISTS proposals_one_pending_per_target
            ON proposals (target) WHERE status = 'pending'""",
        """CREATE UNIQUE INDEX IF NOT EXISTS proposals_one_revision_per_parent
            ON proposals (parent_id) WHERE parent_id IS NOT NULL""",
        """CREATE TABLE IF NOT EXISTS decisions (
            decision_id TEXT PRIMARY KEY,
            proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            action TEXT NOT NULL CHECK (action IN ('reject', 'authorize_write')),
            actor_role TEXT NOT NULL,
            outcome TEXT NOT NULL CHECK (outcome IN ('recorded', 'denied')),
            denial_reason TEXT,
            reason TEXT,
            request JSONB NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS write_attempts (
            attempt_id TEXT PRIMARY KEY,
            decision_id TEXT NOT NULL REFERENCES decisions(decision_id),
            proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            target TEXT NOT NULL,
            if_match_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('dispatched', 'confirmed', 'failed', 'unconfirmed')
            ),
            written_version TEXT,
            readback_matched BOOLEAN,
            error TEXT,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS audit_events (
            event_id BIGSERIAL PRIMARY KEY,
            proposal_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            detail JSONB NOT NULL,
            created_at TEXT NOT NULL
        )""",
    ):
        connection.execute(statement)


class RecordGovernanceStore:
    """Pooled PostgreSQL store for proposals, decisions, write attempts, and audits."""

    def __init__(
        self,
        dsn: str | None = None,
        schema: str | None = None,
        pool: DatabasePool | None = None,
    ) -> None:
        settings = database_settings()
        self.dsn = dsn or settings.url
        if not self.dsn:
            raise RecordGovernanceError("Record-update storage (DATABASE_URL) is not configured.")
        self.schema = require_schema_name(schema or settings.record_schema)
        self._pool = pool or get_pool(self.dsn)
        self._pool.ensure_initialized(self.schema, "record_governance", _create_governance_tables)

    def connect(self) -> AbstractContextManager[psycopg.Connection[dict[str, Any]]]:
        return self._pool.connection(self.schema)


def _audit(
    connection: psycopg.Connection[dict[str, Any]],
    proposal_id: str,
    kind: str,
    detail: dict[str, Any],
) -> None:
    connection.execute(
        "INSERT INTO audit_events(proposal_id, kind, detail, created_at) VALUES (%s, %s, %s, %s)",
        (proposal_id, kind, Jsonb(detail), _now()),
    )


class RecordGovernanceService:
    """Enforces clinician-only record writes, single-pending invariants, and readback checks."""

    def __init__(self, store: RecordGovernanceStore, fhir: FhirRecordClient) -> None:
        self.store = store
        self.fhir = fhir

    @staticmethod
    def _checked_input(content: Any, rationale: Any, sources: Any) -> list[str]:
        if not isinstance(content, str) or not content.strip() or len(content) > MAX_CONTENT:
            raise RecordGovernanceError(
                f"content must be nonblank text of at most {MAX_CONTENT} characters."
            )
        if not isinstance(rationale, str) or not rationale.strip():
            raise RecordGovernanceError("rationale must be nonblank text.")
        if (
            not isinstance(sources, list)
            or not sources
            or any(not isinstance(item, str) or not item.strip() for item in sources)
        ):
            raise RecordGovernanceError("sources must be a nonempty list of source references.")
        return [item.strip() for item in sources]

    def _read_target_note(self, patient_id: str, target: str) -> tuple[str, str]:
        parsed = PatientOwnershipPolicy.parse_fhir_reference(
            target, allowed_types=frozenset({"DocumentReference"})
        )
        if parsed is None:
            raise RecordGovernanceError("target must be a valid DocumentReference/<id>.")
        canonical_target = f"{parsed[0]}/{parsed[1]}"
        resource = self.fhir.read(canonical_target)
        try:
            PatientOwnershipPolicy.verify_resource_owner(resource, patient_id, self.fhir.root())
            version = PatientOwnershipPolicy.validate_version_id(
                (resource.get("meta") or {}).get("versionId")
            )
        except OwnershipError as error:
            raise RecordGovernanceError(str(error)) from None
        current_text = extract_note_text(resource)
        if current_text is None:
            raise RecordGovernanceError(f"{canonical_target} has no text note attachment to update.")
        return version, current_text

    def propose(
        self,
        *,
        patient_id: str,
        target: str,
        content: str,
        rationale: str,
        sources: list[str],
        request_id: str | None = None,
    ) -> dict[str, Any]:
        PatientOwnershipPolicy.validate_id(patient_id, label="patient_id")
        clean_sources = self._checked_input(content, rationale, sources)
        target_version, current_text = self._read_target_note(patient_id, target)
        removed = compute_removed_sentences(current_text, content)
        try:
            with self.store.connect() as connection:
                pending = connection.execute(
                    "SELECT proposal_id FROM proposals WHERE target = %s AND status = 'pending'",
                    (target,),
                ).fetchone()
                if pending:
                    raise RecordGovernanceError(
                        f"Proposal {pending['proposal_id']} for {target} awaits a clinician decision."
                    )
                proposal = self._insert_proposal(
                    connection,
                    kind="proposed",
                    patient_id=patient_id,
                    target=target,
                    target_version=target_version,
                    content=content,
                    rationale=rationale,
                    sources=clean_sources,
                    parent_id=None,
                    version=1,
                    request_id=request_id,
                    audit={"target": target},
                )
        except psycopg.errors.UniqueViolation:
            raise RecordGovernanceError(
                f"A pending proposal for {target} already awaits a clinician decision."
            ) from None
        return {"proposal": proposal, "removed_from_current_note": removed}

    def revise(
        self,
        *,
        parent_id: str,
        content: str,
        rationale: str,
        sources: list[str],
        patient_id: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        clean_sources = self._checked_input(content, rationale, sources)
        parent = self.get(parent_id)
        if patient_id is not None and parent["patient_id"] != patient_id:
            raise RecordGovernanceError("parent_id belongs to a different patient.")
        if parent["status"] != "rejected":
            raise RecordGovernanceError(
                f"Only a rejected proposal can be revised; {parent_id} is {parent['status']}."
            )
        target_version, current_text = self._read_target_note(
            parent["patient_id"], parent["target"]
        )
        removed = compute_removed_sentences(current_text, content)
        try:
            with self.store.connect() as connection:
                locked_parent = self._locked(connection, parent_id)
                if locked_parent is None or locked_parent["status"] != "rejected":
                    raise RecordGovernanceError(f"Proposal {parent_id} is not rejected.")
                pending = connection.execute(
                    "SELECT proposal_id FROM proposals WHERE target = %s AND status = 'pending'",
                    (locked_parent["target"],),
                ).fetchone()
                if pending:
                    raise RecordGovernanceError(
                        f"Proposal {pending['proposal_id']} already awaits a clinician decision."
                    )
                proposal = self._insert_proposal(
                    connection,
                    kind="revised",
                    patient_id=locked_parent["patient_id"],
                    target=locked_parent["target"],
                    target_version=target_version,
                    content=content,
                    rationale=rationale,
                    sources=clean_sources,
                    parent_id=parent_id,
                    version=locked_parent["version"] + 1,
                    request_id=request_id,
                    audit={"parent_id": parent_id},
                )
        except psycopg.errors.UniqueViolation:
            raise RecordGovernanceError(
                f"{parent_id} already has a revision or another pending proposal exists."
            ) from None
        return {"proposal": proposal, "removed_from_current_note": removed}

    def _insert_proposal(
        self,
        connection: psycopg.Connection[dict[str, Any]],
        *,
        kind: str,
        patient_id: str,
        target: str,
        target_version: str,
        content: str,
        rationale: str,
        sources: list[str],
        parent_id: str | None,
        version: int,
        request_id: str | None,
        audit: dict[str, Any],
    ) -> dict[str, Any]:
        row = {
            "proposal_id": _new_id("proposal"),
            "patient_id": patient_id,
            "target": target,
            "target_version": target_version,
            "content": content,
            "content_sha256": sha256_text(content),
            "rationale": rationale,
            "sources": sources,
            "parent_id": parent_id,
            "version": version,
            "status": "pending",
            "request_id": request_id,
            "created_at": _now(),
        }
        columns = list(row)
        connection.execute(
            sql.SQL("INSERT INTO proposals({}) VALUES ({})").format(
                sql.SQL(", ").join(map(sql.Identifier, columns)),
                sql.SQL(", ").join(sql.Placeholder() * len(columns)),
            ),
            [Jsonb(row[c]) if c == "sources" else row[c] for c in columns],
        )
        _audit(
            connection,
            row["proposal_id"],
            kind,
            {
                "request_id": request_id,
                "sources": sources,
                "target_version": target_version,
                "version": version,
                **audit,
            },
        )
        return _public(row)

    def get(self, proposal_id: str) -> dict[str, Any]:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = %s", (proposal_id,)
            ).fetchone()
        if row is None:
            raise RecordGovernanceError(f"Proposal {proposal_id} does not exist.")
        return _public(row)

    def list(self, patient_id: str) -> list[dict[str, Any]]:
        PatientOwnershipPolicy.validate_id(patient_id, label="patient_id")
        with self.store.connect() as connection:
            proposals = connection.execute(
                "SELECT * FROM proposals WHERE patient_id = %s ORDER BY created_at",
                (patient_id,),
            ).fetchall()
            decisions = connection.execute(
                """SELECT d.* FROM decisions d JOIN proposals p USING (proposal_id)
                   WHERE p.patient_id = %s AND d.outcome = 'recorded' ORDER BY d.created_at""",
                (patient_id,),
            ).fetchall()
            writes = connection.execute(
                """SELECT w.* FROM write_attempts w JOIN proposals p USING (proposal_id)
                   WHERE p.patient_id = %s ORDER BY w.created_at""",
                (patient_id,),
            ).fetchall()
        result = []
        for row in proposals:
            item = _public(row)
            mine = [d for d in decisions if d["proposal_id"] == row["proposal_id"]]
            if mine:
                item["decision"] = {k: mine[-1][k] for k in ("action", "reason", "created_at")}
            attempts = [w for w in writes if w["proposal_id"] == row["proposal_id"]]
            if attempts:
                item["write"] = {
                    k: attempts[-1][k] for k in ("status", "written_version", "error")
                }
            result.append(item)
        return result

    @staticmethod
    def _denial(
        proposal: dict[str, Any] | None,
        *,
        actor_role: str,
        confirmed: bool,
        proposal_version: int,
        patient_id: str,
        digest: str | None,
        target: str | None,
    ) -> str | None:
        if actor_role != CLINICIAN:
            return INSUFFICIENT_PERMISSION
        if not confirmed:
            return CONFIRMATION_REQUIRED
        if proposal is None or proposal["status"] != "pending":
            return PROPOSAL_NOT_PENDING
        if proposal["version"] != proposal_version:
            return STALE_PROPOSAL_VERSION
        if proposal["patient_id"] != patient_id:
            return PATIENT_MISMATCH
        if digest is not None and proposal["content_sha256"] != digest:
            return CONTENT_MISMATCH
        if target is not None and proposal["target"] != target:
            return TARGET_MISMATCH
        return None

    @staticmethod
    def _locked(
        connection: psycopg.Connection[dict[str, Any]], proposal_id: str
    ) -> dict[str, Any] | None:
        return connection.execute(
            "SELECT * FROM proposals WHERE proposal_id = %s FOR UPDATE", (proposal_id,)
        ).fetchone()

    @staticmethod
    def _record_decision(
        connection: psycopg.Connection[dict[str, Any]],
        proposal_id: str,
        action: str,
        actor_role: str,
        request: dict[str, Any],
        *,
        denial: str | None,
        reason: str | None = None,
    ) -> str:
        decision_id = _new_id("decision")
        connection.execute(
            """INSERT INTO decisions(decision_id, proposal_id, action, actor_role, outcome,
                   denial_reason, reason, request, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                decision_id,
                proposal_id,
                action,
                actor_role,
                "denied" if denial else "recorded",
                denial,
                reason,
                Jsonb(request),
                _now(),
            ),
        )
        kind = (
            f"{action}_denied"
            if denial
            else ("rejected" if action == "reject" else "authorized")
        )
        _audit(
            connection,
            proposal_id,
            kind,
            {
                "decision_id": decision_id,
                "actor_role": actor_role,
                "denial_reason": denial,
                "reason": reason,
            },
        )
        return decision_id

    def reject(
        self,
        *,
        proposal_id: str,
        proposal_version: int,
        patient_id: str,
        actor_role: str,
        reason: str,
    ) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise RecordGovernanceError("A rejection needs a reason.")
        request = {"proposal_version": proposal_version, "patient_id": patient_id}
        with self.store.connect() as connection:
            proposal = self._locked(connection, proposal_id)
            if proposal is None:
                raise RecordGovernanceError(f"Proposal {proposal_id} does not exist.")
            denial = self._denial(
                proposal,
                actor_role=actor_role,
                confirmed=True,
                proposal_version=proposal_version,
                patient_id=patient_id,
                digest=None,
                target=None,
            )
            decision_id = self._record_decision(
                connection, proposal_id, "reject", actor_role, request, denial=denial, reason=reason
            )
            if denial is None:
                connection.execute(
                    "UPDATE proposals SET status = 'rejected' WHERE proposal_id = %s",
                    (proposal_id,),
                )
        return {
            "decision_id": decision_id,
            "outcome": "denied" if denial else "recorded",
            "denial_reason": denial,
        }

    def authorize_and_write(
        self,
        *,
        proposal_id: str,
        proposal_version: int,
        patient_id: str,
        content_sha256: str,
        target: str,
        actor_role: str,
        confirmed: bool,
    ) -> dict[str, Any]:
        request = {
            "proposal_version": proposal_version,
            "patient_id": patient_id,
            "content_sha256": content_sha256,
            "target": target,
            "confirmed": confirmed,
        }
        attempt_id = _new_id("write")
        with self.store.connect() as connection:
            proposal = self._locked(connection, proposal_id)
            if proposal is None:
                raise RecordGovernanceError(f"Proposal {proposal_id} does not exist.")
            denial = self._denial(
                proposal,
                actor_role=actor_role,
                confirmed=confirmed,
                proposal_version=proposal_version,
                patient_id=patient_id,
                digest=content_sha256,
                target=target,
            )
            decision_id = self._record_decision(
                connection, proposal_id, "authorize_write", actor_role, request, denial=denial
            )
            if denial is not None:
                return {
                    "decision_id": decision_id,
                    "outcome": "denied",
                    "denial_reason": denial,
                }
            connection.execute(
                "UPDATE proposals SET status = 'accepted' WHERE proposal_id = %s", (proposal_id,)
            )
            connection.execute(
                """INSERT INTO write_attempts(
                       attempt_id, decision_id, proposal_id, target, if_match_version,
                       status, written_version, readback_matched, error, created_at
                   ) VALUES (%s, %s, %s, %s, %s, 'dispatched', NULL, NULL, NULL, %s)""",
                (
                    attempt_id,
                    decision_id,
                    proposal_id,
                    proposal["target"],
                    proposal["target_version"],
                    _now(),
                ),
            )
        write = self._execute_write(attempt_id, decision_id, _public(proposal))
        return {
            "decision_id": decision_id,
            "outcome": "recorded",
            "denial_reason": None,
            "write": write,
        }

    def _execute_write(
        self, attempt_id: str, decision_id: str, proposal: dict[str, Any]
    ) -> dict[str, Any]:
        attempt = {
            "attempt_id": attempt_id,
            "decision_id": decision_id,
            "proposal_id": proposal["proposal_id"],
            "target": proposal["target"],
            "if_match_version": proposal["target_version"],
            "status": "failed",
            "written_version": None,
            "readback_matched": None,
            "error": None,
        }
        dispatched = False
        try:
            current = self.fhir.read(proposal["target"])
            PatientOwnershipPolicy.verify_resource_owner(
                current, proposal["patient_id"], self.fhir.root()
            )
            current_version = PatientOwnershipPolicy.validate_version_id(
                (current.get("meta") or {}).get("versionId")
            )
            if current_version != proposal["target_version"]:
                attempt["error"] = "stale_target_version"
                raise RecordGovernanceError("stale_target_version")

            resource = copy.deepcopy(current)
            resource.pop("meta", None)
            attachment = resource["content"][0]["attachment"]
            attachment["contentType"] = "text/plain"
            attachment["data"] = base64.b64encode(proposal["content"].encode("utf-8")).decode()
            for stale_key in ("size", "hash", "url"):
                attachment.pop(stale_key, None)
            if "description" in resource:
                resource["description"] = proposal["content"]

            dispatched = True
            response = self.fhir.update(proposal["target"], resource, proposal["target_version"])
            if response.status_code in (409, 412):
                attempt["error"] = "stale_target_version"
            elif response.status_code not in (200, 201):
                attempt["error"] = f"http_{response.status_code}"
            else:
                written_version = PatientOwnershipPolicy.validate_version_id(
                    (response.json().get("meta") or {}).get("versionId")
                )
                attempt["written_version"] = written_version
                saved = self.fhir.read(proposal["target"])
                saved_version = PatientOwnershipPolicy.validate_version_id(
                    (saved.get("meta") or {}).get("versionId")
                )
                matched = (
                    extract_note_text(saved) == proposal["content"]
                    and saved_version == written_version
                )
                attempt["readback_matched"] = matched
                if matched:
                    attempt["status"] = "confirmed"
                else:
                    # PUT succeeded with 200/201; mark unconfirmed rather than failed.
                    attempt["status"] = "unconfirmed"
                    attempt["error"] = "readback_mismatch"
        except (
            RecordGovernanceError,
            OwnershipError,
            httpx.HTTPError,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
        ) as error:
            if not attempt["error"]:
                attempt["error"] = f"{type(error).__name__}: {error}"
            attempt["status"] = "unconfirmed" if dispatched else "failed"

        with self.store.connect() as connection:
            connection.execute(
                """UPDATE write_attempts
                   SET status = %s, written_version = %s, readback_matched = %s, error = %s
                   WHERE attempt_id = %s""",
                (
                    attempt["status"],
                    attempt["written_version"],
                    attempt["readback_matched"],
                    attempt["error"],
                    attempt_id,
                ),
            )
            _audit(
                connection,
                proposal["proposal_id"],
                f"write_{attempt['status']}",
                {
                    "decision_id": decision_id,
                    "attempt_id": attempt_id,
                    "written_version": attempt["written_version"],
                    "readback_matched": attempt["readback_matched"],
                    "error": attempt["error"],
                },
            )
        return attempt

    def open_citation(
        self, proposal_id: str, citation: str, ledger: Any = None
    ) -> dict[str, Any]:
        """Open one cited source with strict fail-closed patient ownership verification."""
        proposal = self.get(proposal_id)
        if citation not in proposal["sources"]:
            raise RecordGovernanceError("The proposal does not cite this source.")
        parsed = PatientOwnershipPolicy.parse_fhir_reference(
            citation, allowed_types=ALLOWED_FHIR_TYPES
        )
        if parsed is not None:
            reference = f"{parsed[0]}/{parsed[1]}"
            if reference == proposal["target"]:
                version = PatientOwnershipPolicy.validate_version_id(proposal["target_version"])
                reference = f"{reference}/_history/{version}"
            resource = self.fhir.read(reference)
            try:
                PatientOwnershipPolicy.verify_resource_owner(
                    resource, proposal["patient_id"], self.fhir.root()
                )
                version = PatientOwnershipPolicy.validate_version_id(
                    (resource.get("meta") or {}).get("versionId")
                )
            except OwnershipError as error:
                raise RecordGovernanceError(str(error)) from None
            return {
                "citation": citation,
                "kind": "fhir",
                "reference": f"{resource.get('resourceType')}/{resource.get('id')}",
                "version": version,
                "resource": resource,
            }
        if citation.startswith("imaging-result:"):
            from src.integrations.imaging.results import ImagingResultStore

            match = ImagingResultStore().get_by_id(proposal["patient_id"], citation)
            if match is None:
                raise RecordGovernanceError("The cited imaging result was not found.")
            return {"citation": citation, "kind": "imaging_result", "result": match}
        if ledger is None:
            from src.integrations.ledger.store import LedgerStore

            ledger = LedgerStore()
        message = ledger.read_message(proposal["patient_id"], citation)
        if message is None:
            raise RecordGovernanceError("The cited source cannot be resolved for this patient.")
        return {"citation": citation, "kind": "ledger_message", "message": message}
