"""Durable workspace sessions in the agent PostgreSQL database."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from src.infra.config import ConfigError
from src.infra.config.database import database_settings
from src.infra.db_pool import DatabasePool, get_pool

_SCHEMA = "public"
_TABLE_NAME = "doctor_agent_workspace_sessions"
_TABLE = f"{_SCHEMA}.{_TABLE_NAME}"
_MAX_SESSION_ID = 200
_MAX_TITLE = 512
_MAX_MESSAGES = 2_000
_MAX_SNAPSHOT_BYTES = 8_000_000
_IDLE_TIMEOUT_SECONDS = 3_600
_TERMINAL_MESSAGE_STATUSES = frozenset({"done", "interrupted", "error"})
_NON_PHYSICIAN_USER_KINDS = frozenset({"task_notification", "review_decision"})

_STORAGE_ERROR = "Agent session storage is unavailable."


class SessionConflictError(RuntimeError):
    """The caller tried to save a snapshot from an obsolete session revision."""


class SessionStorageError(RuntimeError):
    """The session store is not configured or could not be reached."""


def _is_genuine_physician_message(message: dict[str, Any]) -> bool:
    return (
        message.get("role") == "user"
        and message.get("kind") not in _NON_PHYSICIAN_USER_KINDS
    )


class WorkspaceSessionStore:
    """Store complete workspace chat snapshots in a dedicated PostgreSQL table."""

    def __init__(self, dsn: str | None = None) -> None:
        if dsn is None:
            try:
                dsn = database_settings().url
            except ConfigError as error:
                raise SessionStorageError(str(error)) from error
        self.dsn = dsn
        if not self.dsn:
            raise SessionStorageError("Agent session PostgreSQL is not configured.")
        if not self.dsn.startswith(("postgres://", "postgresql://")):
            raise SessionStorageError("Agent session storage requires a PostgreSQL URL.")
        self._pool: DatabasePool = get_pool(self.dsn)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        try:
            with self._pool.connection(_SCHEMA) as connection:
                yield connection
        except (psycopg.Error, OSError) as error:
            raise SessionStorageError(_STORAGE_ERROR) from error

    def _initialize(self) -> None:
        try:
            self._pool.ensure_initialized(_SCHEMA, _TABLE_NAME, self._create_schema)
        except (psycopg.Error, OSError) as error:
            raise SessionStorageError(_STORAGE_ERROR) from error

    @staticmethod
    def _create_schema(connection: psycopg.Connection[dict[str, Any]]) -> None:
        connection.execute(
            f"""CREATE TABLE IF NOT EXISTS {_TABLE} (
                session_id text PRIMARY KEY,
                title text NOT NULL CHECK (btrim(title) <> ''),
                messages jsonb NOT NULL CHECK (jsonb_typeof(messages) = 'array'),
                metrics jsonb CHECK (metrics IS NULL OR jsonb_typeof(metrics) = 'object'),
                message_count integer NOT NULL CHECK (message_count >= 0),
                revision bigint NOT NULL DEFAULT 1,
                context_start_message_id text,
                last_activity_at timestamptz NOT NULL DEFAULT now(),
                created_at timestamptz NOT NULL DEFAULT now(),
                updated_at timestamptz NOT NULL DEFAULT now()
            )"""
        )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS doctor_agent_workspace_sessions_updated "
            f"ON {_TABLE} (updated_at DESC, session_id)"
        )

    @staticmethod
    def _validate_text(value: Any, name: str, limit: int) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{name} must be nonblank and at most {limit} characters.")
        return value

    @staticmethod
    def _timestamp(value: datetime) -> str:
        return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")

    @staticmethod
    def _validate_messages(messages: Any) -> None:
        if not isinstance(messages, list) or len(messages) > _MAX_MESSAGES:
            raise ValueError(f"messages must contain at most {_MAX_MESSAGES} entries.")
        seen_ids: set[str] = set()
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("messages must be objects.")  # noqa: TRY004
            message_id = message.get("id")
            if not isinstance(message_id, str) or not message_id.strip():
                raise ValueError("each message must have a nonblank id.")
            if message_id in seen_ids:
                raise ValueError("message ids must be unique.")
            seen_ids.add(message_id)

    @classmethod
    def _validate_snapshot_transition(
        cls, previous_messages: Any, messages: list[dict[str, Any]]
    ) -> None:
        cls._validate_messages(previous_messages)
        cls._validate_messages(messages)
        if len(messages) < len(previous_messages):
            raise ValueError("session messages cannot be removed.")

        for index, previous in enumerate(previous_messages):
            current = messages[index]
            if current.get("id") != previous.get("id"):
                raise ValueError("session message ids cannot be reordered or replaced.")
            for field in ("role", "createdAt"):
                if current.get(field) != previous.get(field):
                    raise ValueError(f"message {field} cannot be changed.")
            if previous.get("status") in _TERMINAL_MESSAGE_STATUSES:
                for field in ("status", "content"):
                    if current.get(field) != previous.get(field):
                        raise ValueError(f"terminal message {field} cannot be changed.")
            elif not (
                previous.get("status") == "streaming" and previous.get("role") == "assistant"
            ) and current.get("content") != previous.get("content"):
                raise ValueError("message content cannot be changed before assistant streaming.")

    @classmethod
    def _session_payload(cls, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["session_id"],
            "title": row["title"],
            "messages": row["messages"],
            "metrics": row["metrics"],
            "messageCount": row["message_count"],
            "revision": row["revision"],
            "context_start_message_id": row["context_start_message_id"],
            "last_activity_at": cls._timestamp(row["last_activity_at"]),
            "createdAt": cls._timestamp(row["created_at"]),
            "updatedAt": cls._timestamp(row["updated_at"]),
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        """List saved workspace sessions ordered by most recently updated."""
        with self._connect() as connection:
            rows = connection.execute(
                f"""SELECT session_id, title, message_count, revision, updated_at
                    FROM {_TABLE} ORDER BY updated_at DESC, session_id"""
            ).fetchall()
        return [
            {
                "id": row["session_id"],
                "title": row["title"],
                "messageCount": row["message_count"],
                "revision": row["revision"],
                "updatedAt": self._timestamp(row["updated_at"]),
            }
            for row in rows
        ]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return one saved workspace session or None if it does not exist."""
        session_id = self._validate_text(session_id, "session_id", _MAX_SESSION_ID)
        with self._connect() as connection:
            row = connection.execute(
                f"""SELECT session_id, title, messages, metrics, message_count,
                           revision, context_start_message_id, last_activity_at,
                           created_at, updated_at
                    FROM {_TABLE} WHERE session_id = %s""",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._session_payload(row)

    def save_session(
        self,
        session_id: str,
        title: str,
        messages: list[dict[str, Any]],
        metrics: dict[str, Any] | None = None,
        *,
        expected_revision: int = 0,
    ) -> dict[str, Any]:
        """Save an append-only session snapshot under optimistic revision locking."""
        session_id = self._validate_text(session_id, "session_id", _MAX_SESSION_ID)
        title = self._validate_text(title, "title", _MAX_TITLE)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer.")
        self._validate_messages(messages)
        if metrics is not None and not isinstance(metrics, dict):
            raise ValueError("metrics must be an object or null.")

        messages_json = json.dumps(
            messages, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        metrics_json = (
            json.dumps(metrics, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if metrics is not None
            else None
        )
        snapshot_bytes = len(messages_json.encode("utf-8")) + len(
            (metrics_json or "").encode("utf-8")
        )
        if snapshot_bytes > _MAX_SNAPSHOT_BYTES:
            raise ValueError(f"session snapshot must be at most {_MAX_SNAPSHOT_BYTES} bytes.")

        with self._connect() as connection:
            values = (
                session_id,
                title,
                Jsonb(messages),
                Jsonb(metrics) if metrics is not None else None,
                len(messages),
            )
            if expected_revision == 0:
                row = connection.execute(
                    f"""INSERT INTO {_TABLE}
                        (session_id, title, messages, metrics, message_count,
                         last_activity_at)
                        VALUES (%s, %s, %s, %s, %s, now())
                        ON CONFLICT (session_id) DO NOTHING
                        RETURNING session_id, title, messages, metrics, message_count,
                                  revision, context_start_message_id, last_activity_at,
                                  created_at, updated_at""",
                    values,
                ).fetchone()
                if row is None:
                    raise SessionConflictError("session already exists")
            else:
                previous = connection.execute(
                    f"""SELECT messages, revision, context_start_message_id,
                               last_activity_at
                        FROM {_TABLE}
                        WHERE session_id = %s
                        FOR UPDATE""",
                    (session_id,),
                ).fetchone()
                if previous is None or previous["revision"] != expected_revision:
                    raise SessionConflictError("session revision is stale")
                prev_messages = previous["messages"]
                self._validate_snapshot_transition(prev_messages, messages)
                server_now = connection.execute(
                    "SELECT clock_timestamp() AS now"
                ).fetchone()["now"]

                prev_len = len(prev_messages)
                appended = messages[prev_len:]
                appended_physician_id = next(
                    (
                        message["id"]
                        for message in appended
                        if _is_genuine_physician_message(message)
                    ),
                    None,
                )
                completed_assistant = any(
                    message.get("role") == "assistant" and message.get("status") == "done"
                    for message in appended
                ) or any(
                    prev_messages[idx].get("role") == "assistant"
                    and prev_messages[idx].get("status") != "done"
                    and messages[idx].get("role") == "assistant"
                    and messages[idx].get("status") == "done"
                    for idx in range(prev_len)
                )

                context_start_message_id = previous["context_start_message_id"]
                if (
                    appended_physician_id is not None
                    and server_now - previous["last_activity_at"]
                    >= timedelta(seconds=_IDLE_TIMEOUT_SECONDS)
                ):
                    context_start_message_id = appended_physician_id
                last_activity_at = (
                    server_now
                    if (appended_physician_id is not None or completed_assistant)
                    else previous["last_activity_at"]
                )

                row = connection.execute(
                    f"""UPDATE {_TABLE}
                        SET title = %s,
                            messages = %s,
                            metrics = %s,
                            message_count = %s,
                            context_start_message_id = %s,
                            last_activity_at = %s,
                            revision = revision + 1,
                            updated_at = now()
                        WHERE session_id = %s AND revision = %s
                        RETURNING session_id, title, messages, metrics, message_count,
                                  revision, context_start_message_id, last_activity_at,
                                  created_at, updated_at""",
                    (
                        title,
                        Jsonb(messages),
                        Jsonb(metrics) if metrics is not None else None,
                        len(messages),
                        context_start_message_id,
                        last_activity_at,
                        session_id,
                        expected_revision,
                    ),
                ).fetchone()
                if row is None:
                    raise SessionConflictError("session revision is stale")
        assert row is not None
        return self._session_payload(row)

    def delete_session(self, session_id: str) -> bool:
        """Delete one workspace session row and return whether a row was removed."""
        session_id = self._validate_text(session_id, "session_id", _MAX_SESSION_ID)
        with self._connect() as connection:
            cursor = connection.execute(
                f"DELETE FROM {_TABLE} WHERE session_id = %s", (session_id,)
            )
        return cursor.rowcount > 0
