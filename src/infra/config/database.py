"""PostgreSQL connection and schema configuration."""

from __future__ import annotations

from dataclasses import dataclass

from src.infra.config._env import ConfigError, env_str

DEFAULT_LEDGER_SCHEMA = "patient_knowledge_ledger"
DEFAULT_RECORD_SCHEMA = "record_governance"


@dataclass(frozen=True)
class DatabaseSettings:
    """Database DSN and isolated schemas for ledger and record governance."""

    url: str | None
    ledger_schema: str
    record_schema: str


def database_settings() -> DatabaseSettings:
    ledger_schema = env_str("LEDGER_SCHEMA", DEFAULT_LEDGER_SCHEMA)
    record_schema = env_str("RECORD_SCHEMA", DEFAULT_RECORD_SCHEMA)
    if ledger_schema == record_schema:
        raise ConfigError("LEDGER_SCHEMA and RECORD_SCHEMA must be distinct schemas.")
    return DatabaseSettings(
        url=env_str("DATABASE_URL") or None,
        ledger_schema=ledger_schema,
        record_schema=record_schema,
    )
