"""Lightweight PostgreSQL connection pooling and one-time schema initialization."""

from __future__ import annotations

import queue
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

_SCHEMA_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


def require_schema_name(name: str) -> str:
    """Validate a lowercase PostgreSQL schema identifier."""
    if not _SCHEMA_NAME.fullmatch(name):
        raise ValueError("schema must be a valid lowercase PostgreSQL identifier.")
    return name


class DatabasePool:
    """Thread-safe bounded pool of psycopg connections for one DSN."""

    def __init__(self, dsn: str, *, max_size: int = 16, connect_timeout: int = 5) -> None:
        self._dsn = dsn
        self._max_size = max_size
        self._connect_timeout = connect_timeout
        self._idle: queue.LifoQueue[psycopg.Connection[dict[str, Any]]] = queue.LifoQueue(
            maxsize=max_size
        )
        self._init_lock = threading.Lock()
        self._initialized: set[tuple[str, str]] = set()
        self._closed = False

    def _open_connection(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(
            self._dsn,
            connect_timeout=self._connect_timeout,
            row_factory=dict_row,
        )

    def _borrow(self) -> psycopg.Connection[dict[str, Any]]:
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                return self._open_connection()
            if conn.closed or conn.broken:
                try:
                    conn.close()
                except psycopg.Error:
                    pass
                continue
            return conn

    def _release(self, conn: psycopg.Connection[dict[str, Any]]) -> None:
        if self._closed or conn.closed or conn.broken:
            try:
                conn.close()
            except psycopg.Error:
                pass
            return
        try:
            self._idle.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except psycopg.Error:
                pass

    @contextmanager
    def connection(
        self, schema: str | None = None
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Borrow a connection, bind search_path, commit on exit, and return it to the pool."""
        validated_schema = require_schema_name(schema) if schema is not None else None
        conn = self._borrow()
        try:
            if validated_schema is not None:
                conn.execute(
                    sql.SQL("SET search_path TO {}").format(sql.Identifier(validated_schema))
                )
            else:
                conn.execute("SET search_path TO public")
            yield conn
            conn.commit()
        except BaseException:
            if not conn.closed:
                try:
                    conn.rollback()
                except psycopg.Error:
                    pass
            raise
        finally:
            self._release(conn)

    def ensure_initialized(
        self,
        schema: str,
        tag: str,
        ddl_fn: Callable[[psycopg.Connection[dict[str, Any]]], None],
    ) -> None:
        """Run advisory-locked schema creation and DDL once per (schema, tag) in this process."""
        validated_schema = require_schema_name(schema)
        key = (validated_schema, tag)
        if key in self._initialized:
            return
        with self._init_lock:
            if key in self._initialized:
                return
            conn = self._borrow()
            try:
                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (f"{validated_schema}:{tag}",),
                )
                conn.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                        sql.Identifier(validated_schema)
                    )
                )
                conn.execute(
                    sql.SQL("SET search_path TO {}").format(sql.Identifier(validated_schema))
                )
                ddl_fn(conn)
                conn.commit()
            except BaseException:
                if not conn.closed:
                    try:
                        conn.rollback()
                    except psycopg.Error:
                        pass
                raise
            finally:
                self._release(conn)
            self._initialized.add(key)

    def forget_schema(self, schema: str) -> None:
        """Clear initialization cache for a schema (e.g., after dropping it)."""
        with self._init_lock:
            self._initialized = {item for item in self._initialized if item[0] != schema}

    def close(self) -> None:
        """Close all idle connections held by this pool."""
        self._closed = True
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except psycopg.Error:
                pass


_POOLS_LOCK = threading.Lock()
_POOLS: dict[str, DatabasePool] = {}


def get_pool(dsn: str) -> DatabasePool:
    """Return the shared DatabasePool for a DSN."""
    with _POOLS_LOCK:
        pool = _POOLS.get(dsn)
        if pool is None or pool._closed:
            pool = DatabasePool(dsn)
            _POOLS[dsn] = pool
        return pool


def close_all_pools() -> None:
    """Close and remove all cached DatabasePool instances."""
    with _POOLS_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        pool.close()
