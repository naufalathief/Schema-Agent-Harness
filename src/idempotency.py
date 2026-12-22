"""Lightweight SQLite-backed idempotency store for POST /extract requests."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

DEFAULT_IDEMPOTENCY_DB_PATH = "data/idempotency.db"


class IdempotencyConflictError(Exception):
    """Raised when an Idempotency-Key is reused with a different request payload."""

    def __init__(self, idempotency_key: str) -> None:
        super().__init__(
            f"Idempotency-Key '{idempotency_key}' was already used with a different request payload."
        )
        self.idempotency_key = idempotency_key


@dataclass(frozen=True, slots=True)
class IdempotencyRecord:
    """Persisted idempotency entry stored in SQLite."""

    idempotency_key: str
    request_hash: str
    status_code: int
    response_json: str
    created_at: str


def get_idempotency_db_path() -> Path:
    """Resolve the SQLite database path from `IDEMPOTENCY_DB_PATH` or default."""
    raw = os.getenv("IDEMPOTENCY_DB_PATH", DEFAULT_IDEMPOTENCY_DB_PATH).strip()
    return Path(raw or DEFAULT_IDEMPOTENCY_DB_PATH)


def compute_request_hash(payload: BaseModel | Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a canonicalized request payload."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else dict(payload)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SQLiteIdempotencyStore:
    """SQLite-backed store mapping `Idempotency-Key` values to cached responses."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_idempotency_db_path()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_records (
                    idempotency_key TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get(self, idempotency_key: str) -> IdempotencyRecord | None:
        """Fetch an existing idempotency record by key, or `None` if absent."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT idempotency_key, request_hash, status_code, response_json, created_at
                FROM idempotency_records
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
        if row is None:
            return None
        return IdempotencyRecord(
            idempotency_key=row["idempotency_key"],
            request_hash=row["request_hash"],
            status_code=int(row["status_code"]),
            response_json=row["response_json"],
            created_at=row["created_at"],
        )

    def lookup(self, idempotency_key: str, request_hash: str) -> IdempotencyRecord | None:
        """Look up a key and verify payload hash integrity.

        Returns the cached `IdempotencyRecord` when the key exists with a matching
        `request_hash`, returns `None` when the key is new, and raises
        `IdempotencyConflictError` when the key was previously used with a different payload.
        """
        record = self.get(idempotency_key)
        if record is None:
            return None
        if record.request_hash != request_hash:
            raise IdempotencyConflictError(idempotency_key)
        return record

    def save(
        self,
        *,
        idempotency_key: str,
        request_hash: str,
        status_code: int,
        response_json: str,
        created_at: str | None = None,
    ) -> tuple[IdempotencyRecord, bool]:
        """Persist a new idempotency record and return `(record, replayed)`.

        If a concurrent writer persisted the same key first:
        - Matching `request_hash` returns `(existing_record, True)`.
        - Different `request_hash` raises `IdempotencyConflictError`.
        """
        timestamp = created_at or datetime.now(UTC).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO idempotency_records (
                        idempotency_key,
                        request_hash,
                        status_code,
                        response_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (idempotency_key, request_hash, status_code, response_json, timestamp),
                )
            return (
                IdempotencyRecord(
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                    status_code=status_code,
                    response_json=response_json,
                    created_at=timestamp,
                ),
                False,
            )
        except sqlite3.IntegrityError:
            existing = self.get(idempotency_key)
            if existing is None:
                raise
            if existing.request_hash != request_hash:
                raise IdempotencyConflictError(idempotency_key) from None
            return existing, True
