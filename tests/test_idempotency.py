"""Unit and endpoint tests for SQLite-backed Idempotency-Key support on POST /extract."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.idempotency import (
    DEFAULT_IDEMPOTENCY_DB_PATH,
    IdempotencyConflictError,
    SQLiteIdempotencyStore,
    compute_request_hash,
    get_idempotency_db_path,
)
from src.llm_client import ExtractionClient, LLMSettings, UpstreamTransientError
from src.main import app, get_extraction_client
from src.schemas import ExtractionRequest


def _sample_result_json(task_title: str = "Verify webhook HMAC signatures") -> str:
    return json.dumps(
        {
            "summary": "Add signed webhook verification and idempotent task extraction.",
            "tasks": [
                {
                    "id": "TASK-001",
                    "title": task_title,
                    "description": "Validate incoming webhook headers with constant-time HMAC checks.",
                    "priority": "high",
                    "category": "backend",
                    "acceptance_criteria": [
                        "Invalid signatures return HTTP 401",
                    ],
                    "dependencies": [],
                    "estimated_hours": 3.0,
                }
            ],
            "assumptions": ["Requests arrive over HTTPS."],
            "open_questions": ["What retention period applies to idempotency keys?"],
        }
    )


class _CountingProvider:
    provider_name = "counting-test"
    model_name = "counting-v1"

    def __init__(self, *, fail_first: bool = False) -> None:
        self.calls = 0
        self._fail_first = fail_first

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        timeout_seconds: float,
    ) -> str:
        del system_prompt, user_prompt, json_schema, timeout_seconds
        self.calls += 1
        if self._fail_first and self.calls == 1:
            raise UpstreamTransientError("Upstream transient failure (HTTP 503)", status_code=503)
        return _sample_result_json(task_title=f"Generated task attempt #{self.calls}")

    async def aclose(self) -> None:
        return None


async def _post_extract(
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/extract", json=payload, headers=headers)


class TestSQLiteIdempotencyStore:
    def test_request_hash_is_canonical_and_sensitive_to_changes(self) -> None:
        req_a = ExtractionRequest.model_validate(
            {
                "spec_text": "  Add idempotency keys to POST /extract.  ",
                "project_context": "FastAPI + SQLite",
            }
        )
        req_b = ExtractionRequest.model_validate(
            {
                "project_context": "FastAPI + SQLite",
                "spec_text": "Add idempotency keys to POST /extract.",
            }
        )
        req_c = ExtractionRequest.model_validate(
            {
                "spec_text": "Add a completely different feature specification.",
                "project_context": "FastAPI + SQLite",
            }
        )

        hash_a = compute_request_hash(req_a)
        hash_b = compute_request_hash(req_b)
        hash_c = compute_request_hash(req_c)

        assert len(hash_a) == 64
        assert hash_a == hash_b
        assert hash_a != hash_c

    def test_db_path_env_configuration_and_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.delenv("IDEMPOTENCY_DB_PATH", raising=False)
        assert get_idempotency_db_path() == Path(DEFAULT_IDEMPOTENCY_DB_PATH)

        custom_db = tmp_path / "nested" / "custom.db"
        monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(custom_db))
        assert get_idempotency_db_path() == custom_db

    def test_save_lookup_conflict_and_duplicate_save_handling(self, tmp_path: Path) -> None:
        db_file = tmp_path / "idempotency.db"
        store = SQLiteIdempotencyStore(db_path=db_file)

        assert store.lookup("key-1", "hash-a") is None

        saved, replayed = store.save(
            idempotency_key="key-1",
            request_hash="hash-a",
            status_code=200,
            response_json='{"status":"ok"}',
        )
        assert replayed is False
        assert saved.idempotency_key == "key-1"
        assert saved.request_hash == "hash-a"
        assert saved.status_code == 200
        assert saved.response_json == '{"status":"ok"}'
        assert saved.created_at

        found = store.lookup("key-1", "hash-a")
        assert found == saved

        with pytest.raises(IdempotencyConflictError, match="key-1"):
            store.lookup("key-1", "hash-b")

        raced_record, raced_replayed = store.save(
            idempotency_key="key-1",
            request_hash="hash-a",
            status_code=200,
            response_json='{"status":"other"}',
        )
        assert raced_replayed is True
        assert raced_record.response_json == '{"status":"ok"}'

        with pytest.raises(IdempotencyConflictError, match="key-1"):
            store.save(
                idempotency_key="key-1",
                request_hash="hash-b",
                status_code=200,
                response_json='{"status":"conflict"}',
            )


def test_extract_without_idempotency_key_runs_normally_without_db_writes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "no-key.db"
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(db_file))
    provider = _CountingProvider()

    async def override_client() -> AsyncIterator[ExtractionClient]:
        yield ExtractionClient(provider=provider)

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            payload = {"spec_text": "Implement webhook signature verification with retries."}
            resp1 = await _post_extract(payload)
            resp2 = await _post_extract(payload)
        finally:
            app.dependency_overrides.clear()

        assert resp1.status_code == 200
        assert resp2.status_code == 200
        assert provider.calls == 2
        assert resp1.json()["meta"]["idempotency_replayed"] is False
        assert resp2.json()["meta"]["idempotency_replayed"] is False
        assert resp1.json()["result"]["tasks"][0]["title"] == "Generated task attempt #1"
        assert resp2.json()["result"]["tasks"][0]["title"] == "Generated task attempt #2"
        assert not db_file.exists()

    asyncio.run(run())


def test_extract_same_key_and_payload_replays_cached_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "replay.db"
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(db_file))
    provider = _CountingProvider()

    async def override_client() -> AsyncIterator[ExtractionClient]:
        yield ExtractionClient(provider=provider)

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            headers = {"Idempotency-Key": "idem-replay-001"}
            first = await _post_extract(
                {
                    "spec_text": "Add idempotent extraction persistence in SQLite.",
                    "project_context": "FastAPI service",
                },
                headers=headers,
            )
            second = await _post_extract(
                {
                    "project_context": "FastAPI service",
                    "spec_text": "  Add idempotent extraction persistence in SQLite.  ",
                },
                headers=headers,
            )
        finally:
            app.dependency_overrides.clear()

        assert first.status_code == 200
        assert second.status_code == 200
        assert provider.calls == 1

        first_body = first.json()
        second_body = second.json()
        assert first_body["meta"]["idempotency_replayed"] is False
        assert second_body["meta"]["idempotency_replayed"] is True
        assert second_body["result"] == first_body["result"]
        assert second_body["meta"]["tiers"] == first_body["meta"]["tiers"]
        assert second_body["meta"]["request_id"] == "idem-replay-001"

        conn = sqlite3.connect(db_file)
        try:
            row = conn.execute(
                """
                SELECT idempotency_key, request_hash, status_code, response_json, created_at
                FROM idempotency_records
                WHERE idempotency_key = ?
                """,
                ("idem-replay-001",),
            ).fetchone()
        finally:
            conn.close()

        assert row is not None
        assert row[0] == "idem-replay-001"
        assert len(row[1]) == 64
        assert row[2] == 200
        assert json.loads(row[3])["result"] == first_body["result"]
        assert row[4]

    asyncio.run(run())


def test_extract_same_key_with_different_payload_returns_409_conflict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "conflict.db"
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(db_file))
    provider = _CountingProvider()

    async def override_client() -> AsyncIterator[ExtractionClient]:
        yield ExtractionClient(provider=provider)

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            headers = {"Idempotency-Key": "idem-conflict-001"}
            first = await _post_extract(
                {"spec_text": "Original specification text for billing webhooks."},
                headers=headers,
            )
            conflict = await _post_extract(
                {"spec_text": "Different specification text reusing the same key."},
                headers=headers,
            )
        finally:
            app.dependency_overrides.clear()

        assert first.status_code == 200
        assert conflict.status_code == 409
        assert provider.calls == 1

        body = conflict.json()
        assert body["error"] == "idempotency_conflict"
        assert "idem-conflict-001" in body["detail"]
        assert "different request payload" in body["detail"]

    asyncio.run(run())


def test_failed_extraction_is_not_cached_and_can_be_retried_with_same_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "retry-after-fail.db"
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(db_file))
    provider = _CountingProvider(fail_first=True)

    async def override_client() -> AsyncIterator[ExtractionClient]:
        yield ExtractionClient(
            provider=provider,
            settings=LLMSettings(max_transport_retries=0, base_backoff_seconds=0.0),
        )

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            headers = {"Idempotency-Key": "idem-retry-after-502"}
            payload = {"spec_text": "Extract tasks reliably after transient upstream outage."}
            failed = await _post_extract(payload, headers=headers)
            succeeded = await _post_extract(payload, headers=headers)
            replayed = await _post_extract(payload, headers=headers)
        finally:
            app.dependency_overrides.clear()

        assert failed.status_code == 502
        assert succeeded.status_code == 200
        assert succeeded.json()["meta"]["idempotency_replayed"] is False
        assert replayed.status_code == 200
        assert replayed.json()["meta"]["idempotency_replayed"] is True
        assert replayed.json()["result"] == succeeded.json()["result"]
        assert provider.calls == 2

    asyncio.run(run())
