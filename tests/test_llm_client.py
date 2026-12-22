"""Unit and integration tests for the LLM retry/repair harness and FastAPI /extract endpoint."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.llm_client import (
    DeadlineExceededError,
    ExtractionClient,
    GeminiRestProvider,
    LLMProvider,
    LLMSettings,
    MissingConfigError,
    MockProvider,
    RetryContext,
    SchemaRepairExhaustedError,
    UpstreamAuthError,
    UpstreamTransientError,
    extract_with_repair,
)
from src.main import app, get_extraction_client


def _valid_extraction_json() -> str:
    return json.dumps(
        {
            "summary": "Add signed webhook verification and idempotent task extraction.",
            "tasks": [
                {
                    "id": "TASK-001",
                    "title": "Verify webhook HMAC signatures",
                    "description": "Validate incoming webhook headers with constant-time HMAC checks.",
                    "priority": "high",
                    "category": "backend",
                    "acceptance_criteria": [
                        "Invalid signatures return HTTP 401",
                        "Missing headers are rejected cleanly",
                    ],
                    "dependencies": [],
                    "estimated_hours": 3.0,
                },
                {
                    "id": "TASK-002",
                    "title": "Add idempotency key persistence",
                    "description": "Persist request hashes keyed by Idempotency-Key in SQLite.",
                    "priority": "medium",
                    "category": "data",
                    "acceptance_criteria": [
                        "Duplicate keys with same payload return cached result",
                    ],
                    "dependencies": ["TASK-001"],
                    "estimated_hours": 2.5,
                },
            ],
            "assumptions": ["Requests arrive over HTTPS behind a reverse proxy."],
            "open_questions": ["What TTL should govern stored idempotency keys?"],
        }
    )


def _gemini_ok_body(text: str) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": text}],
                },
                "finishReason": "STOP",
            }
        ]
    }


def _make_gemini_provider(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    api_key: str = "super-secret-gemini-key",
) -> tuple[GeminiRestProvider, httpx.AsyncClient]:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    provider = GeminiRestProvider(
        api_key=api_key,
        model_name="gemini-2.5-flash",
        http_client=http_client,
    )
    return provider, http_client


async def _post_extract(
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/extract", json=payload, headers=headers)


class _SlowProvider:
    provider_name = "slow-test"
    model_name = "slow-v1"

    def __init__(self, delay_seconds: float) -> None:
        self._delay = delay_seconds
        self.calls = 0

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
        await asyncio.sleep(self._delay)
        return _valid_extraction_json()

    async def aclose(self) -> None:
        return None


def test_happy_path_zero_retries_and_tiers_populated() -> None:
    captured_requests: list[httpx.Request] = []
    secret_key = "secret-gemini-header-only-key"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json=_gemini_ok_body(_valid_extraction_json()))

    async def run() -> None:
        provider, http_client = _make_gemini_provider(handler, api_key=secret_key)
        assert isinstance(provider, LLMProvider)
        try:
            outcome = await extract_with_repair(
                provider=provider,
                spec_text="Add signed webhook verification and idempotent task extraction.",
                request_id="req-happy-001",
            )
        finally:
            await http_client.aclose()

        assert len(captured_requests) == 1
        req = captured_requests[0]
        assert req.headers.get("x-goog-api-key") == secret_key
        assert secret_key not in str(req.url)
        assert "key=" not in str(req.url)
        assert req.url.path.endswith("/models/gemini-2.5-flash:generateContent")

        assert outcome.meta.request_id == "req-happy-001"
        assert outcome.meta.provider == "gemini"
        assert outcome.meta.model == "gemini-2.5-flash"
        assert outcome.meta.mock_mode is False
        assert outcome.meta.telemetry.attempts == 1
        assert outcome.meta.telemetry.transport_retries == 0
        assert outcome.meta.telemetry.schema_repair_retries == 0
        assert outcome.meta.telemetry.deadline_ms == 15_000

        assert outcome.meta.tiers.l1
        assert len(outcome.meta.tiers.l2) == 2
        assert outcome.meta.tiers.l3["task_count"] == 2
        assert outcome.meta.tiers.l3["total_estimated_hours"] == 5.5
        assert outcome.meta.tiers.l3["dependency_graph"] == {
            "TASK-001": [],
            "TASK-002": ["TASK-001"],
        }

    asyncio.run(run())


def test_single_schema_repair_feeds_compact_errors_and_succeeds() -> None:
    seen_prompts: list[str] = []
    retry_events: list[RetryContext] = []

    invalid_payload = json.dumps(
        {
            "summary": "Valid summary for schema repair test.",
            "tasks": [
                {
                    "id": "bad-id",
                    "title": "Fix it",
                    "description": "Short",
                    "acceptance_criteria": [],
                    "unexpected_field": "should-fail",
                }
            ],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["contents"][0]["parts"][0]["text"])
        if len(seen_prompts) == 1:
            return httpx.Response(200, json=_gemini_ok_body(invalid_payload))
        return httpx.Response(200, json=_gemini_ok_body(_valid_extraction_json()))

    async def run() -> None:
        provider, http_client = _make_gemini_provider(handler)
        try:
            outcome = await extract_with_repair(
                provider=provider,
                spec_text="Build webhook signature verification with retries.",
                on_retry=retry_events.append,
            )
        finally:
            await http_client.aclose()

        assert outcome.meta.telemetry.attempts == 2
        assert outcome.meta.telemetry.schema_repair_retries == 1
        assert outcome.meta.telemetry.transport_retries == 0
        assert len(retry_events) == 1
        assert retry_events[0].retry_kind == "schema_repair"

        repair_prompt = seen_prompts[1]
        assert "tasks.0.id" in repair_prompt
        assert "tasks.0.unexpected_field" in repair_prompt
        assert "Traceback" not in repair_prompt
        assert "should-fail" not in repair_prompt

    asyncio.run(run())


def test_single_transport_retry_503_then_200() -> None:
    calls = 0
    sleep_delays: list[float] = []
    retry_events: list[RetryContext] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        del request
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})
        return httpx.Response(200, json=_gemini_ok_body(_valid_extraction_json()))

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    async def run() -> None:
        provider, http_client = _make_gemini_provider(handler)
        try:
            outcome = await extract_with_repair(
                provider=provider,
                spec_text="Build webhook signature verification with retries.",
                base_backoff_seconds=0.5,
                sleep_fn=fake_sleep,
                jitter_fn=lambda lo, hi: (lo + hi) / 2,
                on_retry=retry_events.append,
            )
        finally:
            await http_client.aclose()

        assert calls == 2
        assert len(sleep_delays) == 1
        assert 0.5 <= sleep_delays[0] <= 0.625
        assert len(retry_events) == 1
        assert retry_events[0].retry_kind == "transport"
        assert outcome.meta.telemetry.attempts == 2
        assert outcome.meta.telemetry.transport_retries == 1
        assert outcome.meta.telemetry.schema_repair_retries == 0
        assert outcome.meta.tiers.l1

    asyncio.run(run())


def test_fail_fast_on_401_no_retry_and_no_secret_leak() -> None:
    calls = 0
    sleep_called = False
    secret_key = "top-secret-do-not-leak-401"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        del request
        calls += 1
        return httpx.Response(401, text=f"Unauthorized for {secret_key}")

    async def fake_sleep(delay: float) -> None:
        nonlocal sleep_called
        del delay
        sleep_called = True

    async def run() -> None:
        provider, http_client = _make_gemini_provider(handler, api_key=secret_key)
        try:
            with pytest.raises(UpstreamAuthError) as exc_info:
                await extract_with_repair(
                    provider=provider,
                    spec_text="Build webhook signature verification with retries.",
                    sleep_fn=fake_sleep,
                )
        finally:
            await http_client.aclose()

        assert calls == 1
        assert sleep_called is False
        assert exc_info.value.status_code == 401
        assert secret_key not in str(exc_info.value)

    asyncio.run(run())


def test_endpoint_maps_schema_repair_exhaustion_to_422() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        del request
        calls += 1
        return httpx.Response(200, json=_gemini_ok_body('{"summary": "short", "tasks": []}'))

    async def override_client() -> AsyncIterator[ExtractionClient]:
        provider, http_client = _make_gemini_provider(handler)
        client = ExtractionClient(
            provider=provider,
            settings=LLMSettings(base_backoff_seconds=0.0),
        )
        try:
            yield client
        finally:
            await http_client.aclose()

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            response = await _post_extract(
                {"spec_text": "Build an API endpoint that validates structured task payloads."}
            )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "schema_repair_exhausted"
        assert body["attempts"] == 3  # 1 initial + 2 schema-repair retries
        assert calls == 3
        assert len(body["validation_errors"]) >= 1

    asyncio.run(run())


def test_endpoint_maps_transport_exhaustion_to_502() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        del request
        calls += 1
        return httpx.Response(503, text="service overloaded")

    async def fake_sleep(delay: float) -> None:
        del delay

    async def override_client() -> AsyncIterator[ExtractionClient]:
        provider, http_client = _make_gemini_provider(handler)
        client = ExtractionClient(
            provider=provider,
            settings=LLMSettings(base_backoff_seconds=0.01),
            sleep_fn=fake_sleep,
        )
        try:
            yield client
        finally:
            await http_client.aclose()

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_client
        try:
            response = await _post_extract(
                {"spec_text": "Build an API endpoint that validates structured task payloads."}
            )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 502
        body = response.json()
        assert body["error"] == "upstream_transient_error"
        assert body["attempts"] == 3  # 1 initial + 2 transport retries
        assert calls == 3

    asyncio.run(run())


def test_endpoint_maps_401_to_502_and_deadline_to_504() -> None:
    secret_key = "another-secret-never-in-response"

    def auth_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(401, text=f"Invalid key {secret_key}")

    async def override_auth_client() -> AsyncIterator[ExtractionClient]:
        provider, http_client = _make_gemini_provider(auth_handler, api_key=secret_key)
        client = ExtractionClient(provider=provider)
        try:
            yield client
        finally:
            await http_client.aclose()

    async def override_slow_client() -> AsyncIterator[ExtractionClient]:
        client = ExtractionClient(
            provider=_SlowProvider(delay_seconds=0.2),
            settings=LLMSettings(deadline_seconds=0.03),
        )
        yield client

    async def run() -> None:
        app.dependency_overrides[get_extraction_client] = override_auth_client
        try:
            auth_resp = await _post_extract(
                {"spec_text": "Build an API endpoint that validates structured task payloads."}
            )
        finally:
            app.dependency_overrides.clear()

        assert auth_resp.status_code == 502
        assert auth_resp.json()["error"] == "upstream_auth_error"
        assert secret_key not in auth_resp.text

        app.dependency_overrides[get_extraction_client] = override_slow_client
        try:
            timeout_resp = await _post_extract(
                {"spec_text": "Build an API endpoint that validates structured task payloads."}
            )
        finally:
            app.dependency_overrides.clear()

        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error"] == "deadline_exceeded"

    asyncio.run(run())


def test_mock_mode_true_uses_mock_provider_via_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(tmp_path / "mock-idempotency.db"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = ExtractionClient.from_env()
    assert isinstance(client.provider, MockProvider)

    async def run() -> None:
        response = await _post_extract(
            {"spec_text": "Add idempotent task extraction with strict Pydantic contracts."},
            headers={"Idempotency-Key": "idem-mock-0001"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["meta"]["provider"] == "mock"
        assert body["meta"]["mock_mode"] is True
        assert body["meta"]["request_id"] == "idem-mock-0001"
        assert body["meta"]["telemetry"]["attempts"] == 1
        assert body["meta"]["telemetry"]["transport_retries"] == 0
        assert body["meta"]["telemetry"]["schema_repair_retries"] == 0
        assert body["meta"]["tiers"]["l1"]
        assert len(body["meta"]["tiers"]["l2"]) == 2
        assert body["meta"]["tiers"]["l3"]["task_count"] == 2
        assert len(body["result"]["tasks"]) == 2

    asyncio.run(run())


@pytest.mark.parametrize("mock_env_value", [None, "false", "0", "yes"])
def test_missing_api_key_fails_without_mock_fallback(
    monkeypatch: pytest.MonkeyPatch,
    mock_env_value: str | None,
) -> None:
    if mock_env_value is None:
        monkeypatch.delenv("MOCK_MODE", raising=False)
    else:
        monkeypatch.setenv("MOCK_MODE", mock_env_value)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingConfigError):
        ExtractionClient.from_env()

    async def run() -> None:
        response = await _post_extract(
            {"spec_text": "Add idempotent task extraction with strict Pydantic contracts."}
        )
        assert response.status_code == 502
        body = response.json()
        assert body["error"] == "missing_config"

    asyncio.run(run())


def test_direct_unit_errors_for_exhaustion_and_deadline() -> None:
    async def run() -> None:
        slow = _SlowProvider(delay_seconds=0.2)
        with pytest.raises(DeadlineExceededError):
            await extract_with_repair(
                provider=slow,
                spec_text="Build a deadline-enforced extraction pipeline.",
                deadline_seconds=0.03,
            )

        bad_provider, http_client = _make_gemini_provider(
            lambda _req: httpx.Response(200, json=_gemini_ok_body("not-json-at-all"))
        )
        try:
            with pytest.raises(SchemaRepairExhaustedError) as schema_exc:
                await extract_with_repair(
                    provider=bad_provider,
                    spec_text="Build a deadline-enforced extraction pipeline.",
                )
        finally:
            await http_client.aclose()

        assert schema_exc.value.attempts == 3
        assert len(schema_exc.value.validation_errors) >= 1

        transient_provider, http_client_2 = _make_gemini_provider(
            lambda _req: httpx.Response(429, text="rate limited")
        )
        try:
            with pytest.raises(UpstreamTransientError) as transient_exc:
                await extract_with_repair(
                    provider=transient_provider,
                    spec_text="Build a deadline-enforced extraction pipeline.",
                    base_backoff_seconds=0.0,
                )
        finally:
            await http_client_2.aclose()

        assert transient_exc.value.attempts == 3
        assert transient_exc.value.status_code == 429

    asyncio.run(run())
