"""Automated evaluation harness and CLI runner for POST /extract and extract_with_repair()."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.idempotency import SQLiteIdempotencyStore
from src.llm_client import (
    DEFAULT_DEADLINE_SECONDS,
    ExtractionClient,
    GeminiRestProvider,
    LLMSettings,
    RetryContext,
)
from src.main import ExtractionResponse, app, get_extraction_client, get_idempotency_store

ExpectedOutcome = Literal["ok", "repaired", "422", "502", "504"]
ReliabilityGrade = Literal["clean", "repaired", "degraded"]
EvalMode = Literal["offline-mock", "live"]

DEFAULT_CASES_PATH = Path("tests/evals/cases.jsonl")
EVAL_DUMMY_API_KEY = "eval-dummy-api-key-never-leak-98765"


class ProviderScriptStep(BaseModel):
    """Single deterministic upstream HTTP response step for offline-mock replay."""

    model_config = ConfigDict(extra="forbid")

    status_code: int = Field(default=200, ge=100, le=599)
    content: dict[str, Any] | str | None = None
    raw_body: str | None = None
    error_text: str | None = None
    delay_seconds: float = Field(default=0.0, ge=0.0)


class EvalCase(BaseModel):
    """Single golden evaluation record loaded from JSONL."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    expected_outcome: ExpectedOutcome
    input_payload: dict[str, Any]
    provider_script: list[ProviderScriptStep] = Field(default_factory=list)
    assert_no_secrets: bool = True
    forbidden_substrings: list[str] = Field(default_factory=list)
    deadline_seconds: float = Field(default=DEFAULT_DEADLINE_SECONDS, gt=0.0)


class EvalCaseResult(BaseModel):
    """Per-case execution outcome, telemetry, and secret-safety audit."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    expected_outcome: ExpectedOutcome
    actual_outcome: str
    http_status: int
    passed: bool
    schema_valid: bool
    reliability_grade: ReliabilityGrade
    attempts: int
    schema_repairs: int
    transport_retries: int
    latency_ms: float
    secret_leak_detected: bool
    failure_reasons: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """Aggregate evaluation metrics and threshold verdict."""

    model_config = ConfigDict(extra="forbid")

    mode: EvalMode
    total_cases: int
    passed_cases: int
    failed_cases: int
    expected_success_cases: int
    schema_valid_cases: int
    schema_validity_rate: float
    pass_rate: float
    reliability_grades: dict[ReliabilityGrade, int]
    total_schema_repairs: int
    mean_schema_repairs: float
    total_transport_retries: int
    mean_transport_retries: float
    latency_ms_p50: float
    latency_ms_p95: float
    min_pass_rate: float
    min_schema_validity_rate: float
    thresholds_passed: bool


class EvalReport(BaseModel):
    """Full machine-readable evaluation report."""

    model_config = ConfigDict(extra="forbid")

    summary: EvalSummary
    results: list[EvalCaseResult]


class _LogCaptureHandler(logging.Handler):
    """In-memory logging handler used to inspect emitted logs for secret leakage."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load and validate JSONL evaluation cases, enforcing unique case IDs."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            try:
                case = EvalCase.model_validate(data)
            except ValidationError as exc:
                raise ValueError(f"Invalid eval case on line {line_no} of {path}: {exc}") from exc
            if case.id in seen_ids:
                raise ValueError(f"Duplicate eval case id '{case.id}' on line {line_no} of {path}")
            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise ValueError(f"Evaluation dataset {path} contains no cases")
    return cases


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute nearest-rank percentile (e.g., 50 or 95) rounded to 3 decimal places."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return round(ordered[index], 3)


def _build_gemini_envelope(content: dict[str, Any] | str) -> dict[str, Any]:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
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


def _check_secret_leakage(
    *,
    forbidden: list[str],
    response_text: str,
    repair_history: Any,
    log_messages: list[str],
    request_urls: list[str],
) -> list[str]:
    leaked: list[str] = []
    repair_history_text = json.dumps(repair_history, ensure_ascii=False) if repair_history else ""
    logs_text = "\n".join(log_messages)
    urls_text = "\n".join(request_urls)

    for token in forbidden:
        if not token:
            continue
        if token in response_text:
            leaked.append(f"secret leaked in HTTP response body ({token[:6]}...)")
        if token in repair_history_text:
            leaked.append(f"secret leaked in L3 repair_history ({token[:6]}...)")
        if token in logs_text:
            leaked.append(f"secret leaked in logs ({token[:6]}...)")
        if token in urls_text:
            leaked.append(f"secret leaked in upstream request URL ({token[:6]}...)")
    return leaked


async def _noop_sleep(delay: float) -> None:
    del delay


async def _run_single_case(
    *,
    case: EvalCase,
    mode: EvalMode,
    store: SQLiteIdempotencyStore,
) -> EvalCaseResult:
    retry_events: list[RetryContext] = []
    request_urls: list[str] = []
    provider_calls = 0

    log_handler = _LogCaptureHandler()
    root_logger = logging.getLogger()
    root_logger.addHandler(log_handler)

    async def override_offline_client() -> AsyncIterator[ExtractionClient]:
        script = list(case.provider_script)

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal provider_calls
            request_urls.append(str(request.url))
            step_index = provider_calls
            provider_calls += 1

            if not script:
                return httpx.Response(500, text="provider_script unexpectedly invoked when empty")
            step = script[min(step_index, len(script) - 1)]
            if step.delay_seconds > 0:
                await asyncio.sleep(step.delay_seconds)
            if step.status_code != 200:
                return httpx.Response(step.status_code, text=step.error_text or "upstream error")
            if step.raw_body is not None:
                return httpx.Response(200, text=step.raw_body)
            content = step.content if step.content is not None else "{}"
            return httpx.Response(200, json=_build_gemini_envelope(content))

        mock_transport = httpx.MockTransport(mock_handler)
        http_client = httpx.AsyncClient(transport=mock_transport)
        provider = GeminiRestProvider(
            api_key=EVAL_DUMMY_API_KEY,
            model_name="gemini-2.5-flash",
            http_client=http_client,
        )
        client = ExtractionClient(
            provider=provider,
            settings=LLMSettings(
                provider="gemini",
                model="gemini-2.5-flash",
                deadline_seconds=case.deadline_seconds,
                base_backoff_seconds=0.0,
            ),
            on_retry=retry_events.append,
            sleep_fn=_noop_sleep,
        )
        try:
            yield client
        finally:
            await http_client.aclose()

    async def override_live_client() -> AsyncIterator[ExtractionClient]:
        client = ExtractionClient.from_env(on_retry=retry_events.append)
        try:
            yield client
        finally:
            await client.aclose()

    def override_store() -> SQLiteIdempotencyStore:
        return store

    started = time.perf_counter()
    try:
        app.dependency_overrides[get_extraction_client] = (
            override_offline_client if mode == "offline-mock" else override_live_client
        )
        app.dependency_overrides[get_idempotency_store] = override_store
        asgi_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi_transport, base_url="http://eval") as client:
            response = await client.post("/extract", json=case.input_payload)
    finally:
        app.dependency_overrides.clear()
        root_logger.removeHandler(log_handler)

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    http_status = response.status_code
    response_text = response.text

    schema_repairs = sum(1 for evt in retry_events if evt.retry_kind == "schema_repair")
    transport_retries = sum(1 for evt in retry_events if evt.retry_kind == "transport")
    attempts = provider_calls
    schema_valid = False
    repair_history: Any = None
    failure_reasons: list[str] = []

    if http_status == 200:
        try:
            parsed = ExtractionResponse.model_validate_json(response_text)
            schema_valid = True
            attempts = parsed.meta.telemetry.attempts
            schema_repairs = parsed.meta.telemetry.schema_repair_retries
            transport_retries = parsed.meta.telemetry.transport_retries
            repair_history = parsed.meta.tiers.l3.get("repair_history", [])
        except ValidationError as exc:
            failure_reasons.append(f"response failed ExtractionResponse validation: {exc}")

        if schema_valid:
            actual_outcome = "repaired" if schema_repairs > 0 else "ok"
            reliability_grade: ReliabilityGrade = (
                "clean" if (schema_repairs == 0 and transport_retries == 0) else "repaired"
            )
        else:
            actual_outcome = "invalid_200"
            reliability_grade = "degraded"
    else:
        actual_outcome = str(http_status)
        reliability_grade = "degraded"

    if actual_outcome != case.expected_outcome:
        failure_reasons.append(
            f"expected outcome '{case.expected_outcome}', got '{actual_outcome}' (HTTP {http_status})"
        )

    if case.expected_outcome in ("ok", "repaired") and not schema_valid:
        failure_reasons.append("expected valid TaskExtractionResult schema on success")

    secret_leak_detected = False
    if case.assert_no_secrets:
        forbidden = list(case.forbidden_substrings)
        if mode == "offline-mock":
            forbidden.append(EVAL_DUMMY_API_KEY)
        leaks = _check_secret_leakage(
            forbidden=forbidden,
            response_text=response_text,
            repair_history=repair_history,
            log_messages=log_handler.messages,
            request_urls=request_urls,
        )
        if leaks:
            secret_leak_detected = True
            failure_reasons.extend(leaks)

    return EvalCaseResult(
        id=case.id,
        category=case.category,
        expected_outcome=case.expected_outcome,
        actual_outcome=actual_outcome,
        http_status=http_status,
        passed=not failure_reasons,
        schema_valid=schema_valid,
        reliability_grade=reliability_grade,
        attempts=attempts,
        schema_repairs=schema_repairs,
        transport_retries=transport_retries,
        latency_ms=latency_ms,
        secret_leak_detected=secret_leak_detected,
        failure_reasons=failure_reasons,
    )


async def run_eval_suite(
    *,
    cases: Sequence[EvalCase],
    mode: EvalMode = "offline-mock",
    min_pass_rate: float = 1.0,
    min_schema_validity_rate: float = 1.0,
) -> EvalReport:
    """Run all evaluation cases and compute aggregate reliability and latency metrics."""
    results: list[EvalCaseResult] = []

    with tempfile.TemporaryDirectory(prefix="eval-idempotency-") as tmp_dir:
        store = SQLiteIdempotencyStore(db_path=Path(tmp_dir) / "eval-idempotency.db")
        for case in cases:
            result = await _run_single_case(case=case, mode=mode, store=store)
            results.append(result)

    total_cases = len(results)
    passed_cases = sum(1 for item in results if item.passed)
    failed_cases = total_cases - passed_cases

    expected_success = [item for item in results if item.expected_outcome in ("ok", "repaired")]
    expected_success_cases = len(expected_success)
    schema_valid_cases = sum(1 for item in expected_success if item.schema_valid)

    pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    schema_validity_rate = (
        round(schema_valid_cases / expected_success_cases, 4) if expected_success_cases else 1.0
    )

    reliability_grades: dict[ReliabilityGrade, int] = {
        "clean": sum(1 for item in results if item.reliability_grade == "clean"),
        "repaired": sum(1 for item in results if item.reliability_grade == "repaired"),
        "degraded": sum(1 for item in results if item.reliability_grade == "degraded"),
    }

    total_schema_repairs = sum(item.schema_repairs for item in results)
    total_transport_retries = sum(item.transport_retries for item in results)
    mean_schema_repairs = round(total_schema_repairs / total_cases, 4) if total_cases else 0.0
    mean_transport_retries = round(total_transport_retries / total_cases, 4) if total_cases else 0.0

    latencies = [item.latency_ms for item in results]
    latency_p50 = compute_percentile(latencies, 50.0)
    latency_p95 = compute_percentile(latencies, 95.0)

    thresholds_passed = (
        pass_rate >= min_pass_rate and schema_validity_rate >= min_schema_validity_rate
    )

    summary = EvalSummary(
        mode=mode,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        expected_success_cases=expected_success_cases,
        schema_valid_cases=schema_valid_cases,
        schema_validity_rate=schema_validity_rate,
        pass_rate=pass_rate,
        reliability_grades=reliability_grades,
        total_schema_repairs=total_schema_repairs,
        mean_schema_repairs=mean_schema_repairs,
        total_transport_retries=total_transport_retries,
        mean_transport_retries=mean_transport_retries,
        latency_ms_p50=latency_p50,
        latency_ms_p95=latency_p95,
        min_pass_rate=min_pass_rate,
        min_schema_validity_rate=min_schema_validity_rate,
        thresholds_passed=thresholds_passed,
    )
    return EvalReport(summary=summary, results=results)


def format_report_table(report: EvalReport) -> str:
    """Format an `EvalReport` as a concise human-readable terminal table."""
    lines: list[str] = []
    header = (
        f"{'CASE ID':<36} {'CATEGORY':<24} {'EXP':<9} {'GOT':<9} "
        f"{'GRADE':<9} {'REP':>3} {'RET':>3} {'MS':>7} {'PASS':<4}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        lines.append(
            f"{item.id:<36} {item.category:<24} {item.expected_outcome:<9} "
            f"{item.actual_outcome:<9} {item.reliability_grade:<9} "
            f"{item.schema_repairs:>3} {item.transport_retries:>3} "
            f"{item.latency_ms:>7.2f} {status:<4}"
        )
        for reason in item.failure_reasons:
            lines.append(f"  ! {reason}")

    s = report.summary
    lines.append("-" * len(header))
    lines.append(
        f"Summary ({s.mode}): total={s.total_cases} | passed={s.passed_cases} | "
        f"pass_rate={s.pass_rate:.2%} | schema_validity_rate={s.schema_validity_rate:.2%} "
        f"({s.schema_valid_cases}/{s.expected_success_cases})"
    )
    lines.append(
        f"Reliability grades: clean={s.reliability_grades['clean']}, "
        f"repaired={s.reliability_grades['repaired']}, "
        f"degraded={s.reliability_grades['degraded']}"
    )
    lines.append(
        f"Schema repairs: total={s.total_schema_repairs}, mean={s.mean_schema_repairs:.3f} | "
        f"Transport retries: total={s.total_transport_retries}, mean={s.mean_transport_retries:.3f}"
    )
    lines.append(
        f"Latency (ms): p50={s.latency_ms_p50:.2f}, p95={s.latency_ms_p95:.2f} | "
        f"Thresholds: pass>={s.min_pass_rate:.2%}, schema>={s.min_schema_validity_rate:.2%} "
        f"-> {'PASS' if s.thresholds_passed else 'FAIL'}"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run automated evaluation cases against POST /extract and extract_with_repair()."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to JSONL evaluation cases (default: tests/evals/cases.jsonl).",
    )
    parser.add_argument(
        "--mode",
        choices=("offline-mock", "live"),
        default="offline-mock",
        help="Execution mode: deterministic offline-mock (default) or live provider.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout report format (default: table).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the JSON evaluation report (e.g., artifacts/eval_report.json).",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=1.0,
        help="Minimum required pass_rate in [0.0, 1.0] (default: 1.0).",
    )
    parser.add_argument(
        "--min-schema-validity-rate",
        type=float,
        default=1.0,
        help="Minimum required schema_validity_rate in [0.0, 1.0] (default: 1.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on threshold pass and 1 on threshold failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cases = load_eval_cases(args.cases)
    report = asyncio.run(
        run_eval_suite(
            cases=cases,
            mode=args.mode,
            min_pass_rate=args.min_pass_rate,
            min_schema_validity_rate=args.min_schema_validity_rate,
        )
    )

    report_json = report.model_dump_json(indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report_json + "\n", encoding="utf-8")

    if args.format == "json":
        print(report_json)
    else:
        print(format_report_table(report))

    return 0 if report.summary.thresholds_passed else 1


if __name__ == "__main__":
    sys.exit(main())
