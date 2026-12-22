"""Production-ready structured LLM extraction harness with bounded retries and schema repair."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.schemas import ExtractionRequest, TaskExtractionResult

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_DEADLINE_SECONDS = 15.0
DEFAULT_MAX_TRANSPORT_RETRIES = 2
DEFAULT_MAX_SCHEMA_RETRIES = 2
DEFAULT_BASE_BACKOFF_SECONDS = 0.5
DEFAULT_MAX_BACKOFF_SECONDS = 4.0

SYSTEM_PROMPT = (
    "You are a senior software architect converting messy feature requests and technical "
    "specifications into a strict, actionable JSON task breakdown. "
    "Return ONLY valid JSON matching the provided JSON Schema. Do not wrap output in markdown "
    "fences or add commentary. Ensure all task IDs are unique uppercase identifiers "
    "(e.g., TASK-001) and every dependency references a task ID present in the same response."
)


class LLMClientError(Exception):
    """Base secret-safe exception for LLM extraction client failures."""


class MissingConfigError(LLMClientError):
    """Raised when required provider configuration or credentials are missing."""


class UpstreamAuthError(LLMClientError):
    """Raised on non-retryable upstream authentication/authorization failures (401/403)."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class UpstreamTransientError(LLMClientError):
    """Raised on retryable upstream transport failures (429, 5xx, timeouts, network errors)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


class SchemaRepairExhaustedError(LLMClientError):
    """Raised when model output fails Pydantic validation after all repair retries."""

    def __init__(
        self,
        message: str,
        *,
        validation_errors: list[str],
        attempts: int,
    ) -> None:
        super().__init__(message)
        self.validation_errors = validation_errors
        self.attempts = attempts


class DeadlineExceededError(LLMClientError):
    """Raised when extraction exceeds the configured wall-clock deadline."""

    def __init__(self, message: str, *, deadline_seconds: float, attempts: int = 0) -> None:
        super().__init__(message)
        self.deadline_seconds = deadline_seconds
        self.attempts = attempts


class ExtractionTelemetry(BaseModel):
    """Execution metrics recorded for a single extraction run."""

    model_config = ConfigDict(extra="forbid")

    attempts: int = Field(..., ge=1)
    transport_retries: int = Field(default=0, ge=0)
    schema_repair_retries: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(..., ge=0)
    deadline_ms: int = Field(..., gt=0)


class ResponseTiers(BaseModel):
    """Progressive disclosure views (L1 compact, L2 scannable, L3 detailed) of extracted tasks."""

    model_config = ConfigDict(extra="forbid")

    l1: str = Field(..., min_length=1, description="Single-line executive summary.")
    l2: list[str] = Field(
        ...,
        min_length=1,
        description="Scannable task bullet list with priority and category.",
    )
    l3: dict[str, Any] = Field(
        ...,
        description="Full structured breakdown including task details and dependency graph.",
    )


class ExtractionMeta(BaseModel):
    """Metadata, execution telemetry, and tiered summaries for an extraction response."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    mock_mode: bool = False
    idempotency_replayed: bool = False
    telemetry: ExtractionTelemetry
    tiers: ResponseTiers


class ExtractionOutcome(BaseModel):
    """Validated extraction output paired with execution metadata and tiers."""

    model_config = ConfigDict(extra="forbid")

    result: TaskExtractionResult
    meta: ExtractionMeta


@dataclass(frozen=True, slots=True)
class RetryContext:
    """Metadata emitted to retry hooks before retrying a failed attempt."""

    attempt: int
    retry_kind: str
    reason: str
    delay_seconds: float


RetryHook = Callable[[RetryContext], None]
SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]
JitterFn = Callable[[float, float], float]


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Runtime settings loaded from environment variables without hardcoded secrets."""

    provider: str = "gemini"
    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_GEMINI_MODEL
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL
    mock_mode: bool = False
    deadline_seconds: float = DEFAULT_DEADLINE_SECONDS
    max_transport_retries: int = DEFAULT_MAX_TRANSPORT_RETRIES
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS

    @classmethod
    def from_env(cls) -> LLMSettings:
        """Load runtime configuration from environment variables.

        `MOCK_MODE` is strictly enabled only when set to `"true"` (case-insensitive).
        """
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        api_key = (os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip() or None
        model = os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        base_url = (
            os.getenv("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
            or DEFAULT_GEMINI_BASE_URL
        )
        mock_mode = os.getenv("MOCK_MODE", "false").strip().lower() == "true"

        return cls(
            provider=provider,
            api_key=api_key,
            model=model,
            gemini_base_url=base_url,
            mock_mode=mock_mode,
        )


@runtime_checkable
class LLMProvider(Protocol):
    """Provider protocol for single-attempt structured JSON generation."""

    provider_name: str
    model_name: str

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        timeout_seconds: float,
    ) -> str:
        """Invoke the backing LLM once and return raw JSON text."""
        ...

    async def aclose(self) -> None:
        """Release any underlying network resources."""
        ...


class GeminiRestProvider:
    """Direct REST provider for Gemini `generateContent` using `httpx.AsyncClient`.

    Authenticates strictly via the `x-goog-api-key` HTTP header and never places
    credentials in request URLs or exception messages.
    """

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = DEFAULT_GEMINI_MODEL,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise MissingConfigError("LLM_API_KEY is required for GeminiRestProvider")
        self._api_key = cleaned_key
        self.model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient()

    def __repr__(self) -> str:
        return f"GeminiRestProvider(model_name={self.model_name!r}, base_url={self._base_url!r})"

    async def aclose(self) -> None:
        """Close the owned `httpx.AsyncClient` instance."""
        if self._owns_client:
            await self._http.aclose()

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        timeout_seconds: float,
    ) -> str:
        """Call Gemini REST `generateContent` expecting JSON conforming to `json_schema`."""
        endpoint = f"{self._base_url}/models/{self.model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: dict[str, Any] = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": json_schema,
                "temperature": 0.1,
            },
        }

        try:
            response = await self._http.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=max(timeout_seconds, 0.01),
            )
        except httpx.TimeoutException as exc:
            raise UpstreamTransientError("Upstream Gemini request timed out") from exc
        except httpx.HTTPError as exc:
            raise UpstreamTransientError("Upstream Gemini transport error occurred") from exc

        status_code = response.status_code
        if status_code in (401, 403):
            raise UpstreamAuthError(
                f"Upstream Gemini authentication failed (HTTP {status_code})",
                status_code=status_code,
            )
        if status_code in (408, 429) or status_code >= 500:
            raise UpstreamTransientError(
                f"Upstream Gemini transient failure (HTTP {status_code})",
                status_code=status_code,
            )
        if status_code >= 400:
            raise LLMClientError(f"Upstream Gemini rejected request (HTTP {status_code})")

        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamTransientError(
                "Upstream Gemini returned a non-JSON response envelope"
            ) from exc

        return self._extract_candidate_text(body)

    @staticmethod
    def _extract_candidate_text(body: Any) -> str:
        if not isinstance(body, dict):
            raise UpstreamTransientError("Upstream Gemini returned an invalid response envelope")
        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise UpstreamTransientError("Upstream Gemini response contained no candidates")
        first = candidates[0]
        if not isinstance(first, dict):
            raise UpstreamTransientError("Upstream Gemini candidate payload was malformed")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise UpstreamTransientError("Upstream Gemini candidate contained no content parts")
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        combined = "".join(texts).strip()
        if not combined:
            raise UpstreamTransientError("Upstream Gemini returned empty text output")
        return combined


class MockProvider:
    """Deterministic local provider used exclusively when `MOCK_MODE=true`."""

    provider_name = "mock"

    def __init__(self, *, model_name: str = "mock-deterministic-v1") -> None:
        self.model_name = model_name

    async def aclose(self) -> None:
        """No-op cleanup for the mock provider."""

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        timeout_seconds: float,
    ) -> str:
        """Return a deterministic valid `TaskExtractionResult` JSON string."""
        del system_prompt, json_schema, timeout_seconds
        first_line = next(
            (line.strip() for line in user_prompt.splitlines() if line.strip()),
            "Structured feature specification",
        )[:100]
        payload = {
            "summary": f"Deterministic mock breakdown for: {first_line}",
            "tasks": [
                {
                    "id": "TASK-001",
                    "title": "Define strict request and output contracts",
                    "description": (
                        "Model all incoming specification fields and extracted task outputs "
                        "with strict Pydantic v2 validation rules."
                    ),
                    "priority": "high",
                    "category": "backend",
                    "acceptance_criteria": [
                        "Rejects unexpected keys and malformed task identifiers",
                        "Validates task dependency graph invariants",
                    ],
                    "dependencies": [],
                    "estimated_hours": 2.0,
                },
                {
                    "id": "TASK-002",
                    "title": "Add automated contract verification tests",
                    "description": (
                        "Verify valid payloads, transient retries, and schema-repair edge "
                        "cases with deterministic unit tests."
                    ),
                    "priority": "medium",
                    "category": "testing",
                    "acceptance_criteria": [
                        "Unit tests cover happy path, retries, and exhaustion errors",
                    ],
                    "dependencies": ["TASK-001"],
                    "estimated_hours": 1.5,
                },
            ],
            "assumptions": [
                "MOCK_MODE=true is explicitly enabled for local development or testing.",
            ],
            "open_questions": [
                "Which production model and latency SLA should govern live extraction?",
            ],
        }
        return json.dumps(payload)


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password)\s*[:=]\s*\S+"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)


def redact_secrets(text: str) -> str:
    """Scrub common API keys, bearer tokens, credentials, and email PII from text."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def build_response_tiers(
    result: TaskExtractionResult,
    *,
    repair_history: list[dict[str, Any]] | None = None,
) -> ResponseTiers:
    """Derive L1/L2/L3 progressive-disclosure tiers from a validated extraction result."""
    priority_counts: dict[str, int] = {}
    total_hours = 0.0
    has_estimates = False

    for task in result.tasks:
        key = task.priority.value
        priority_counts[key] = priority_counts.get(key, 0) + 1
        if task.estimated_hours is not None:
            total_hours += task.estimated_hours
            has_estimates = True

    priority_summary = ", ".join(f"{name}={count}" for name, count in priority_counts.items())
    l1 = f"{result.summary} ({len(result.tasks)} task(s); {priority_summary})"

    l2 = [
        f"[{task.priority.value.upper()}] {task.id}: {task.title} ({task.category.value})"
        for task in result.tasks
    ]

    l3: dict[str, Any] = {
        "summary": result.summary,
        "task_count": len(result.tasks),
        "total_estimated_hours": round(total_hours, 2) if has_estimates else None,
        "dependency_graph": {task.id: list(task.dependencies) for task in result.tasks},
        "tasks": [task.model_dump(mode="json") for task in result.tasks],
        "assumptions": list(result.assumptions),
        "open_questions": list(result.open_questions),
        "repair_history": list(repair_history or []),
    }

    return ResponseTiers(l1=l1, l2=l2, l3=l3)


def format_compact_validation_errors(
    exc: ValidationError,
    *,
    max_errors: int = 8,
) -> list[str]:
    """Extract compact, secret-safe validation error lines suitable for repair prompts."""
    lines: list[str] = []
    for err in exc.errors(include_url=False, include_input=False)[:max_errors]:
        loc_parts = err.get("loc", ())
        loc = ".".join(str(part) for part in loc_parts) if loc_parts else "<root>"
        msg = redact_secrets(str(err.get("msg", "validation error")))
        err_type = str(err.get("type", ""))
        lines.append(f"{loc}: {msg} ({err_type})" if err_type else f"{loc}: {msg}")
    return lines or ["<root>: invalid JSON payload"]


def _build_initial_prompt(spec_text: str, project_context: str | None) -> str:
    sections = [f"Feature / Specification:\n{spec_text}"]
    if project_context:
        sections.append(f"Project Context:\n{project_context}")
    sections.append("Extract structured engineering tasks as valid JSON matching the schema.")
    return "\n\n".join(sections)


def _build_repair_prompt(base_prompt: str, validation_errors: list[str]) -> str:
    bullet_list = "\n".join(f"- {item}" for item in validation_errors)
    return (
        f"{base_prompt}\n\n"
        "Your previous JSON output failed Pydantic schema validation. "
        "Fix ONLY the following validation errors and return valid JSON with no extra keys:\n"
        f"{bullet_list}"
    )


async def extract_with_repair(
    *,
    provider: LLMProvider,
    spec_text: str,
    project_context: str | None = None,
    request_id: str | None = None,
    mock_mode: bool = False,
    deadline_seconds: float = DEFAULT_DEADLINE_SECONDS,
    max_transport_retries: int = DEFAULT_MAX_TRANSPORT_RETRIES,
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    on_retry: RetryHook | None = None,
    sleep_fn: SleepFn = asyncio.sleep,
    clock_fn: ClockFn = time.monotonic,
    jitter_fn: JitterFn = random.uniform,
) -> ExtractionOutcome:
    """Execute structured task extraction with deadline, transport retries, and schema repair.

    - Enforces a total wall-clock `deadline_seconds` (default 15s).
    - Retries transient upstream errors (429/5xx/timeouts) up to `max_transport_retries`
      (default 2) with exponential backoff + jitter; fails fast on 401/403.
    - Retries Pydantic validation errors up to `max_schema_retries` (default 2) by
      feeding back only compact validation errors.
    """
    started_at = clock_fn()
    deadline_at = started_at + deadline_seconds
    effective_request_id = request_id or f"req-{uuid4().hex[:12]}"
    json_schema = TaskExtractionResult.model_json_schema()
    base_prompt = _build_initial_prompt(spec_text, project_context)
    current_prompt = base_prompt

    attempts = 0
    transport_retries = 0
    schema_repair_retries = 0
    repair_history: list[dict[str, Any]] = []

    while True:
        remaining = deadline_at - clock_fn()
        if remaining <= 0:
            raise DeadlineExceededError(
                f"Extraction exceeded {deadline_seconds:.1f}s wall-clock deadline",
                deadline_seconds=deadline_seconds,
                attempts=attempts,
            )

        attempts += 1
        try:
            raw_output = await asyncio.wait_for(
                provider.generate_json(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=current_prompt,
                    json_schema=json_schema,
                    timeout_seconds=remaining,
                ),
                timeout=remaining,
            )
        except UpstreamAuthError:
            raise
        except TimeoutError as exc:
            if clock_fn() >= deadline_at:
                raise DeadlineExceededError(
                    f"Extraction exceeded {deadline_seconds:.1f}s wall-clock deadline",
                    deadline_seconds=deadline_seconds,
                    attempts=attempts,
                ) from exc
            transient_exc = UpstreamTransientError(
                "Upstream LLM call timed out",
                attempts=attempts,
            )
            if transport_retries >= max_transport_retries:
                raise transient_exc from exc
            transport_retries += 1
            delay = _compute_backoff_with_jitter(
                retry_number=transport_retries,
                base_backoff_seconds=base_backoff_seconds,
                max_backoff_seconds=max_backoff_seconds,
                jitter_fn=jitter_fn,
            )
            _ensure_within_deadline(
                delay=delay,
                deadline_at=deadline_at,
                deadline_seconds=deadline_seconds,
                attempts=attempts,
                clock_fn=clock_fn,
            )
            safe_reason = redact_secrets(str(transient_exc))
            repair_history.append(
                {
                    "attempt": attempts,
                    "kind": "transport",
                    "reason": safe_reason,
                }
            )
            if on_retry is not None:
                on_retry(
                    RetryContext(
                        attempt=attempts,
                        retry_kind="transport",
                        reason=safe_reason,
                        delay_seconds=delay,
                    )
                )
            await sleep_fn(delay)
            continue
        except UpstreamTransientError as exc:
            if transport_retries >= max_transport_retries:
                raise UpstreamTransientError(
                    f"{exc} after {attempts} attempt(s)",
                    status_code=exc.status_code,
                    attempts=attempts,
                ) from exc
            transport_retries += 1
            delay = _compute_backoff_with_jitter(
                retry_number=transport_retries,
                base_backoff_seconds=base_backoff_seconds,
                max_backoff_seconds=max_backoff_seconds,
                jitter_fn=jitter_fn,
            )
            _ensure_within_deadline(
                delay=delay,
                deadline_at=deadline_at,
                deadline_seconds=deadline_seconds,
                attempts=attempts,
                clock_fn=clock_fn,
            )
            safe_reason = redact_secrets(str(exc))
            repair_history.append(
                {
                    "attempt": attempts,
                    "kind": "transport",
                    "reason": safe_reason,
                }
            )
            if on_retry is not None:
                on_retry(
                    RetryContext(
                        attempt=attempts,
                        retry_kind="transport",
                        reason=safe_reason,
                        delay_seconds=delay,
                    )
                )
            await sleep_fn(delay)
            continue

        try:
            validated = TaskExtractionResult.model_validate_json(raw_output)
        except ValidationError as exc:
            compact_errors = format_compact_validation_errors(exc)
            if schema_repair_retries >= max_schema_retries:
                raise SchemaRepairExhaustedError(
                    f"Schema validation failed after {schema_repair_retries} repair retry(ies)",
                    validation_errors=compact_errors,
                    attempts=attempts,
                ) from exc
            schema_repair_retries += 1
            repair_history.append(
                {
                    "attempt": attempts,
                    "kind": "schema_repair",
                    "errors": list(compact_errors),
                }
            )
            current_prompt = _build_repair_prompt(base_prompt, compact_errors)
            if on_retry is not None:
                on_retry(
                    RetryContext(
                        attempt=attempts,
                        retry_kind="schema_repair",
                        reason="; ".join(compact_errors[:3]),
                        delay_seconds=0.0,
                    )
                )
            continue

        elapsed_ms = max(0, int((clock_fn() - started_at) * 1000))
        telemetry = ExtractionTelemetry(
            attempts=attempts,
            transport_retries=transport_retries,
            schema_repair_retries=schema_repair_retries,
            elapsed_ms=elapsed_ms,
            deadline_ms=int(deadline_seconds * 1000),
        )
        tiers = build_response_tiers(validated, repair_history=repair_history)
        meta = ExtractionMeta(
            request_id=effective_request_id,
            provider=provider.provider_name,
            model=provider.model_name,
            mock_mode=mock_mode,
            telemetry=telemetry,
            tiers=tiers,
        )
        return ExtractionOutcome(result=validated, meta=meta)


def _compute_backoff_with_jitter(
    *,
    retry_number: int,
    base_backoff_seconds: float,
    max_backoff_seconds: float,
    jitter_fn: JitterFn,
) -> float:
    if base_backoff_seconds <= 0:
        return 0.0
    exponential = min(base_backoff_seconds * (2 ** (retry_number - 1)), max_backoff_seconds)
    jitter = max(0.0, jitter_fn(0.0, exponential * 0.25))
    return min(exponential + jitter, max_backoff_seconds)


def _ensure_within_deadline(
    *,
    delay: float,
    deadline_at: float,
    deadline_seconds: float,
    attempts: int,
    clock_fn: ClockFn,
) -> None:
    remaining = deadline_at - clock_fn()
    if remaining <= 0 or delay >= remaining:
        raise DeadlineExceededError(
            f"Extraction exceeded {deadline_seconds:.1f}s wall-clock deadline during retry backoff",
            deadline_seconds=deadline_seconds,
            attempts=attempts,
        )


class ExtractionClient:
    """High-level injectable extraction client wrapping an `LLMProvider` and settings."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        settings: LLMSettings | None = None,
        on_retry: RetryHook | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
        clock_fn: ClockFn = time.monotonic,
        jitter_fn: JitterFn = random.uniform,
    ) -> None:
        self.provider = provider
        self.settings = settings or LLMSettings()
        self._on_retry = on_retry
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._jitter_fn = jitter_fn

    @classmethod
    def from_env(
        cls,
        *,
        on_retry: RetryHook | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> ExtractionClient:
        """Build an `ExtractionClient` from environment variables.

        Uses `MockProvider` ONLY when `MOCK_MODE=true`. Never silently falls back to
        mock output when credentials or provider configuration are missing.
        """
        settings = LLMSettings.from_env()
        if settings.mock_mode:
            provider: LLMProvider = MockProvider()
            return cls(provider=provider, settings=settings, on_retry=on_retry)

        if settings.provider == "gemini":
            if not settings.api_key:
                raise MissingConfigError(
                    "LLM_API_KEY (or GEMINI_API_KEY) must be configured when MOCK_MODE is not true"
                )
            provider = GeminiRestProvider(
                api_key=settings.api_key,
                model_name=settings.model,
                base_url=settings.gemini_base_url,
                http_client=http_client,
            )
            return cls(provider=provider, settings=settings, on_retry=on_retry)

        raise MissingConfigError(
            f"Unsupported LLM_PROVIDER '{settings.provider}'. "
            "Set LLM_PROVIDER=gemini with LLM_API_KEY, or enable MOCK_MODE=true."
        )

    async def extract(
        self,
        request: ExtractionRequest,
        *,
        request_id: str | None = None,
    ) -> ExtractionOutcome:
        """Run structured task extraction with deadline, transport retries, and schema repair."""
        effective_id = request_id or request.idempotency_key
        return await extract_with_repair(
            provider=self.provider,
            spec_text=request.spec_text,
            project_context=request.project_context,
            request_id=effective_id,
            mock_mode=self.settings.mock_mode,
            deadline_seconds=self.settings.deadline_seconds,
            max_transport_retries=self.settings.max_transport_retries,
            max_schema_retries=self.settings.max_schema_retries,
            base_backoff_seconds=self.settings.base_backoff_seconds,
            max_backoff_seconds=self.settings.max_backoff_seconds,
            on_retry=self._on_retry,
            sleep_fn=self._sleep_fn,
            clock_fn=self._clock_fn,
            jitter_fn=self._jitter_fn,
        )

    async def aclose(self) -> None:
        """Close provider resources."""
        await self.provider.aclose()

    async def __aenter__(self) -> ExtractionClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
