"""FastAPI application exposing health and structured LLM task extraction endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from src import __version__
from src.llm_client import (
    DeadlineExceededError,
    ExtractionClient,
    ExtractionMeta,
    LLMClientError,
    LLMSettings,
    MissingConfigError,
    SchemaRepairExhaustedError,
    UpstreamAuthError,
    UpstreamTransientError,
)
from src.schemas import ExtractionRequest, TaskExtractionResult

load_dotenv()


class ExtractionResponse(BaseModel):
    """API response envelope returning validated extraction result and tiered metadata."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    result: TaskExtractionResult
    meta: ExtractionMeta


app = FastAPI(
    title="schema-agent-harness",
    version=__version__,
    description="Structured LLM output contracts and tool-calling reliability harness.",
)


async def get_extraction_client() -> AsyncIterator[ExtractionClient]:
    """FastAPI dependency constructing and cleanly closing an `ExtractionClient`."""
    client = ExtractionClient.from_env()
    try:
        yield client
    finally:
        await client.aclose()


@app.exception_handler(SchemaRepairExhaustedError)
async def handle_schema_repair_exhausted(
    request: Request,
    exc: SchemaRepairExhaustedError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=422,
        content={
            "error": "schema_repair_exhausted",
            "detail": str(exc),
            "validation_errors": exc.validation_errors,
            "attempts": exc.attempts,
        },
    )


@app.exception_handler(DeadlineExceededError)
async def handle_deadline_exceeded(
    request: Request,
    exc: DeadlineExceededError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=504,
        content={
            "error": "deadline_exceeded",
            "detail": str(exc),
            "deadline_seconds": exc.deadline_seconds,
            "attempts": exc.attempts,
        },
    )


@app.exception_handler(UpstreamAuthError)
async def handle_upstream_auth_error(
    request: Request,
    exc: UpstreamAuthError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=502,
        content={
            "error": "upstream_auth_error",
            "detail": str(exc),
        },
    )


@app.exception_handler(UpstreamTransientError)
async def handle_upstream_transient_error(
    request: Request,
    exc: UpstreamTransientError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=502,
        content={
            "error": "upstream_transient_error",
            "detail": str(exc),
            "attempts": exc.attempts,
        },
    )


@app.exception_handler(MissingConfigError)
async def handle_missing_config_error(
    request: Request,
    exc: MissingConfigError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=502,
        content={
            "error": "missing_config",
            "detail": str(exc),
        },
    )


@app.exception_handler(LLMClientError)
async def handle_llm_client_error(
    request: Request,
    exc: LLMClientError,
) -> JSONResponse:
    del request
    return JSONResponse(
        status_code=502,
        content={
            "error": "llm_client_error",
            "detail": str(exc),
        },
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness check reporting configured provider and model metadata (never secrets)."""
    settings = LLMSettings.from_env()
    return {
        "status": "ok",
        "service": "schema-agent-harness",
        "version": __version__,
        "provider": "mock" if settings.mock_mode else settings.provider,
        "model": settings.model,
        "mock_mode": settings.mock_mode,
    }


@app.post("/extract", response_model=ExtractionResponse)
async def extract_tasks(
    payload: ExtractionRequest,
    client: ExtractionClient = Depends(get_extraction_client),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> ExtractionResponse:
    """Extract structured tasks from raw spec text using bounded retry and schema repair."""
    effective_key = idempotency_key or payload.idempotency_key
    outcome = await client.extract(payload, request_id=effective_key)
    return ExtractionResponse(
        status="ok",
        result=outcome.result,
        meta=outcome.meta,
    )
