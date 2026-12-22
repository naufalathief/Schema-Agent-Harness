"""Minimal FastAPI application exposing health and structured extraction stub endpoints."""

from __future__ import annotations

from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Header

from src import __version__
from src.llm_client import LLMSettings
from src.schemas import (
    ExtractedTask,
    ExtractionRequest,
    ExtractionResponse,
    TaskCategory,
    TaskExtractionResult,
    TaskPriority,
)

load_dotenv()

app = FastAPI(
    title="schema-agent-harness",
    version=__version__,
    description="Structured LLM output contracts and tool-calling reliability harness.",
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check reporting configured provider and model metadata."""
    settings = LLMSettings.from_env()
    return {
        "status": "ok",
        "service": "schema-agent-harness",
        "version": __version__,
        "provider": settings.provider,
        "model": settings.model,
    }


@app.post("/extract", response_model=ExtractionResponse)
async def extract_tasks(
    payload: ExtractionRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> ExtractionResponse:
    """Stub endpoint demonstrating strict Pydantic v2 input/output contracts.

    Replace the stubbed result below with `LLMClient.complete_json(...)` once a
    provider adapter and idempotency store are wired in.
    """
    settings = LLMSettings.from_env()
    effective_key = idempotency_key or payload.idempotency_key or f"req-{uuid4().hex[:12]}"
    snippet = payload.spec_text.splitlines()[0][:120]

    stub_result = TaskExtractionResult(
        summary=f"Stub extraction generated for specification: {snippet}",
        tasks=[
            ExtractedTask(
                id="TASK-001",
                title="Implement LLM-backed spec extraction",
                description=(
                    "Replace the /extract stub with a live LLMClient.complete_json call "
                    "validated against TaskExtractionResult."
                ),
                priority=TaskPriority.HIGH,
                category=TaskCategory.BACKEND,
                acceptance_criteria=[
                    "Returns a validated TaskExtractionResult for arbitrary spec input",
                    "Applies bounded retries on transport and schema validation errors",
                ],
                estimated_hours=4.0,
            )
        ],
        assumptions=[
            "Stub response returned without calling an external LLM provider.",
        ],
        open_questions=[
            "Which LLM provider and model should be used for production extraction?",
        ],
    )

    return ExtractionResponse(
        request_id=effective_key,
        status="stub",
        provider=settings.provider,
        model=settings.model,
        result=stub_result,
    )
