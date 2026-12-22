"""Unit tests covering valid and invalid payloads for starter Pydantic v2 schemas."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.main import ExtractionResponse
from src.schemas import (
    ExtractedTask,
    ExtractionRequest,
    TaskCategory,
    TaskExtractionResult,
    TaskPriority,
)


def _valid_task_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": "TASK-001",
        "title": "Build webhook signature verification",
        "description": "Validate HMAC-SHA256 headers on incoming webhook requests before processing.",
        "priority": "high",
        "category": "backend",
        "acceptance_criteria": [
            "Rejects missing or invalid signatures with HTTP 401",
            "Uses constant-time digest comparison",
        ],
        "dependencies": [],
        "estimated_hours": 3.5,
    }
    payload.update(overrides)
    return payload


class TestExtractedTask:
    def test_valid_payload_strips_whitespace_and_parses_enums(self) -> None:
        task = ExtractedTask.model_validate(
            _valid_task_payload(
                id="  TASK-001  ",
                title="  Add retry middleware  ",
                acceptance_criteria=["  Retries HTTP 429 with backoff  "],
            )
        )

        assert task.id == "TASK-001"
        assert task.title == "Add retry middleware"
        assert task.priority is TaskPriority.HIGH
        assert task.category is TaskCategory.BACKEND
        assert task.acceptance_criteria == ["Retries HTTP 429 with backoff"]
        assert task.estimated_hours == 3.5

    def test_defaults_apply_when_optional_fields_omitted(self) -> None:
        task = ExtractedTask.model_validate(
            {
                "id": "TASK-002",
                "title": "Document schema contract",
                "description": "Write clear documentation covering strict Pydantic v2 models.",
                "acceptance_criteria": ["README links to ADR-001"],
            }
        )

        assert task.priority is TaskPriority.MEDIUM
        assert task.category is TaskCategory.OTHER
        assert task.dependencies == []
        assert task.estimated_hours is None

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ExtractedTask.model_validate(_valid_task_payload(unexpected_field="boom"))

    @pytest.mark.parametrize("bad_id", ["task-1", "1-TASK", "T", "TASK 001", ""])
    def test_rejects_invalid_task_id(self, bad_id: str) -> None:
        with pytest.raises(ValidationError):
            ExtractedTask.model_validate(_valid_task_payload(id=bad_id))

    def test_rejects_invalid_enum_values(self) -> None:
        with pytest.raises(ValidationError):
            ExtractedTask.model_validate(_valid_task_payload(priority="urgent"))
        with pytest.raises(ValidationError):
            ExtractedTask.model_validate(_valid_task_payload(category="marketing"))

    @pytest.mark.parametrize("bad_criteria", [[], ["   "], ["Valid item", ""]])
    def test_rejects_empty_or_blank_acceptance_criteria(self, bad_criteria: list[str]) -> None:
        with pytest.raises(ValidationError):
            ExtractedTask.model_validate(_valid_task_payload(acceptance_criteria=bad_criteria))

    @pytest.mark.parametrize("bad_hours", [0, -2.5, 200.0])
    def test_rejects_out_of_range_estimated_hours(self, bad_hours: float) -> None:
        with pytest.raises(ValidationError):
            ExtractedTask.model_validate(_valid_task_payload(estimated_hours=bad_hours))

    def test_rejects_self_dependency_and_duplicate_dependencies(self) -> None:
        with pytest.raises(ValidationError, match="cannot depend on itself"):
            ExtractedTask.model_validate(
                _valid_task_payload(id="TASK-001", dependencies=["TASK-001"])
            )

        with pytest.raises(ValidationError, match="must not contain duplicates"):
            ExtractedTask.model_validate(
                _valid_task_payload(id="TASK-002", dependencies=["TASK-001", "TASK-001"])
            )


class TestTaskExtractionResult:
    def test_valid_json_round_trip_with_dependencies(self) -> None:
        raw_json = json.dumps(
            {
                "summary": "Introduce idempotent webhook ingestion with structured task breakdown.",
                "tasks": [
                    _valid_task_payload(id="TASK-001", dependencies=[]),
                    _valid_task_payload(
                        id="TASK-002",
                        title="Persist idempotency keys in SQLite",
                        dependencies=["TASK-001"],
                    ),
                ],
                "assumptions": ["Single-region deployment uses local SQLite initially."],
                "open_questions": ["How long should idempotency keys be retained?"],
            }
        )

        result = TaskExtractionResult.model_validate_json(raw_json)

        assert len(result.tasks) == 2
        assert result.tasks[1].dependencies == ["TASK-001"]

    def test_rejects_empty_tasks_list(self) -> None:
        with pytest.raises(ValidationError):
            TaskExtractionResult.model_validate(
                {
                    "summary": "Valid summary with no tasks extracted.",
                    "tasks": [],
                }
            )

    def test_rejects_duplicate_task_ids(self) -> None:
        with pytest.raises(ValidationError, match="duplicate task id"):
            TaskExtractionResult.model_validate(
                {
                    "summary": "Spec containing duplicate task identifiers.",
                    "tasks": [
                        _valid_task_payload(id="TASK-001"),
                        _valid_task_payload(id="TASK-001", title="Duplicate task"),
                    ],
                }
            )

    def test_rejects_unknown_dependency_reference(self) -> None:
        with pytest.raises(ValidationError, match="unknown dependencies"):
            TaskExtractionResult.model_validate(
                {
                    "summary": "Spec referencing a task ID that does not exist.",
                    "tasks": [
                        _valid_task_payload(id="TASK-001", dependencies=["TASK-999"]),
                    ],
                }
            )


class TestApiContracts:
    def test_valid_extraction_request_and_response(self) -> None:
        req = ExtractionRequest.model_validate(
            {
                "spec_text": "We need a billing export CSV endpoint with async retries.",
                "project_context": "FastAPI service backed by SQLite.",
                "idempotency_key": "idem-key-12345678",
            }
        )
        assert req.idempotency_key == "idem-key-12345678"

        resp = ExtractionResponse.model_validate(
            {
                "status": "ok",
                "result": {
                    "summary": "Billing export CSV endpoint with retryable worker.",
                    "tasks": [_valid_task_payload()],
                },
                "meta": {
                    "request_id": req.idempotency_key,
                    "provider": "gemini",
                    "model": "gemini-2.5-flash",
                    "mock_mode": False,
                    "telemetry": {
                        "attempts": 1,
                        "transport_retries": 0,
                        "schema_repair_retries": 0,
                        "elapsed_ms": 120,
                        "deadline_ms": 15000,
                    },
                    "tiers": {
                        "l1": "Billing export CSV endpoint with retryable worker. (1 task(s); high=1)",
                        "l2": ["[HIGH] TASK-001: Build webhook signature verification (backend)"],
                        "l3": {
                            "summary": "Billing export CSV endpoint with retryable worker.",
                            "task_count": 1,
                            "total_estimated_hours": 3.5,
                            "dependency_graph": {"TASK-001": []},
                            "tasks": [_valid_task_payload()],
                            "assumptions": [],
                            "open_questions": [],
                        },
                    },
                },
            }
        )
        assert resp.status == "ok"
        assert resp.meta.tiers.l1
        assert len(resp.meta.tiers.l2) == 1
        assert resp.meta.tiers.l3["task_count"] == 1

    def test_rejects_invalid_extraction_request(self) -> None:
        with pytest.raises(ValidationError):
            ExtractionRequest.model_validate({"spec_text": "too short"})

        with pytest.raises(ValidationError):
            ExtractionRequest.model_validate(
                {
                    "spec_text": "Valid length specification text for testing.",
                    "idempotency_key": "short",
                }
            )

        with pytest.raises(ValidationError):
            ExtractionRequest.model_validate(
                {
                    "spec_text": "Valid length specification text for testing.",
                    "extra_param": True,
                }
            )
