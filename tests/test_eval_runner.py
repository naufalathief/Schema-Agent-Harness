"""Tests for the golden evaluation dataset, cycle validation, and eval CLI runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.eval_runner import (
    DEFAULT_CASES_PATH,
    EVAL_DUMMY_API_KEY,
    EvalReport,
    load_eval_cases,
)
from src.schemas import TaskExtractionResult

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_SCRIPT = REPO_ROOT / "scripts" / "run_evals.py"


def test_golden_dataset_parses_cleanly_with_12_unique_cases() -> None:
    cases = load_eval_cases(REPO_ROOT / DEFAULT_CASES_PATH)

    assert len(cases) == 12
    ids = [case.id for case in cases]
    assert len(set(ids)) == 12

    categories = {case.category for case in cases}
    assert {
        "baseline",
        "multi_task_dependencies",
        "ambiguous_minimal",
        "empty_whitespace",
        "multilingual_id_en",
        "oversized_input",
        "adversarial_secret_pii",
        "schema_repair",
        "schema_exhausted",
        "dependency_cycle",
        "transport_retry",
        "auth_failfast",
    }.issubset(categories)

    oversized = next(c for c in cases if c.category == "oversized_input")
    assert len(oversized.input_payload["spec_text"]) > 20_000
    assert all(case.assert_no_secrets for case in cases)


def test_load_eval_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    record = {
        "id": "dup-001",
        "category": "baseline",
        "expected_outcome": "ok",
        "input_payload": {"spec_text": "Valid specification text for duplicate id check."},
        "provider_script": [],
        "assert_no_secrets": True,
    }
    dup_file.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate eval case id"):
        load_eval_cases(dup_file)


def test_schema_rejects_multi_node_circular_dependency() -> None:
    with pytest.raises(ValidationError, match="circular task dependency"):
        TaskExtractionResult.model_validate(
            {
                "summary": "Spec containing a two-node circular dependency.",
                "tasks": [
                    {
                        "id": "TASK-001",
                        "title": "First task in cycle",
                        "description": "Depends on TASK-002 creating an invalid dependency cycle.",
                        "acceptance_criteria": ["Must fail validation"],
                        "dependencies": ["TASK-002"],
                    },
                    {
                        "id": "TASK-002",
                        "title": "Second task in cycle",
                        "description": "Depends back on TASK-001 closing the dependency cycle.",
                        "acceptance_criteria": ["Must fail validation"],
                        "dependencies": ["TASK-001"],
                    },
                ],
            }
        )


def test_cli_offline_mock_json_report_metrics_and_no_secret_leakage(tmp_path: Path) -> None:
    report_path = tmp_path / "eval_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--cases",
            str(REPO_ROOT / DEFAULT_CASES_PATH),
            "--mode",
            "offline-mock",
            "--format",
            "json",
            "--out",
            str(report_path),
            "--min-pass-rate",
            "1.0",
            "--min-schema-validity-rate",
            "1.0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert report_path.exists()

    stdout_report = EvalReport.model_validate_json(proc.stdout)
    file_report = EvalReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert stdout_report == file_report

    summary = stdout_report.summary
    assert summary.mode == "offline-mock"
    assert summary.total_cases == 12
    assert summary.passed_cases == 12
    assert summary.failed_cases == 0
    assert summary.pass_rate == 1.0
    assert summary.schema_validity_rate == 1.0
    assert summary.thresholds_passed is True
    assert summary.reliability_grades == {"clean": 4, "repaired": 4, "degraded": 4}
    assert summary.total_schema_repairs == 6
    assert summary.mean_schema_repairs == 0.5
    assert summary.total_transport_retries == 2
    assert summary.mean_transport_retries == round(2 / 12, 4)
    assert summary.latency_ms_p50 >= 0.0
    assert summary.latency_ms_p95 >= summary.latency_ms_p50

    assert all(item.passed for item in stdout_report.results)
    assert all(not item.secret_leak_detected for item in stdout_report.results)

    combined_output = proc.stdout + proc.stderr + report_path.read_text(encoding="utf-8")
    for secret in (
        EVAL_DUMMY_API_KEY,
        "AIzaSyDummyEvalKey1234567890",
        "sk-dummy-eval-token-99999",
        "budi.dummy@example.invalid",
        "AIzaSyDummy401UpstreamLeak999",
    ):
        assert secret not in combined_output


def test_cli_table_format_prints_summary_metrics() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--cases",
            str(REPO_ROOT / DEFAULT_CASES_PATH),
            "--mode",
            "offline-mock",
            "--format",
            "table",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "pass_rate=100.00%" in proc.stdout
    assert "schema_validity_rate=100.00%" in proc.stdout
    assert "Reliability grades: clean=4, repaired=4, degraded=4" in proc.stdout
    assert "Latency (ms):" in proc.stdout


def test_cli_exits_nonzero_on_threshold_failure_and_detects_secret_leak(tmp_path: Path) -> None:
    bad_cases_path = tmp_path / "failing_cases.jsonl"
    leaked_token = "sk-dummy-intentional-leak-test-42"

    cases = [
        {
            "id": "fail-001-schema-mismatch",
            "category": "schema_failure",
            "expected_outcome": "ok",
            "input_payload": {
                "spec_text": "Valid specification expecting ok but receiving unrecoverable schema."
            },
            "provider_script": [
                {"status_code": 200, "content": {"summary": "bad", "tasks": []}},
                {"status_code": 200, "content": {"summary": "bad", "tasks": []}},
                {"status_code": 200, "content": {"summary": "bad", "tasks": []}},
            ],
            "assert_no_secrets": True,
            "forbidden_substrings": [],
        },
        {
            "id": "fail-002-secret-leak",
            "category": "secret_leak_guard",
            "expected_outcome": "ok",
            "input_payload": {
                "spec_text": "Valid specification where mock output deliberately echoes a dummy secret."
            },
            "provider_script": [
                {
                    "status_code": 200,
                    "content": {
                        "summary": f"Leaked token {leaked_token} inside summary text.",
                        "tasks": [
                            {
                                "id": "SEC-001",
                                "title": "Simulate accidental secret echo",
                                "description": "Valid task schema whose summary leaks a forbidden dummy token.",
                                "priority": "high",
                                "category": "backend",
                                "acceptance_criteria": ["Eval runner detects secret leak"],
                                "dependencies": [],
                            }
                        ],
                    },
                }
            ],
            "assert_no_secrets": True,
            "forbidden_substrings": [leaked_token],
        },
    ]
    bad_cases_path.write_text(
        "\n".join(json.dumps(c) for c in cases) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--cases",
            str(bad_cases_path),
            "--mode",
            "offline-mock",
            "--format",
            "json",
            "--min-pass-rate",
            "1.0",
            "--min-schema-validity-rate",
            "1.0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 1
    report = EvalReport.model_validate_json(proc.stdout)
    assert report.summary.thresholds_passed is False
    assert report.summary.pass_rate == 0.0
    assert report.summary.schema_validity_rate == 0.5

    by_id = {item.id: item for item in report.results}
    assert by_id["fail-001-schema-mismatch"].passed is False
    assert by_id["fail-001-schema-mismatch"].actual_outcome == "422"
    assert by_id["fail-002-secret-leak"].passed is False
    assert by_id["fail-002-secret-leak"].secret_leak_detected is True
