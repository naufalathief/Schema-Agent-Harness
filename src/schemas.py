"""Pydantic v2 schemas for converting unstructured feature/spec text into structured tasks."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TaskPriority(StrEnum):
    """Relative urgency of an extracted task."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskCategory(StrEnum):
    """Functional domain for routing and planning extracted tasks."""

    BACKEND = "backend"
    FRONTEND = "frontend"
    INFRASTRUCTURE = "infrastructure"
    DATA = "data"
    TESTING = "testing"
    DOCUMENTATION = "documentation"
    OTHER = "other"


class ExtractedTask(BaseModel):
    """Single actionable engineering task extracted from messy spec text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(
        ...,
        pattern=r"^[A-Z][A-Z0-9_-]{1,31}$",
        description="Short uppercase task identifier (e.g., TASK-001).",
    )
    title: str = Field(
        ...,
        min_length=3,
        max_length=140,
        description="Concise imperative task title.",
    )
    description: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Actionable implementation details derived from the spec.",
    )
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM)
    category: TaskCategory = Field(default=TaskCategory.OTHER)
    acceptance_criteria: list[str] = Field(
        ...,
        min_length=1,
        description="Verifiable completion criteria for the task.",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of prerequisite tasks in the same extraction batch.",
    )
    estimated_hours: float | None = Field(
        default=None,
        gt=0,
        le=160,
        description="Optional rough effort estimate in hours.",
    )

    @field_validator("acceptance_criteria")
    @classmethod
    def validate_acceptance_criteria(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items]
        if any(not item for item in cleaned):
            raise ValueError("acceptance_criteria items must not be empty or whitespace")
        return cleaned

    @field_validator("dependencies")
    @classmethod
    def validate_dependencies(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items]
        if any(not item for item in cleaned):
            raise ValueError("dependencies must not contain empty values")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("dependencies must not contain duplicates")
        return cleaned

    @model_validator(mode="after")
    def reject_self_dependency(self) -> ExtractedTask:
        if self.id in self.dependencies:
            raise ValueError(f"task '{self.id}' cannot depend on itself")
        return self


class TaskExtractionResult(BaseModel):
    """Validated structured output produced from unstructured specification text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="High-level summary of the requested feature or specification.",
    )
    tasks: list[ExtractedTask] = Field(
        ...,
        min_length=1,
        description="Ordered list of structured tasks extracted from the spec.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made where the spec was ambiguous.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Clarifying questions that need stakeholder answers.",
    )

    @model_validator(mode="after")
    def validate_task_graph(self) -> TaskExtractionResult:
        seen_ids: set[str] = set()
        adjacency: dict[str, list[str]] = {}
        for task in self.tasks:
            if task.id in seen_ids:
                raise ValueError(f"duplicate task id: '{task.id}'")
            seen_ids.add(task.id)
            adjacency[task.id] = list(task.dependencies)

        for task in self.tasks:
            missing = [dep for dep in task.dependencies if dep not in seen_ids]
            if missing:
                raise ValueError(
                    f"task '{task.id}' references unknown dependencies: {', '.join(missing)}"
                )

        # 3-color DFS (0=unvisited, 1=visiting, 2=visited) to reject circular dependencies.
        state: dict[str, int] = {task_id: 0 for task_id in adjacency}

        def _visit(node: str) -> None:
            state[node] = 1
            for dep in adjacency[node]:
                if state[dep] == 1:
                    raise ValueError(
                        f"circular task dependency detected involving '{node}' and '{dep}'"
                    )
                if state[dep] == 0:
                    _visit(dep)
            state[node] = 2

        for task_id in adjacency:
            if state[task_id] == 0:
                _visit(task_id)

        return self


class ExtractionRequest(BaseModel):
    """API request payload for extracting structured tasks from raw spec text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    spec_text: str = Field(
        ...,
        min_length=10,
        max_length=20_000,
        description="Raw feature request, meeting notes, or product specification.",
    )
    project_context: str | None = Field(
        default=None,
        max_length=2_000,
        description="Optional repository, architecture, or team constraints.",
    )
    idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
        description="Optional caller-supplied idempotency key for safe retries.",
    )
