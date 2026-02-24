"""Typed schemas for the CHF multi-agent project."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from json import JSONDecodeError
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


TARGET_COLUMN_CANDIDATES: tuple[str, ...] = ("chf", "q_chf", "qchf", "target", "y")


class StageName(str, Enum):
    """Ordered stages for the end-to-end pipeline."""

    SCHEMA = "SCHEMA"
    GENERATE_MODEL = "GENERATE_MODEL"
    GENERATE_TRAIN = "GENERATE_TRAIN"
    EXECUTE_TRAIN = "EXECUTE_TRAIN"
    GENERATE_EVAL = "GENERATE_EVAL"
    EXECUTE_EVAL = "EXECUTE_EVAL"
    REPORT = "REPORT"


class StageStatus(str, Enum):
    """Execution status for a stage."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


STAGE_ORDER: tuple[StageName, ...] = (
    StageName.SCHEMA,
    StageName.GENERATE_MODEL,
    StageName.GENERATE_TRAIN,
    StageName.EXECUTE_TRAIN,
    StageName.GENERATE_EVAL,
    StageName.EXECUTE_EVAL,
    StageName.REPORT,
)


class CsvSummary(BaseModel):
    """Schema summary for one CSV file."""

    model_config = ConfigDict(extra="forbid")

    path: str
    row_count: int
    columns: list[str]
    dtypes: dict[str, str]
    numeric_columns: list[str]
    missingness: dict[str, float]
    head: list[dict[str, Any]]
    suggested_target_column: str | None


class HumanTaskSpec(BaseModel):
    """Strict human-in-the-loop task specification."""

    model_config = ConfigDict(extra="forbid")

    input: list[str] = Field(min_length=1)
    output: str = Field(min_length=1)
    data_already_normalized: bool = False

    @field_validator("input")
    @classmethod
    def _validate_input(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen_exact: set[str] = set()
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("input entries must be non-empty strings.")
            if stripped in seen_exact:
                raise ValueError("input entries must be unique.")
            seen_exact.add(stripped)
            normalized.append(stripped)
        return normalized

    @field_validator("output")
    @classmethod
    def _validate_output(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("output must be a non-empty string.")
        return stripped

    @model_validator(mode="after")
    def _validate_distinct_columns(self) -> "HumanTaskSpec":
        if self.output in set(self.input):
            raise ValueError("output must not also be listed in input.")
        return self


def parse_human_task_spec_json(raw_json: str | None) -> HumanTaskSpec | None:
    """Parse strict HITL task specification JSON."""
    if raw_json is None:
        return None
    stripped = raw_json.strip()
    if not stripped:
        return None
    try:
        return HumanTaskSpec.model_validate_json(stripped)
    except (ValidationError, JSONDecodeError) as exc:
        raise ValueError(f"Invalid --task-spec-json payload: {exc}") from exc


class GeneratedScript(BaseModel):
    """Structured output from the coding agent."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(description="Relative path under generated/.")
    purpose: str = Field(description="Purpose of this script.")
    entrypoint_behavior: str = Field(description="What happens when run as __main__.")
    expected_output_artifacts: list[str] = Field(
        default_factory=list,
        description="Expected output files, relative to project root.",
    )
    python_script_content: str = Field(description="Complete Python script source.")

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        normalized = value.strip().replace("\\", "/")
        if not normalized:
            raise ValueError("filename must not be empty")
        if normalized.startswith("/"):
            raise ValueError("filename must be relative")
        if ".." in normalized.split("/"):
            raise ValueError("filename must not contain '..'")
        if not normalized.startswith("generated/"):
            raise ValueError("filename must live under generated/")
        return normalized


class PatchedScript(BaseModel):
    """Structured output from the tuning agent."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    rationale: str
    python_script_content: str
    expected_output_artifacts: list[str] = Field(default_factory=list)

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        normalized = value.strip().replace("\\", "/")
        if not normalized:
            raise ValueError("filename must not be empty")
        if normalized.startswith("/"):
            raise ValueError("filename must be relative")
        if ".." in normalized.split("/"):
            raise ValueError("filename must not contain '..'")
        if not normalized.startswith("generated/"):
            raise ValueError("filename must live under generated/")
        return normalized


class SupervisorDecision(BaseModel):
    """Decision emitted by the supervisor agent."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["run_stage", "repair", "complete", "abort"]
    next_stage: StageName
    rationale: str


class StageRuntimeRecord(BaseModel):
    """Stage-level runtime and retry metadata."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = StageStatus.PENDING
    attempts: int = 0
    runtime_sec: float = 0.0
    started_at: str | None = None
    ended_at: str | None = None
    last_error: str | None = None


class ScriptRecord(BaseModel):
    """Tracked generated script metadata."""

    model_config = ConfigDict(extra="forbid")

    stage: StageName
    filename: str
    purpose: str
    entrypoint_behavior: str
    expected_output_artifacts: list[str]
    sha256: str
    generated_at: str


class UsageSummary(BaseModel):
    """Aggregated token usage for the entire run."""

    model_config = ConfigDict(extra="forbid")

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: Any) -> None:
        """Merge usage counters from an Agents SDK Usage object."""
        if usage is None:
            return
        self.requests += int(getattr(usage, "requests", 0) or 0)
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)


class RunState(BaseModel):
    """Persisted run state for resume and reporting."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    run_id: str
    project_root: str
    data_paths: dict[str, str]
    generated_dir: str
    run_dir: str
    logs_dir: str
    artifacts_dir: str
    plots_dir: str
    checkpoints_dir: str
    started_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    max_attempts: int = 5
    stage_order: list[StageName] = Field(default_factory=lambda: list(STAGE_ORDER))
    stage_statuses: dict[str, StageRuntimeRecord] = Field(default_factory=dict)
    scripts: dict[str, ScriptRecord] = Field(default_factory=dict)
    dataset_summaries: dict[str, CsvSummary] = Field(default_factory=dict)
    human_task_spec: HumanTaskSpec | None = None
    selected_target_column: str | None = None
    selected_feature_columns: list[str] = Field(default_factory=list)
    total_runtime_sec: float = 0.0
    token_usage: UsageSummary = Field(default_factory=UsageSummary)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_stage_statuses(self) -> "RunState":
        for stage in self.stage_order:
            key = stage.value
            if key not in self.stage_statuses:
                self.stage_statuses[key] = StageRuntimeRecord()
        return self

    def touch(self) -> None:
        """Update the `updated_at` timestamp."""
        self.updated_at = utc_now_iso()

    def stage_record(self, stage: StageName) -> StageRuntimeRecord:
        """Return mutable stage metadata for a stage."""
        return self.stage_statuses[stage.value]

    def completed_stages(self) -> list[StageName]:
        """Return stages completed in order."""
        complete: list[StageName] = []
        for stage in self.stage_order:
            if self.stage_statuses[stage.value].status == StageStatus.COMPLETED:
                complete.append(stage)
        return complete


class RuntimePaths(BaseModel):
    """Resolved runtime paths for a run."""

    model_config = ConfigDict(extra="forbid")

    project_root: str
    data_dir: str
    train_csv: str
    validation_csv: str
    testing_csv: str
    generated_dir: str
    run_dir: str
    logs_dir: str
    artifacts_dir: str
    plots_dir: str
    checkpoints_dir: str
