"""Deterministic execution agent for generated scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .schemas import StageName
from .tools import artifact_exists, run_python_script


class ExecutionResult(BaseModel):
    """Execution outcome returned by the deterministic execution agent."""

    model_config = ConfigDict(extra="forbid")

    stage: StageName
    script_path: str
    attempt: int
    exit_code: int
    timed_out: bool
    stdout_log_path: str
    stderr_log_path: str
    missing_artifacts: list[str] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        """Return true when process succeeded and all artifacts exist."""
        return self.exit_code == 0 and not self.timed_out and not self.missing_artifacts


class ExecutionAgent:
    """Execute generated scripts and verify expected artifacts."""

    def __init__(
        self,
        project_root: Path,
        logs_dir: Path,
        progress_logger: Callable[[str], None] | None = None,
        heartbeat_interval_sec: int = 30,
    ) -> None:
        self.project_root = project_root.resolve()
        self.logs_dir = logs_dir.resolve()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.progress_logger = progress_logger
        self.heartbeat_interval_sec = heartbeat_interval_sec

    def _emit(self, message: str) -> None:
        if self.progress_logger is not None:
            self.progress_logger(message)

    def _should_emit_process_line(
        self,
        stage: StageName,
        stream_name: str,
        line: str,
    ) -> bool:
        cleaned = line.strip()
        if not cleaned:
            return False
        lowered = cleaned.lower()

        if stream_name == "stderr":
            return True

        if stage == StageName.EXECUTE_TRAIN:
            keywords = ("epoch", "rmse", "trial", "best", "nll", "loss")
            return any(keyword in lowered for keyword in keywords)
        if stage == StageName.EXECUTE_EVAL:
            keywords = ("rmse", "mae", "mape", "rmspe", "coverage", "saved")
            return any(keyword in lowered for keyword in keywords)

        return True

    def execute(
        self,
        stage: StageName,
        script_filename: str,
        expected_artifacts: list[str],
        env: dict[str, str],
        timeout_sec: int,
        attempt: int,
    ) -> ExecutionResult:
        """Run one generated script and return status with artifact checks."""
        script_path = (self.project_root / script_filename).resolve()
        self._emit(
            f"{stage.value}: attempt {attempt} started, executing {script_filename}"
        )

        def _on_process_output(stream_name: Literal["stdout", "stderr"], line: str) -> None:
            if self._should_emit_process_line(stage, stream_name, line):
                self._emit(f"{stage.value} [{stream_name}] {line}")

        result = run_python_script(
            path=script_path,
            cwd=self.project_root,
            env=env,
            timeout_sec=timeout_sec,
            progress_interval_sec=self.heartbeat_interval_sec,
            progress_label=f"{stage.value} attempt {attempt}",
            progress_callback=self.progress_logger,
            output_callback=_on_process_output,
        )

        stdout_log_path = self.logs_dir / f"{stage.value.lower()}_attempt_{attempt}.stdout.log"
        stderr_log_path = self.logs_dir / f"{stage.value.lower()}_attempt_{attempt}.stderr.log"
        stdout_log_path.write_text(str(result.get("stdout", "")), encoding="utf-8")
        stderr_log_path.write_text(str(result.get("stderr", "")), encoding="utf-8")

        artifact_paths = [(self.project_root / item).resolve() for item in expected_artifacts]
        all_artifacts_exist, missing_artifacts = artifact_exists(artifact_paths)

        if result.get("exit_code", 1) != 0:
            all_artifacts_exist = False

        if all_artifacts_exist:
            self._emit(f"{stage.value}: attempt {attempt} finished successfully")
        else:
            self._emit(
                f"{stage.value}: attempt {attempt} failed, "
                f"exit_code={result.get('exit_code', 1)}, missing={len(missing_artifacts)}"
            )

        return ExecutionResult(
            stage=stage,
            script_path=str(script_path),
            attempt=attempt,
            exit_code=int(result.get("exit_code", 1)),
            timed_out=bool(result.get("timed_out", False)),
            stdout_log_path=str(stdout_log_path),
            stderr_log_path=str(stderr_log_path),
            missing_artifacts=[] if all_artifacts_exist else missing_artifacts,
        )

    @staticmethod
    def read_logs(execution_result: ExecutionResult) -> tuple[str, str]:
        """Read stdout/stderr logs for a previous execution result."""
        stdout_text = Path(execution_result.stdout_log_path).read_text(encoding="utf-8")
        stderr_text = Path(execution_result.stderr_log_path).read_text(encoding="utf-8")
        return stdout_text, stderr_text

    @staticmethod
    def as_dict(execution_result: ExecutionResult) -> dict[str, Any]:
        """Serialize execution result to a JSON-friendly dictionary."""
        return execution_result.model_dump()
