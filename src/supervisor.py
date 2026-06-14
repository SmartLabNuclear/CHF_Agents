"""Supervisor-centric orchestration for CHF multi-agent script generation and execution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents import Runner

from .agents import (
    AgentBundle,
    build_agents,
    build_evaluation_generation_prompt,
    build_model_generation_prompt,
    build_supervisor_decision_prompt,
    build_training_generation_prompt,
    build_tuning_prompt,
)
from .execution import ExecutionAgent, ExecutionResult
from .schemas import (
    GeneratedScript,
    HumanTaskSpec,
    PatchedScript,
    RunState,
    RuntimePaths,
    ScriptRecord,
    StageName,
    StageStatus,
    SupervisorDecision,
    utc_now_iso,
)
from .tools import parse_metrics, parse_training_summary, summarize_csv, write_text


class SupervisorOrchestrator:
    """Run the supervisor-centric CHF pipeline end-to-end."""

    def __init__(
        self,
        project_root: Path,
        model: str,
        max_attempts: int = 1,
        script_timeout_sec: int = 3600,
        resume_state_path: Path | None = None,
        human_task_spec: HumanTaskSpec | None = None,
        scale_y: bool = False,
    ) -> None:
        self.project_root = project_root.resolve()
        self.model = model
        self.max_attempts = max_attempts
        self.script_timeout_sec = script_timeout_sec
        self.resume_state_path = resume_state_path.resolve() if resume_state_path else None
        self.human_task_spec = human_task_spec
        self.scale_y = scale_y

        self._event_index = 0
        self._repair_stage: StageName | None = None
        self._run_wall_clock_start = time.perf_counter()

        self._state = self._initialize_state()
        self._runtime_paths = self._build_runtime_paths(self._state)
        self._ensure_directories()

        from .tools import build_toolset

        self._toolset = build_toolset(
            project_root=self.project_root,
            data_dir=Path(self._runtime_paths.data_dir),
            generated_dir=Path(self._runtime_paths.generated_dir),
            run_dir=Path(self._runtime_paths.run_dir),
        )

        self._agents: AgentBundle = build_agents(model=model, tools=self._toolset.agent_tools)
        self._execution_agent = ExecutionAgent(
            project_root=self.project_root,
            logs_dir=Path(self._runtime_paths.logs_dir),
            progress_logger=self._emit_progress,
            heartbeat_interval_sec=30,
        )
        if self.resume_state_path is not None:
            self._emit_progress(f"Resuming run {self._state.run_id} from {self.resume_state_path}")
        else:
            self._emit_progress(
                f"Initialized run {self._state.run_id} at {self._runtime_paths.run_dir}"
            )
        if self._state.human_task_spec:
            self._emit_progress(
                "HITL columns: "
                f"input={self._state.human_task_spec.input}, "
                f"output={self._state.human_task_spec.output}"
            )
        self._persist_state()

    @property
    def state(self) -> RunState:
        """Expose mutable run state."""
        return self._state

    @property
    def state_path(self) -> Path:
        """Return path to state.json."""
        return Path(self._runtime_paths.run_dir) / "state.json"

    @property
    def report_path(self) -> Path:
        """Return path to report.json."""
        return Path(self._runtime_paths.run_dir) / "report.json"

    def _initialize_state(self) -> RunState:
        if self.resume_state_path:
            if not self.resume_state_path.exists():
                raise FileNotFoundError(f"Resume state does not exist: {self.resume_state_path}")
            loaded_payload = json.loads(self.resume_state_path.read_text(encoding="utf-8"))
            loaded_payload.pop("human_request", None)
            loaded_payload.pop("human_instruction_profile", None)
            loaded_task_spec = loaded_payload.get("human_task_spec")
            if isinstance(loaded_task_spec, dict):
                migrated_task_spec: dict[str, Any] = {}
                if isinstance(loaded_task_spec.get("input"), list):
                    migrated_task_spec["input"] = loaded_task_spec["input"]
                elif isinstance(loaded_task_spec.get("feature_names"), list):
                    migrated_task_spec["input"] = loaded_task_spec["feature_names"]
                elif isinstance(loaded_payload.get("selected_feature_columns"), list):
                    migrated_task_spec["input"] = loaded_payload["selected_feature_columns"]

                if isinstance(loaded_task_spec.get("output"), str):
                    migrated_task_spec["output"] = loaded_task_spec["output"]
                elif isinstance(loaded_task_spec.get("target_hint"), str):
                    migrated_task_spec["output"] = loaded_task_spec["target_hint"]
                elif isinstance(loaded_payload.get("selected_target_column"), str):
                    migrated_task_spec["output"] = loaded_payload["selected_target_column"]

                if "data_already_normalized" in loaded_task_spec:
                    migrated_task_spec["data_already_normalized"] = bool(
                        loaded_task_spec["data_already_normalized"]
                    )

                if "input" in migrated_task_spec and "output" in migrated_task_spec:
                    loaded_payload["human_task_spec"] = migrated_task_spec
                else:
                    loaded_payload["human_task_spec"] = None
            loaded = RunState.model_validate(loaded_payload)
            loaded.max_attempts = self.max_attempts
            if self.human_task_spec is not None:
                loaded.human_task_spec = self.human_task_spec
                loaded.notes.append("Applied updated strict human task spec during resume.")
            loaded.touch()
            return loaded

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        data_dir = self.project_root / "data"
        train_csv = data_dir / "train.csv"
        validation_csv = data_dir / "validation.csv"
        testing_csv = data_dir / "testing.csv"

        self._ensure_fixed_data_file(
            required_path=validation_csv,
            fallback_path=data_dir / "val.csv",
        )
        self._ensure_fixed_data_file(
            required_path=testing_csv,
            fallback_path=data_dir / "test.csv",
        )

        if not train_csv.exists():
            raise FileNotFoundError(f"Missing required data file: {train_csv}")

        run_dir = self.project_root / "runs" / run_id
        generated_dir = self.project_root / "generated" / run_id

        state = RunState(
            run_id=run_id,
            project_root=str(self.project_root),
            data_paths={
                "train": str(train_csv),
                "validation": str(validation_csv),
                "testing": str(testing_csv),
            },
            generated_dir=str(generated_dir),
            run_dir=str(run_dir),
            logs_dir=str(run_dir / "logs"),
            artifacts_dir=str(run_dir / "artifacts"),
            plots_dir=str(run_dir / "plots"),
            checkpoints_dir=str(run_dir / "checkpoints"),
            max_attempts=self.max_attempts,
            human_task_spec=self.human_task_spec,
        )
        state.touch()
        return state

    @staticmethod
    def _ensure_fixed_data_file(required_path: Path, fallback_path: Path) -> None:
        """Ensure fixed data file exists, optionally by copying known fallback names."""
        if required_path.exists():
            return
        if fallback_path.exists():
            required_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fallback_path, required_path)
            return
        raise FileNotFoundError(
            f"Missing required data file {required_path} and fallback {fallback_path}"
        )

    @staticmethod
    def _resolve_column_name_exact(
        requested_column: str,
        available_columns: list[str],
    ) -> str:
        """Resolve one requested column name with exact, case-sensitive matching."""
        stripped = requested_column.strip()
        if not stripped:
            raise ValueError("Requested column name must be non-empty.")
        if stripped in available_columns:
            return stripped

        requested_normalized = "".join(ch for ch in stripped.lower() if ch.isalnum())
        suggested_matches = [
            column
            for column in available_columns
            if "".join(ch for ch in column.lower() if ch.isalnum()) == requested_normalized
        ]

        suggestion = ""
        if len(suggested_matches) == 1:
            suggestion = f" Did you mean '{suggested_matches[0]}'?"
        elif len(suggested_matches) > 1:
            suggestion = f" Similar columns: {suggested_matches}."

        raise ValueError(
            "Column "
            f"'{requested_column}' was not found with exact case-sensitive matching. "
            f"Available columns: {available_columns}.{suggestion}"
        )

    def _build_runtime_paths(self, state: RunState) -> RuntimePaths:
        return RuntimePaths(
            project_root=state.project_root,
            data_dir=str(Path(state.data_paths["train"]).resolve().parent),
            train_csv=state.data_paths["train"],
            validation_csv=state.data_paths["validation"],
            testing_csv=state.data_paths["testing"],
            generated_dir=state.generated_dir,
            run_dir=state.run_dir,
            logs_dir=state.logs_dir,
            artifacts_dir=state.artifacts_dir,
            plots_dir=state.plots_dir,
            checkpoints_dir=state.checkpoints_dir,
        )

    def _ensure_directories(self) -> None:
        for raw in [
            self._runtime_paths.generated_dir,
            self._runtime_paths.run_dir,
            self._runtime_paths.logs_dir,
            self._runtime_paths.artifacts_dir,
            self._runtime_paths.plots_dir,
            self._runtime_paths.checkpoints_dir,
        ]:
            Path(raw).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sha256_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _persist_state(self) -> None:
        self._state.touch()
        self.state_path.write_text(self._state.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def _progress_timestamp() -> str:
        return datetime.now(timezone.utc).strftime("%H:%M:%SZ")

    def _emit_progress(self, message: str) -> None:
        print(f"[CHF {self._progress_timestamp()}] {message}", flush=True)

    def _log_json(self, prefix: str, payload: dict[str, Any]) -> Path:
        self._event_index += 1
        filename = f"{self._event_index:04d}_{prefix}.json"
        output_path = Path(self._runtime_paths.logs_dir) / filename
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    def _script_filename_for_stage(self, stage: StageName) -> str:
        run_id = self._state.run_id
        if stage == StageName.GENERATE_MODEL:
            return f"generated/{run_id}/model.py"
        if stage == StageName.GENERATE_TRAIN:
            return f"generated/{run_id}/train_ensemble.py"
        if stage == StageName.GENERATE_EVAL:
            return f"generated/{run_id}/evaluate.py"
        raise ValueError(f"Unsupported generation stage: {stage}")

    @staticmethod
    def _generator_stage_for_execution(stage: StageName) -> StageName:
        if stage == StageName.EXECUTE_TRAIN:
            return StageName.GENERATE_TRAIN
        if stage == StageName.EXECUTE_EVAL:
            return StageName.GENERATE_EVAL
        raise ValueError(f"Unsupported execution stage: {stage}")

    def _next_pending_stage(self) -> StageName | None:
        for stage in self._state.stage_order:
            status = self._state.stage_record(stage).status
            if status != StageStatus.COMPLETED:
                return stage
        return None

    def _all_completed(self) -> bool:
        return self._next_pending_stage() is None

    def _mark_stage_running(self, stage: StageName) -> float:
        record = self._state.stage_record(stage)
        record.status = StageStatus.RUNNING
        record.started_at = utc_now_iso()
        record.last_error = None
        self._persist_state()
        self._emit_progress(f"Stage {stage.value} started")
        return time.perf_counter()

    def _mark_stage_finished(
        self,
        stage: StageName,
        started_perf: float,
        success: bool,
        error_message: str | None = None,
    ) -> None:
        elapsed = time.perf_counter() - started_perf
        record = self._state.stage_record(stage)
        record.runtime_sec += elapsed
        record.ended_at = utc_now_iso()
        record.last_error = error_message
        record.status = StageStatus.COMPLETED if success else StageStatus.FAILED
        self._state.total_runtime_sec = time.perf_counter() - self._run_wall_clock_start
        self._persist_state()
        if success:
            self._emit_progress(f"Stage {stage.value} completed in {elapsed:.1f}s")
        else:
            self._emit_progress(f"Stage {stage.value} failed after {elapsed:.1f}s: {error_message}")

    def _script_env(self) -> dict[str, str]:
        pythonpath_existing = os.environ.get("PYTHONPATH", "")
        generated_dir = self._runtime_paths.generated_dir
        pythonpath = (
            f"{generated_dir}{os.pathsep}{pythonpath_existing}"
            if pythonpath_existing
            else generated_dir
        )

        return {
            "PYTHONPATH": pythonpath,
            "CHF_PROJECT_ROOT": self._runtime_paths.project_root,
            "CHF_DATA_DIR": self._runtime_paths.data_dir,
            "CHF_TRAIN_CSV": self._runtime_paths.train_csv,
            "CHF_VALIDATION_CSV": self._runtime_paths.validation_csv,
            "CHF_TESTING_CSV": self._runtime_paths.testing_csv,
            "CHF_RUN_DIR": self._runtime_paths.run_dir,
            "CHF_LOGS_DIR": self._runtime_paths.logs_dir,
            "CHF_ARTIFACTS_DIR": self._runtime_paths.artifacts_dir,
            "CHF_PLOTS_DIR": self._runtime_paths.plots_dir,
            "CHF_CHECKPOINTS_DIR": self._runtime_paths.checkpoints_dir,
            "CHF_GENERATED_DIR": self._runtime_paths.generated_dir,
            "CHF_RUN_ID": self._state.run_id,
            "CHF_RANDOM_SEED": "42",
            "CHF_HUMAN_TASK_SPEC_JSON": (
                self._state.human_task_spec.model_dump_json() if self._state.human_task_spec else ""
            ),
            "CHF_SKIP_FEATURE_SCALING": (
                "1"
                if self._state.human_task_spec
                and self._state.human_task_spec.data_already_normalized
                else "0"
            ),
            "CHF_SCALE_Y": "1" if self.scale_y else "0",
            "CHF_TRAIN_LOG_INTERVAL_EPOCHS": "5",
        }

    async def _query_supervisor(self, preferred_stage: StageName) -> SupervisorDecision:
        prompt = build_supervisor_decision_prompt(
            state=self._state,
            preferred_next_stage=preferred_stage,
            repair_stage=self._repair_stage,
        )
        self._emit_progress(
            f"Requesting supervisor decision for next stage {preferred_stage.value}"
        )
        result = await Runner.run(self._agents.supervisor, prompt)
        self._state.token_usage.add(result.context_wrapper.usage)
        decision = result.final_output_as(SupervisorDecision)
        self._emit_progress(
            f"Supervisor decision: action={decision.action}, next_stage={decision.next_stage.value}"
        )

        self._log_json(
            "supervisor_decision",
            {
                "timestamp": utc_now_iso(),
                "prompt": prompt,
                "decision": decision.model_dump(),
                "usage": self._state.token_usage.model_dump(),
            },
        )
        return decision

    async def _run_schema_stage(self) -> None:
        stage = StageName.SCHEMA
        started = self._mark_stage_running(stage)
        try:
            train_summary = summarize_csv(Path(self._runtime_paths.train_csv))
            validation_summary = summarize_csv(Path(self._runtime_paths.validation_csv))
            testing_summary = summarize_csv(Path(self._runtime_paths.testing_csv))

            self._state.dataset_summaries = {
                "train": train_summary,
                "validation": validation_summary,
                "testing": testing_summary,
            }

            task_spec = self._state.human_task_spec
            target_column: str | None
            feature_columns: list[str]
            if task_spec:
                target_column = self._resolve_column_name_exact(
                    task_spec.output,
                    train_summary.columns,
                )
                if target_column not in train_summary.numeric_columns:
                    raise ValueError(f"Configured output column '{target_column}' must be numeric.")

                feature_columns = [
                    self._resolve_column_name_exact(feature_name, train_summary.columns)
                    for feature_name in task_spec.input
                ]
                if target_column in feature_columns:
                    raise ValueError("Output column must not be listed in input columns.")

                non_numeric_inputs = [
                    column
                    for column in feature_columns
                    if column not in train_summary.numeric_columns
                ]
                if non_numeric_inputs:
                    raise ValueError(
                        f"Configured input columns must be numeric. Non-numeric={non_numeric_inputs}"
                    )
            else:
                target_column = train_summary.suggested_target_column
                feature_columns = [
                    column
                    for column in train_summary.numeric_columns
                    if target_column is None or column != target_column
                ]

            required_columns = (
                [target_column, *feature_columns] if target_column else feature_columns
            )
            for split_name, split_summary in (
                ("validation", validation_summary),
                ("testing", testing_summary),
            ):
                missing_columns = [
                    column for column in required_columns if column not in split_summary.columns
                ]
                if missing_columns:
                    raise ValueError(
                        f"{split_name}.csv is missing required columns from train.csv: {missing_columns}"
                    )

            self._state.selected_target_column = target_column
            self._state.selected_feature_columns = feature_columns

            schema_report_path = Path(self._runtime_paths.artifacts_dir) / "schema_summary.json"
            write_text(
                schema_report_path,
                json.dumps(
                    {
                        "target_column": target_column,
                        "feature_columns": feature_columns,
                        "summaries": {
                            key: value.model_dump()
                            for key, value in self._state.dataset_summaries.items()
                        },
                    },
                    indent=2,
                ),
            )

            self._log_json(
                "schema_stage",
                {
                    "target_column": target_column,
                    "feature_columns": feature_columns,
                    "summaries": {
                        key: value.model_dump()
                        for key, value in self._state.dataset_summaries.items()
                    },
                },
            )
            self._mark_stage_finished(stage, started, success=True)
        except Exception as exc:
            self._mark_stage_finished(stage, started, success=False, error_message=str(exc))
            raise

    async def _run_generate_stage(self, stage: StageName) -> None:
        started = self._mark_stage_running(stage)
        try:
            self._emit_progress(f"Invoking coding agent for stage {stage.value}")
            if stage == StageName.GENERATE_MODEL:
                prompt = build_model_generation_prompt(
                    self._state, self._runtime_paths, self._state.run_id
                )
            elif stage == StageName.GENERATE_TRAIN:
                prompt = build_training_generation_prompt(
                    self._state,
                    self._runtime_paths,
                    self._state.run_id,
                )
            elif stage == StageName.GENERATE_EVAL:
                prompt = build_evaluation_generation_prompt(
                    self._state, self._runtime_paths, self._state.run_id
                )
            else:
                raise ValueError(f"Invalid generate stage: {stage}")

            result = await Runner.run(self._agents.coding, prompt)
            self._state.token_usage.add(result.context_wrapper.usage)
            script = result.final_output_as(GeneratedScript)

            expected_filename = self._script_filename_for_stage(stage)
            if script.filename != expected_filename:
                script.filename = expected_filename

            script_abs_path = (self.project_root / script.filename).resolve()
            write_text(script_abs_path, script.python_script_content)
            self._emit_progress(f"Wrote generated script: {script.filename}")

            record = ScriptRecord(
                stage=stage,
                filename=script.filename,
                purpose=script.purpose,
                entrypoint_behavior=script.entrypoint_behavior,
                expected_output_artifacts=script.expected_output_artifacts,
                sha256=self._sha256_text(script.python_script_content),
                generated_at=utc_now_iso(),
            )
            self._state.scripts[stage.value] = record

            self._log_json(
                f"{stage.value.lower()}_agent_output",
                {
                    "prompt": prompt,
                    "script": script.model_dump(),
                    "usage_snapshot": self._state.token_usage.model_dump(),
                    "script_sha256": record.sha256,
                },
            )

            self._mark_stage_finished(stage, started, success=True)
        except Exception as exc:
            self._mark_stage_finished(stage, started, success=False, error_message=str(exc))
            raise

    async def _patch_script_once(
        self,
        stage: StageName,
        script_record: ScriptRecord,
        execution_result: ExecutionResult,
    ) -> ScriptRecord:
        script_path = (self.project_root / script_record.filename).resolve()
        script_content = script_path.read_text(encoding="utf-8")
        stdout_text, stderr_text = self._execution_agent.read_logs(execution_result)

        prompt = build_tuning_prompt(
            stage=stage,
            filename=script_record.filename,
            script_content=script_content,
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            expected_artifacts=script_record.expected_output_artifacts,
        )
        self._emit_progress(
            f"Invoking tuning agent to repair {script_record.filename} for {stage.value}"
        )
        result = await Runner.run(self._agents.tuning, prompt)
        self._state.token_usage.add(result.context_wrapper.usage)
        patch = result.final_output_as(PatchedScript)

        if patch.filename != script_record.filename:
            patch.filename = script_record.filename

        write_text(script_path, patch.python_script_content)
        self._emit_progress(f"Applied patch to {script_record.filename}")

        expected_artifacts = (
            patch.expected_output_artifacts
            if patch.expected_output_artifacts
            else script_record.expected_output_artifacts
        )

        updated = ScriptRecord(
            stage=script_record.stage,
            filename=script_record.filename,
            purpose=script_record.purpose,
            entrypoint_behavior=script_record.entrypoint_behavior,
            expected_output_artifacts=expected_artifacts,
            sha256=self._sha256_text(patch.python_script_content),
            generated_at=utc_now_iso(),
        )

        self._log_json(
            f"{stage.value.lower()}_repair",
            {
                "prompt": prompt,
                "patch": patch.model_dump(),
                "script_sha256": updated.sha256,
                "usage_snapshot": self._state.token_usage.model_dump(),
            },
        )
        return updated

    async def _run_execute_stage(self, stage: StageName) -> None:
        started = self._mark_stage_running(stage)
        try:
            generator_stage = self._generator_stage_for_execution(stage)
            script_record = self._state.scripts.get(generator_stage.value)
            if script_record is None:
                raise RuntimeError(f"Missing generated script for {generator_stage.value}")

            self._repair_stage = stage
            record = self._state.stage_record(stage)

            for attempt in range(1, self._state.max_attempts + 1):
                record.attempts = attempt
                self._persist_state()
                self._emit_progress(
                    f"{stage.value}: running attempt {attempt}/{self._state.max_attempts}"
                )

                execution_result = self._execution_agent.execute(
                    stage=stage,
                    script_filename=script_record.filename,
                    expected_artifacts=script_record.expected_output_artifacts,
                    env=self._script_env(),
                    timeout_sec=self.script_timeout_sec,
                    attempt=attempt,
                )

                self._log_json(
                    f"{stage.value.lower()}_execution_{attempt}",
                    execution_result.model_dump(),
                )

                validation_error: str | None = None
                if execution_result.succeeded:
                    if stage == StageName.EXECUTE_TRAIN:
                        training_summary = parse_training_summary(
                            Path(self._runtime_paths.artifacts_dir) / "training_summary.json"
                        )
                        if not training_summary.ok or not training_summary.success:
                            validation_error = training_summary.message
                    elif stage == StageName.EXECUTE_EVAL:
                        metrics_summary = parse_metrics(
                            Path(self._runtime_paths.run_dir) / "metrics.json"
                        )
                        if not metrics_summary.ok or not metrics_summary.success:
                            validation_error = metrics_summary.message

                if execution_result.succeeded and validation_error is None:
                    self._state.notes.append(f"{stage.value} succeeded on attempt {attempt}")
                    self._repair_stage = None
                    self._mark_stage_finished(stage, started, success=True)
                    return

                if execution_result.succeeded and validation_error is not None:
                    error_message = (
                        f"Execution succeeded but outputs failed validation "
                        f"(attempt {attempt}/{self._state.max_attempts}): {validation_error}"
                    )
                    record.last_error = error_message
                    self._persist_state()

                    if attempt >= self._state.max_attempts:
                        self._repair_stage = None
                        self._mark_stage_finished(
                            stage, started, success=False, error_message=error_message
                        )
                        raise RuntimeError(error_message)

                    script_record = await self._patch_script_once(
                        stage, script_record, execution_result
                    )
                    self._state.scripts[generator_stage.value] = script_record
                    self._state.notes.append(
                        f"Patched {script_record.filename} after validation failure in {stage.value} attempt {attempt}"
                    )
                    self._persist_state()
                    continue

                stdout_text, stderr_text = self._execution_agent.read_logs(execution_result)
                error_message = (
                    f"Execution failed (attempt {attempt}/{self._state.max_attempts}) with "
                    f"exit_code={execution_result.exit_code}; missing_artifacts={execution_result.missing_artifacts}"
                )
                record.last_error = error_message
                self._persist_state()

                if attempt >= self._state.max_attempts:
                    self._repair_stage = None
                    self._mark_stage_finished(
                        stage, started, success=False, error_message=error_message
                    )
                    raise RuntimeError(
                        f"{stage.value} failed after {attempt} attempts. "
                        f"Last stderr:\n{stderr_text}\nLast stdout:\n{stdout_text}"
                    )

                script_record = await self._patch_script_once(
                    stage, script_record, execution_result
                )
                self._state.scripts[generator_stage.value] = script_record
                self._state.notes.append(
                    f"Patched {script_record.filename} after {stage.value} attempt {attempt}"
                )
                self._persist_state()

            raise RuntimeError(f"Unexpected control flow in execute stage: {stage.value}")
        except Exception as exc:
            if self._state.stage_record(stage).status == StageStatus.RUNNING:
                self._mark_stage_finished(stage, started, success=False, error_message=str(exc))
            raise

    async def _run_report_stage(self) -> None:
        stage = StageName.REPORT
        started = self._mark_stage_running(stage)
        try:
            report = {
                "run_id": self._state.run_id,
                "started_at": self._state.started_at,
                "finished_at": utc_now_iso(),
                "project_root": self._state.project_root,
                "data_paths": self._state.data_paths,
                "stage_statuses": {
                    key: value.model_dump() for key, value in self._state.stage_statuses.items()
                },
                "scripts": {key: value.model_dump() for key, value in self._state.scripts.items()},
                "selected_target_column": self._state.selected_target_column,
                "selected_feature_columns": self._state.selected_feature_columns,
                "human_task_spec": (
                    self._state.human_task_spec.model_dump()
                    if self._state.human_task_spec
                    else None
                ),
                "token_usage": self._state.token_usage.model_dump(),
                "total_runtime_sec": time.perf_counter() - self._run_wall_clock_start,
                "paths": self._runtime_paths.model_dump(),
                "training_summary": None,
                "metrics_summary": None,
                "notes": self._state.notes,
            }
            training_summary = parse_training_summary(
                Path(self._runtime_paths.artifacts_dir) / "training_summary.json"
            )
            if training_summary.ok:
                report["training_summary"] = training_summary.model_dump()

            metrics_summary = parse_metrics(Path(self._runtime_paths.run_dir) / "metrics.json")
            if metrics_summary.ok:
                report["metrics_summary"] = metrics_summary.model_dump()
            self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            self._log_json("final_report", report)
            self._mark_stage_finished(stage, started, success=True)
        except Exception as exc:
            self._mark_stage_finished(stage, started, success=False, error_message=str(exc))
            raise

    async def _run_one_stage(self, stage: StageName) -> None:
        if stage == StageName.SCHEMA:
            await self._run_schema_stage()
            return
        if stage in {StageName.GENERATE_MODEL, StageName.GENERATE_TRAIN, StageName.GENERATE_EVAL}:
            await self._run_generate_stage(stage)
            return
        if stage in {StageName.EXECUTE_TRAIN, StageName.EXECUTE_EVAL}:
            await self._run_execute_stage(stage)
            return
        if stage == StageName.REPORT:
            await self._run_report_stage()
            return
        raise ValueError(f"Unsupported stage: {stage}")

    async def run(self) -> RunState:
        """Execute stages until completion or failure."""
        self._emit_progress("Pipeline run started")
        while True:
            preferred = self._next_pending_stage()
            if preferred is None:
                break

            decision = await self._query_supervisor(preferred)
            if decision.action == "abort":
                raise RuntimeError(f"Supervisor aborted run: {decision.rationale}")

            if decision.action == "complete" and self._all_completed():
                break

            if decision.action == "repair" and self._repair_stage is not None:
                chosen = self._repair_stage
            else:
                chosen = preferred

            self._emit_progress(f"Executing stage {chosen.value}")
            await self._run_one_stage(chosen)

        self._state.total_runtime_sec = time.perf_counter() - self._run_wall_clock_start
        self._persist_state()
        self._emit_progress(f"Pipeline run completed in {self._state.total_runtime_sec:.1f}s")
        return self._state


def find_latest_state_file(project_root: Path) -> Path | None:
    """Find the most recently modified run state file."""
    runs_root = project_root / "runs"
    if not runs_root.exists():
        return None

    candidates = list(runs_root.glob("*/state.json"))
    if not candidates:
        return None

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


async def run_supervisor(
    project_root: Path,
    model: str,
    max_attempts: int,
    script_timeout_sec: int,
    resume_state_path: Path | None,
    human_task_spec: HumanTaskSpec | None = None,
    scale_y: bool = False,
) -> RunState:
    """Convenience wrapper for CLI usage."""
    orchestrator = SupervisorOrchestrator(
        project_root=project_root,
        model=model,
        max_attempts=max_attempts,
        script_timeout_sec=script_timeout_sec,
        resume_state_path=resume_state_path,
        human_task_spec=human_task_spec,
        scale_y=scale_y,
    )
    return await orchestrator.run()


def run_supervisor_sync(
    project_root: Path,
    model: str,
    max_attempts: int,
    script_timeout_sec: int,
    resume_state_path: Path | None,
    human_task_spec: HumanTaskSpec | None = None,
    scale_y: bool = False,
) -> RunState:
    """Synchronous wrapper for script entrypoints."""
    return asyncio.run(
        run_supervisor(
            project_root=project_root,
            model=model,
            max_attempts=max_attempts,
            script_timeout_sec=script_timeout_sec,
            resume_state_path=resume_state_path,
            human_task_spec=human_task_spec,
            scale_y=scale_y,
        )
    )
