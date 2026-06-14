"""Agent definitions and prompt builders for CHF multi-agent orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents import Agent

from .schemas import (
    GeneratedScript,
    PatchedScript,
    RunState,
    RuntimePaths,
    StageName,
    SupervisorDecision,
)


@dataclass
class AgentBundle:
    """Container for the three primary agents."""

    supervisor: Agent[Any]
    coding: Agent[Any]
    tuning: Agent[Any]


def build_agents(model: str, tools: list[Any]) -> AgentBundle:
    """Construct supervisor, coding, and tuning agents."""
    supervisor = Agent(
        name="CHF Supervisor Agent",
        model=model,
        instructions=(
            "You are the supervisor agent for a CHF deep-ensemble project. "
            "Decide the next action using the ordered workflow and current run state. "
            "Actions must be one of: run_stage, repair, complete, abort. "
            "Respect strict stage order unless a repair is explicitly required for the failing stage."
        ),
        output_type=SupervisorDecision,
    )

    coding = Agent(
        name="CHF Coding Agent",
        model=model,
        instructions=(
            "Generate complete standalone Python scripts for a CHF regression pipeline. "
            "Always return valid Python source in `python_script_content` without markdown fences. "
            "Do not provide pseudocode. "
            "Use only standard dependencies requested by the prompt. "
            "Script files must remain under generated/."
        ),
        tools=tools,
        output_type=GeneratedScript,
    )

    tuning = Agent(
        name="CHF Tuning Agent",
        model=model,
        instructions=(
            "Patch failing Python scripts using the provided error logs and script content. "
            "Return complete corrected script source, not a diff. "
            "Preserve the required artifact contract and keep file paths under generated/."
        ),
        tools=tools,
        output_type=PatchedScript,
    )

    return AgentBundle(supervisor=supervisor, coding=coding, tuning=tuning)


def build_supervisor_decision_prompt(
    state: RunState,
    preferred_next_stage: StageName,
    repair_stage: StageName | None,
) -> str:
    """Build the supervisor prompt for next-action selection."""
    statuses = {stage: record.model_dump() for stage, record in state.stage_statuses.items()}
    human_task_spec = (
        json.dumps(state.human_task_spec.model_dump(), indent=2)
        if state.human_task_spec
        else "None provided."
    )
    return (
        "Decide the next action for this workflow.\n\n"
        f"Preferred next stage: {preferred_next_stage.value}\n"
        f"Repair target stage: {repair_stage.value if repair_stage else 'NONE'}\n"
        "Workflow order: SCHEMA -> GENERATE_MODEL -> GENERATE_TRAIN -> EXECUTE_TRAIN -> "
        "GENERATE_EVAL -> EXECUTE_EVAL -> REPORT.\n"
        "Rules:\n"
        "1) Choose run_stage with the preferred next stage when healthy.\n"
        "2) Choose repair with the repair stage when there is an execution failure.\n"
        "3) Choose complete only when all stages are completed.\n"
        "4) Choose abort only for unrecoverable state issues.\n\n"
        f"Human strict task spec:\n{human_task_spec}\n\n"
        f"Current stage status JSON:\n{json.dumps(statuses, indent=2)}"
    )


def _common_script_header(
    state: RunState,
    runtime_paths: RuntimePaths,
    run_id: str,
) -> str:
    """Build common generation context with runtime constraints."""
    human_task_spec = (
        json.dumps(state.human_task_spec.model_dump(), indent=2)
        if state.human_task_spec
        else "None provided."
    )
    return (
        f"Run ID: {run_id}\n"
        f"Project root: {runtime_paths.project_root}\n"
        "Fixed dataset paths:\n"
        f"- train: {runtime_paths.train_csv}\n"
        f"- validation: {runtime_paths.validation_csv}\n"
        f"- testing: {runtime_paths.testing_csv}\n"
        "Output locations:\n"
        f"- run dir: {runtime_paths.run_dir}\n"
        f"- logs dir: {runtime_paths.logs_dir}\n"
        f"- artifacts dir: {runtime_paths.artifacts_dir}\n"
        f"- plots dir: {runtime_paths.plots_dir}\n"
        f"- checkpoints dir: {runtime_paths.checkpoints_dir}\n"
        f"- generated dir: {runtime_paths.generated_dir}\n"
        "Runtime environment variables set by the orchestrator:\n"
        "CHF_PROJECT_ROOT, CHF_DATA_DIR, CHF_TRAIN_CSV, CHF_VALIDATION_CSV, CHF_TESTING_CSV, "
        "CHF_RUN_DIR, CHF_LOGS_DIR, CHF_ARTIFACTS_DIR, CHF_PLOTS_DIR, CHF_CHECKPOINTS_DIR, "
        "CHF_GENERATED_DIR, CHF_RUN_ID, CHF_RANDOM_SEED, CHF_HUMAN_TASK_SPEC_JSON, "
        "CHF_TRAIN_LOG_INTERVAL_EPOCHS.\n"
        "Assume no internet access.\n"
        f"Human strict task spec:\n{human_task_spec}\n"
        "The generated scripts must honor these human requirements unless they conflict with "
        "dataset reality or execution safety."
    )


def build_model_generation_prompt(
    state: RunState,
    runtime_paths: RuntimePaths,
    run_id: str,
) -> str:
    """Prompt for generating `model.py`."""
    target_hint = state.selected_target_column or "<auto-detect in train script>"
    feature_hint = state.selected_feature_columns
    return (
        "Generate a standalone script for model definitions.\n\n"
        f"{_common_script_header(state, runtime_paths, run_id)}\n\n"
        "Required output schema fields:\n"
        f"- filename must be exactly: generated/{run_id}/model.py\n"
        "- purpose, entrypoint_behavior, expected_output_artifacts, python_script_content\n\n"
        "Script requirements:\n"
        "1) Implement a PyTorch MLP regressor whose forward pass outputs mean and log-variance.\n"
        "2) Include Gaussian NLL loss helper and uncertainty-safe utilities.\n"
        "3) Include deterministic seeding utility.\n"
        "4) Support activations: relu, gelu, elu, silu, tanh.\n"
        "5) MUST define a top-level factory function exactly named build_model(...) that returns "
        "a torch.nn.Module for regression with uncertainty output.\n"
        "6) build_model(...) must accept this direct-call signature used by train scripts: "
        "build_model(input_dim, hidden_layers=..., hidden_units=..., dropout=..., activation=...). "
        "It may internally map these args into dataclass/config objects.\n"
        "7) Also provide create_regression_model = build_model for compatibility.\n"
        "8) Keep script importable by train/eval scripts.\n"
        "9) Include __main__ behavior that prints a short self-check summary.\n\n"
        f"Target hint from schema stage: {target_hint}\n"
        f"Feature hint from schema stage: {feature_hint}\n"
        "Set expected_output_artifacts to an empty list for this script."
    )


def build_training_generation_prompt(
    state: RunState,
    runtime_paths: RuntimePaths,
    run_id: str,
) -> str:
    """Prompt for generating `train_ensemble.py`."""
    schema_json = json.dumps(
        {name: summary.model_dump() for name, summary in state.dataset_summaries.items()},
        indent=2,
    )

    run_rel = Path(runtime_paths.run_dir).relative_to(Path(runtime_paths.project_root)).as_posix()
    expected_artifacts = [
        f"{run_rel}/artifacts/best_config.json",
        f"{run_rel}/artifacts/x_scaler.pkl",
        f"{run_rel}/artifacts/y_scaler.pkl",
        f"{run_rel}/artifacts/training_summary.json",
        f"{run_rel}/checkpoints/member_0.pt",
        f"{run_rel}/predictions_test.csv",
    ]
    task_spec = state.human_task_spec

    scaling_requirement = (
        "4) Human instruction says data are already normalized. "
        "Do not apply additional normalization/standardization to features or target, regardless of CHF_SCALE_Y. "
        "Still write x_scaler.pkl and y_scaler.pkl as identity/no-op transformers "
        "or metadata wrappers for compatibility."
        if task_spec and task_spec.data_already_normalized
        else "4) Standardize features and save x_scaler.pkl. Read CHF_SCALE_Y (default '0'): "
        "when enabled, scale the target and save y_scaler.pkl; when disabled, keep the target on its "
        "original scale and still write y_scaler.pkl as an identity/no-op transformer or metadata wrapper."
    )

    strict_column_requirement = (
        "16) If a strict task spec is provided, use its input/output columns as authoritative "
        "and fail clearly if any are missing or non-numeric."
    )
    if task_spec:
        strict_column_requirement = (
            f"16) Use these schema-selected columns exactly: "
            f"target={state.selected_target_column}, features={state.selected_feature_columns}. "
            "Fail clearly if missing in any split or if inputs are not numeric."
        )

    progress_logging_requirement = (
        "17) During each training run, print progress every 5 epochs with at least: "
        "'epoch', training loss, and validation RMSE. Use flush=True for prints."
    )
    numeric_stability_requirement = (
        "18) Add robust numerical-stability guards: clamp predicted log-variance before exp/NLL "
        "(for example to [-20, 20]), add eps in variance denominator, and use gradient clipping "
        "(e.g., torch.nn.utils.clip_grad_norm_).\n"
        "19) Add non-finite detection and recovery: if loss/predictions/metrics become NaN or Inf, "
        "do not crash. Mark that trial/member as failed, log a warning, and continue with remaining "
        "trials/members when possible.\n"
        "20) Validation RMSE computation must be NaN-safe: check arrays before sklearn metric calls; "
        "if non-finite values are found, treat val_rmse as +inf for model selection instead of raising.\n"
        "21) When all trials fail, raise a clear RuntimeError that summarizes failed configs and causes."
    )

    return (
        "Generate a standalone deep-ensemble training script.\n\n"
        f"{_common_script_header(state, runtime_paths, run_id)}\n\n"
        "Required output schema fields:\n"
        f"- filename must be exactly: generated/{run_id}/train_ensemble.py\n"
        "- expected_output_artifacts must include all required output files listed below.\n\n"
        "Hard technical requirements for the script:\n"
        "1) Read train/validation/testing CSVs from env vars with the exact fixed defaults.\n"
        "2) Auto-detect target column by case-insensitive preference [chf,q_chf,qchf,target,y]; "
        "fallback to last numeric column.\n"
        "3) Use numeric non-target columns as features by default and ignore non-numeric columns.\n"
        f"{scaling_requirement}\n"
        "5) Import model helpers from generated/<run_id>/model.py and instantiate models through a "
        "compatibility wrapper that supports both build_model and create_regression_model APIs.\n"
        "   The wrapper must try common signatures (keyword args, config dict/dataclass, positional input_dim), "
        "and if all helper signatures are incompatible, it must fallback to an internal probabilistic MLP "
        "instead of failing the whole run.\n"
        "6) Train deep ensemble (default M=5) with different seeds.\n"
        "7) Per-member objective must be Gaussian NLL using predicted mean/log-variance.\n"
        "8) Early stopping must use validation RMSE (or NLL) with patience and best-weight restore.\n"
        "9) Implement lightweight reproducible hyperparameter search (budget 10-30 trials) over: "
        "hidden_layers, hidden_units, dropout, learning_rate, weight_decay, batch_size, activation.\n"
        "10) Select best config by validation RMSE, then train final deep ensemble on that config.\n"
        "11) Predict on testing set and compute uncertainty decomposition: "
        "aleatoric=mean(member_var), epistemic=var(member_mean), total=aleatoric+epistemic.\n"
        "12) Save per-member checkpoints and predictions_test.csv with true/pred columns and uncertainty columns.\n"
        "13) Save training_summary.json containing selected target/features, best hyperparameters, and explicit "
        "wall-clock fields training_runtime_sec, prediction_runtime_sec, and total_runtime_sec.\n"
        "14) Keep dependencies to torch, numpy, pandas, sklearn, matplotlib, and stdlib only.\n"
        "15) Script must run as __main__ with no CLI args required.\n"
        f"{strict_column_requirement}\n"
        f"{progress_logging_requirement}\n\n"
        f"{numeric_stability_requirement}\n\n"
        f"Dataset schema context JSON:\n{schema_json}\n\n"
        f"Required expected_output_artifacts values:\n{json.dumps(expected_artifacts, indent=2)}"
    )


def build_evaluation_generation_prompt(
    state: RunState,
    runtime_paths: RuntimePaths,
    run_id: str,
) -> str:
    """Prompt for generating `evaluate.py`."""
    run_rel = Path(runtime_paths.run_dir).relative_to(Path(runtime_paths.project_root)).as_posix()
    expected_artifacts = [
        f"{run_rel}/metrics.json",
        f"{run_rel}/plots/parity.png",
        f"{run_rel}/plots/mape_hist.png",
        f"{run_rel}/plots/rmspe_hist.png",
    ]

    return (
        "Generate a standalone evaluation-and-plotting script.\n\n"
        f"{_common_script_header(state, runtime_paths, run_id)}\n\n"
        "Required output schema fields:\n"
        f"- filename must be exactly: generated/{run_id}/evaluate.py\n"
        "- expected_output_artifacts must include all required output files listed below.\n\n"
        "Script requirements:\n"
        "1) Load predictions_test.csv from run dir and testing CSV for feature inspection.\n"
        "2) Compute RMSE, MAE, R2, MAPE, RMSPE on testing data.\n"
        "3) Compute percent-within ±20% and ±30% bands (coverage).\n"
        "4) Save metrics.json under run dir and ensure it includes at least rmse, mae, and r2.\n"
        "5) Create parity plot y_true vs y_pred with uncertainty visualization "
        "(error bars or confidence shading) and save parity.png.\n"
        "6) Create ratio plots y_pred/y_true versus each available numeric feature and save files under plots/.\n"
        "7) Create histograms for MAPE and RMSPE and save mape_hist.png, rmspe_hist.png.\n"
        "8) Gracefully handle missing optional columns while still producing required artifacts.\n"
        "9) Keep dependencies to numpy, pandas, matplotlib, and stdlib only.\n"
        "10) Script must run as __main__ with no CLI args required.\n\n"
        f"Required expected_output_artifacts values:\n{json.dumps(expected_artifacts, indent=2)}"
    )


def build_tuning_prompt(
    stage: StageName,
    filename: str,
    script_content: str,
    stdout_text: str,
    stderr_text: str,
    expected_artifacts: list[str],
) -> str:
    """Prompt for patching a failed generated script."""
    return (
        "Patch the failing generated script.\n\n"
        f"Stage: {stage.value}\n"
        f"Filename: {filename}\n"
        f"Expected artifacts: {json.dumps(expected_artifacts)}\n\n"
        "Requirements:\n"
        "1) Return a complete corrected Python file in python_script_content.\n"
        "2) Keep the filename unchanged.\n"
        "3) Preserve the intended behavior and artifact contract.\n"
        "4) Preserve training progress logging (including periodic RMSE prints) when patching train scripts.\n"
        "5) For train scripts, preserve or add NaN/Inf safety guards (logvar clamp, finite checks, "
        "NaN-safe RMSE handling, and non-fatal failed-trial handling).\n"
        "6) Preserve CHF_SCALE_Y behavior: when enabled scale the target, when disabled keep the target on "
        "original scale, and always write y_scaler.pkl for compatibility.\n"
        "7) Preserve reviewer-required reporting fields: training_summary.json must include "
        "training_runtime_sec/prediction_runtime_sec/total_runtime_sec and metrics.json must include rmse/mae/r2.\n"
        "8) For train scripts, preserve model-constructor compatibility: support both build_model and "
        "create_regression_model helper APIs and keep an internal fallback model path so constructor "
        "signature mismatches do not cause all trials to fail.\n"
        "9) Prefer minimal, reliable fixes.\n"
        "10) Do not return markdown fences.\n\n"
        f"Current script:\n{script_content}\n\n"
        f"Captured stdout:\n{stdout_text}\n\n"
        f"Captured stderr:\n{stderr_text}"
    )
