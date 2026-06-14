"""Command-line entrypoint for the CHF multi-agent pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .schemas import HumanTaskSpec, parse_human_task_spec_json
from .supervisor import find_latest_state_file, run_supervisor_sync
from .tools import parse_metrics, parse_training_summary


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _env_flag(name: str, default: bool) -> bool:
    """Parse a boolean environment flag with a fallback default."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Run the supervisor-centric CHF deep-ensemble multi-agent pipeline.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=_default_project_root(),
        help="Root directory of this CHF project (default: examples/chf_multi_agents).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("CHF_AGENT_MODEL", "gpt-5-mini"),
        help="Model name for supervisor/coding/tuning agents.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="Max repair attempts per execution stage.",
    )
    parser.add_argument(
        "--script-timeout-sec",
        type=int,
        default=3600,
        help="Timeout in seconds for generated script execution.",
    )
    parser.add_argument(
        "--resume-state",
        type=Path,
        default=None,
        help="Path to an existing runs/<timestamp>/state.json to resume.",
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Resume from the most recently modified runs/*/state.json.",
    )
    task_group = parser.add_mutually_exclusive_group()
    task_group.add_argument(
        "--task-spec-json",
        type=str,
        default=None,
        help="Strict JSON task specification.",
    )
    task_group.add_argument(
        "--task-spec-file",
        type=Path,
        default=None,
        help="Path to a JSON file with strict task specification.",
    )
    scale_y_default = _env_flag("CHF_SCALE_Y", False)
    scale_y_group = parser.add_mutually_exclusive_group()
    scale_y_group.add_argument(
        "--scale-y",
        dest="scale_y",
        action="store_true",
        default=scale_y_default,
        help="Scale the target y during training (also configurable via CHF_SCALE_Y).",
    )
    scale_y_group.add_argument(
        "--no-scale-y",
        dest="scale_y",
        action="store_false",
        help="Disable target scaling during training.",
    )
    return parser


def main() -> None:
    """Run the CHF pipeline and print a concise completion summary."""
    parser = build_parser()
    args = parser.parse_args()

    resume_state: Path | None = args.resume_state
    if args.resume_latest:
        latest = find_latest_state_file(args.project_root.resolve())
        if latest is None:
            raise FileNotFoundError("No existing runs/*/state.json found for --resume-latest")
        resume_state = latest

    task_spec_raw: str | None = args.task_spec_json
    if args.task_spec_file is not None:
        task_spec_raw = args.task_spec_file.read_text(encoding="utf-8").strip()
    task_spec: HumanTaskSpec | None = parse_human_task_spec_json(task_spec_raw)

    state = run_supervisor_sync(
        project_root=args.project_root.resolve(),
        model=str(args.model),
        max_attempts=int(args.max_attempts),
        script_timeout_sec=int(args.script_timeout_sec),
        resume_state_path=resume_state.resolve() if resume_state else None,
        human_task_spec=task_spec,
        scale_y=bool(args.scale_y),
    )

    summary = {
        "run_id": state.run_id,
        "run_dir": state.run_dir,
        "report_path": str(Path(state.run_dir) / "report.json"),
        "stage_statuses": {
            name: record.status.value for name, record in state.stage_statuses.items()
        },
        "token_usage": state.token_usage.model_dump(),
        "human_task_spec": (state.human_task_spec.model_dump() if state.human_task_spec else None),
        "scale_y": bool(args.scale_y),
    }
    training_summary = parse_training_summary(
        Path(state.run_dir) / "artifacts" / "training_summary.json"
    )
    if training_summary.ok:
        summary["training_summary"] = {
            "training_runtime_sec": training_summary.training_runtime_sec,
            "prediction_runtime_sec": training_summary.prediction_runtime_sec,
            "total_runtime_sec": training_summary.total_runtime_sec,
        }

    metrics_summary = parse_metrics(Path(state.run_dir) / "metrics.json")
    if metrics_summary.ok:
        summary["metrics_summary"] = {
            "rmse": metrics_summary.rmse,
            "mae": metrics_summary.mae,
            "r2": metrics_summary.r2,
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
