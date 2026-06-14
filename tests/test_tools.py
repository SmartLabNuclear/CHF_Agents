"""Tests for local CHF tool helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools import (  # noqa: E402
    PathGuard,
    PathGuardError,
    parse_metrics,
    parse_training_summary,
    summarize_csv,
)


def test_path_guard_blocks_outside_write(tmp_path: Path) -> None:
    """Path guard should block writes outside configured roots."""
    root = tmp_path / "project"
    data = root / "data"
    generated = root / "generated"
    run_dir = root / "runs" / "r1"

    data.mkdir(parents=True)
    generated.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    guard = PathGuard(
        project_root=root,
        read_roots=[root, data, generated, run_dir],
        write_roots=[generated, run_dir],
    )

    allowed = guard.resolve_write_path("generated/r1/script.py")
    assert allowed.as_posix().endswith("generated/r1/script.py")

    blocked = root.parent / "outside.txt"
    try:
        guard.resolve_write_path(blocked)
        raise AssertionError("Expected PathGuardError for blocked write path")
    except PathGuardError:
        pass


def test_summarize_csv_prefers_chf_target(tmp_path: Path) -> None:
    """CSV summary should detect CHF as target if present."""
    sample = tmp_path / "sample.csv"
    sample.write_text(
        "feat_a,feat_b,CHF\n1.0,2.0,10\n2.0,3.0,11\n",
        encoding="utf-8",
    )

    summary = summarize_csv(sample)
    assert summary.suggested_target_column == "CHF"
    assert "feat_a" in summary.numeric_columns
    assert "CHF" in summary.numeric_columns


def test_summarize_csv_falls_back_last_numeric(tmp_path: Path) -> None:
    """CSV summary should fallback to last numeric column."""
    sample = tmp_path / "fallback.csv"
    sample.write_text(
        "name,feature_x,feature_y\na,1,7\nb,2,8\n",
        encoding="utf-8",
    )

    summary = summarize_csv(sample)
    assert summary.suggested_target_column == "feature_y"


def test_parse_training_summary_reads_runtime_fields(tmp_path: Path) -> None:
    """Training summary parser should read required runtime fields."""
    payload = {
        "training_runtime_sec": 12.5,
        "prediction_runtime_sec": 0.3,
        "total_runtime_sec": 12.8,
    }
    path = tmp_path / "training_summary.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    summary = parse_training_summary(path)
    assert summary.ok is True
    assert summary.success is True
    assert summary.training_runtime_sec == 12.5
    assert summary.prediction_runtime_sec == 0.3
    assert summary.total_runtime_sec == 12.8


def test_parse_metrics_reads_rmse_mae_r2(tmp_path: Path) -> None:
    """Metrics parser should require rmse, mae, and r2."""
    payload = {"rmse": 1.2, "mae": 0.8, "r2": 0.91}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    summary = parse_metrics(path)
    assert summary.ok is True
    assert summary.success is True
    assert summary.rmse == 1.2
    assert summary.mae == 0.8
    assert summary.r2 == 0.91


def test_parse_metrics_accepts_nested_metrics_object(tmp_path: Path) -> None:
    """Metrics parser should accept evaluate.py nested metrics payload."""
    payload = {
        "status": "ok",
        "metrics": {
            "rmse": 246.59,
            "mae": 150.72,
            "r2": 0.97,
        },
    }
    path = tmp_path / "metrics_nested.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    summary = parse_metrics(path)
    assert summary.ok is True
    assert summary.success is True
    assert summary.rmse == 246.59
    assert summary.mae == 150.72
    assert summary.r2 == 0.97
