"""Tests for local CHF tool helpers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from chf_multi_agents.tools import PathGuard, PathGuardError, summarize_csv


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
        assert False, "Expected PathGuardError for blocked write path"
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
