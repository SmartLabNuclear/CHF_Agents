"""Tests for strict human-in-the-loop task spec parsing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import parse_human_task_spec_json


def test_parse_strict_task_spec() -> None:
    """Strict JSON task spec should parse with expected field values."""
    task_spec = parse_human_task_spec_json(
        """
        {
          "input": ["a", "b", "c"],
          "output": "CHF",
          "data_already_normalized": true
        }
        """
    )
    assert task_spec is not None
    assert task_spec.input == ["a", "b", "c"]
    assert task_spec.output == "CHF"
    assert task_spec.data_already_normalized is True


def test_parse_strict_task_spec_rejects_output_in_inputs() -> None:
    """Output column should not appear in input list."""
    with pytest.raises(ValueError):
        parse_human_task_spec_json(
            """
            {
              "input": ["x1", "CHF"],
              "output": "chf"
            }
            """
        )


def test_parse_strict_task_spec_rejects_duplicate_inputs() -> None:
    """Input columns should be unique by exact string value."""
    with pytest.raises(ValueError):
        parse_human_task_spec_json(
            """
            {
              "input": ["Mass Flux", "Mass Flux"],
              "output": "CHF"
            }
            """
        )


def test_parse_strict_task_spec_blank_returns_none() -> None:
    """Blank or missing JSON payload should return None."""
    assert parse_human_task_spec_json(None) is None
    assert parse_human_task_spec_json("   ") is None


def test_parse_strict_task_spec_rejects_invalid_shape() -> None:
    """Invalid JSON task spec should raise a validation error wrapper."""
    with pytest.raises(ValueError):
        parse_human_task_spec_json(
            """
            {
              "input": [],
              "output": ""
            }
            """
        )
