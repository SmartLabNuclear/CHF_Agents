"""Convenience script for running the CHF multi-agent supervisor pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Support running from the openai-agents-python repo without editable install.
REPO_SRC_ROOT = PROJECT_ROOT.parents[1] / "src"
if REPO_SRC_ROOT.exists() and str(REPO_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_SRC_ROOT))

from src.cli import main


if __name__ == "__main__":
    main()
