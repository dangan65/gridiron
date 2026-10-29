"""Central path definitions.

Every path in this project is resolved from the repo root (the directory
containing ``pyproject.toml``), never from the process's current working
directory, so the CLI behaves identically whether invoked as
``uv run gridiron ...`` from the repo root or from anywhere else.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    """An environment override for a *writable* location. Exists so the test suite can
    point every write at a scratch directory (tests/conftest.py) — the suite once rewrote
    the real ``data/derived/signals/`` on every run. Unset in normal use."""
    value = os.environ.get(var)
    return Path(value) if value else default


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError(f"gridiron: could not locate project root above {here}")


PROJECT_ROOT = _find_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
NFLVERSE_RAW_DIR = RAW_DIR / "nflverse"
NEWS_RAW_DIR = RAW_DIR / "news"
LOG_DIR = _env_path("GRIDIRON_LOG_DIR", DATA_DIR / "logs")
SUSPICIOUS_LOG = LOG_DIR / "suspicious_content.log"
DUCKDB_PATH = _env_path("GRIDIRON_DUCKDB_PATH", DATA_DIR / "gridiron.duckdb")

DERIVED_DIR = _env_path("GRIDIRON_DERIVED_DIR", DATA_DIR / "derived")
SIGNALS_DIR = DERIVED_DIR / "signals"
FEATURES_DIR = DERIVED_DIR / "features"

# Phase 4 — trained artifacts. Flat files directly under models/ (not per-target
# subdirectories), matching the repo's existing .gitignore pattern (models/*.txt,
# models/*.json, models/*.pkl, everything except models/.gitkeep).
MODELS_DIR = PROJECT_ROOT / "models"

#: Walk-forward out-of-sample predictions, written by `gridiron train` and read by the
#: weekly board's per-player track record. Separate from models/ because it is evidence
#: about the model rather than part of it.
OOS_PREDICTIONS_PATH = DERIVED_DIR / "oos_predictions.parquet"
