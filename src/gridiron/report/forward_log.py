"""Append-only log of what the **served** model said before each game (AUDIT.md M1).

The board's track record used to come only from ``oos_predictions.parquet`` — a
walk-forward backtest written by ``gridiron train``: honest out of sample, but a
different model from the one on the board, written retroactively, and frozen until the
next retrain. This log is the forward test. Every time ``gridiron report`` builds a
board, each projected player whose game has **not yet kicked off** gets a row:

    season, week, player_id, team, target, active_pred, generated_at, kickoff_utc,
    model_created_at

Rows are only ever added. Grading uses the latest row per ``(season, week, player_id,
target)`` generated before kickoff, so re-running the board on Saturday supersedes
Wednesday's numbers without erasing them.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from gridiron.paths import DERIVED_DIR

FORWARD_LOG_PATH = DERIVED_DIR / "forward_log.parquet"

_SCHEMA = {
    "season": pl.Int32,
    "week": pl.Int32,
    "player_id": pl.Utf8,
    "team": pl.Utf8,
    "target": pl.Utf8,
    "active_pred": pl.Float64,
    "generated_at": pl.Datetime("us", "UTC"),
    "kickoff_utc": pl.Datetime("us", "UTC"),
    "model_created_at": pl.Utf8,
}


def append(rows: pl.DataFrame, path: Path = FORWARD_LOG_PATH) -> int:
    """Append rows whose ``generated_at`` is strictly before ``kickoff_utc``; returns how
    many were written. Rows at or after kickoff are refused — a log that can be written
    after the game is not a forward test."""
    rows = rows.select([pl.col(c).cast(t) for c, t in _SCHEMA.items()])
    rows = rows.filter(pl.col("kickoff_utc").is_not_null() & (pl.col("generated_at") < pl.col("kickoff_utc")))
    if rows.height == 0:
        return 0
    existing = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=_SCHEMA)
    combined = pl.concat([existing.select(list(_SCHEMA)), rows], how="vertical_relaxed")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    combined.write_parquet(tmp)
    os.replace(tmp, path)  # atomic: a crash mid-write never truncates the log
    return rows.height


def load_latest(path: Path = FORWARD_LOG_PATH) -> pl.DataFrame:
    """The last pre-kickoff prediction per ``(season, week, player_id, target)``, in the
    track-record shape ``player_panel.track_record`` reads."""
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(path)
    if df.height == 0:
        return df
    return (
        df.filter(pl.col("generated_at") < pl.col("kickoff_utc"))
        .sort("generated_at")
        .group_by(["season", "week", "player_id", "target"])
        .agg(pl.col("active_pred").last())
    )


def now() -> datetime:
    return datetime.now(UTC)
