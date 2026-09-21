"""Canonical row schema for the ``signals`` table (contracts/signals.md).

One physical table carries all four signal types (``availability``,
``usage_given_active``, ``beneficiary``, ``role_change``). Columns that only apply to
one type are null on rows of every other type — this is a deliberate width-over-count
tradeoff so the whole archive lives in one Parquet/DuckDB object with one grain
``(season, week, player_id, signal_type)`` per the contract, instead of four tables a
consumer has to know to union.

Every row carries the contract's common fields (``observed_at``, ``confidence``,
``backtestable``, ``supersedes``) regardless of type.
"""

from __future__ import annotations

import hashlib
from datetime import datetime

import polars as pl

# Column order matches the grouping in contracts/signals.md: keys, then per-type
# fields in the order they appear there, then the common tail.
SIGNALS_SCHEMA: dict[str, pl.DataType] = {
    "signal_id": pl.Utf8,
    "season": pl.Int32,
    "week": pl.Int32,
    "player_id": pl.Utf8,
    "signal_type": pl.Utf8,
    # availability
    "p_active": pl.Float64,
    "report_status": pl.Utf8,
    "practice_status": pl.Utf8,
    "p_active_source": pl.Utf8,
    # usage_given_active
    "p_used": pl.Float64,
    "usage_threshold": pl.Utf8,
    # beneficiary
    "absent_player_id": pl.Utf8,
    "beneficiary_player_id": pl.Utf8,
    "work_type": pl.Utf8,
    "expected_uplift": pl.Float64,
    # role_change (live-only)
    "role_change_description": pl.Utf8,
    "role_change_direction": pl.Utf8,
    "role_change_evidence": pl.Utf8,
    # common tail
    "confidence": pl.Float64,
    "source_url": pl.Utf8,
    "observed_at": pl.Datetime(time_unit="us", time_zone="UTC"),
    "backtestable": pl.Boolean,
    "supersedes": pl.Utf8,
}

SIGNAL_TYPES = ("availability", "usage_given_active", "beneficiary", "role_change")


def signal_id(*parts: object) -> str:
    """Deterministic surrogate key so re-running the pipeline reproduces identical
    IDs (idempotent writes) instead of a fresh UUID every build."""
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=SIGNALS_SCHEMA)


def finalize(df: pl.DataFrame) -> pl.DataFrame:
    """Cast/reorder an arbitrary-column frame onto the canonical schema, filling any
    column the caller didn't populate with nulls of the right dtype."""
    missing = {c: pl.lit(None, dtype=t) for c, t in SIGNALS_SCHEMA.items() if c not in df.columns}
    if missing:
        df = df.with_columns(**missing)
    df = df.select(list(SIGNALS_SCHEMA.keys()))
    for col, dtype in SIGNALS_SCHEMA.items():
        if df.schema[col] != dtype:
            df = df.with_columns(pl.col(col).cast(dtype, strict=False))
    return df


def utc_now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
