"""Canonical row schema for the ``features`` table (contracts/features.md).

Grain: one row per ``(season, week, player_id)``, offensive skill positions
(QB/RB/WR/TE) only. Rows are emitted for every player on a roster that week
(``rosters_weekly.status IN ('ACT','INA')``, ``game_type='REG'``), whether or not he
played that week — the availability model needs the zeros, per the contract.

Column groups mirror ``contracts/features.md``'s four families in order:
Opportunity, Efficiency, Environment, Availability. ``position``/``team``/
``opponent_team`` are context columns the contract's prose assumes but its column
table does not enumerate explicitly (e.g. ``opp_pos_rank_L4`` cannot be computed or
consumed without knowing the player's own position and that week's opponent) — see
the feature-engineer's report for this called out as an assumption, not a silent
contract edit.

Two columns exist beyond the contract's literal Family-1/2 tables, both flagged as
findings in the same report rather than silently substituted:

- ``carry_share_d3`` / ``air_yards_share_d3`` — the contract's Family-1 prose states
  "every share feature ships with its 1-vs-3-week delta" but its table only spells
  out ``snap_share_d3``/``target_share_d3`` explicitly. Built for all four native
  share features for consistency with that stated principle.
- ``td_per_rz_touch_L3_dev`` — named explicitly in both ``projection-methodology``
  and the Phase 3 task brief as "the classic trap," but absent from the contract's
  Family-2 table. Built anyway (deviation-from-own-baseline, matching its four
  siblings' form exactly) since omitting the single feature both source documents
  call out by name felt like a worse failure than a column the contract didn't
  anticipate.
"""

from __future__ import annotations

import polars as pl

FEATURES_SCHEMA: dict[str, pl.DataType] = {
    # --- keys -----------------------------------------------------------------
    "season": pl.Int32,
    "week": pl.Int32,
    "player_id": pl.Utf8,
    # --- context (assumption: not in the contract's column table, required to
    # make the table usable — see module docstring) ----------------------------
    "position": pl.Utf8,
    "team": pl.Utf8,
    "opponent_team": pl.Utf8,
    # --- Family 1: Opportunity --------------------------------------------------
    "snap_share_L1": pl.Float64,
    "snap_share_L3": pl.Float64,
    "snap_share_std": pl.Float64,
    "snap_share_d3": pl.Float64,
    "target_share_L1": pl.Float64,
    "target_share_L3": pl.Float64,
    "target_share_std": pl.Float64,
    "target_share_d3": pl.Float64,
    "air_yards_share_L1": pl.Float64,
    "air_yards_share_L3": pl.Float64,
    "air_yards_share_d3": pl.Float64,  # see module docstring
    "wopr_L3": pl.Float64,
    "carry_share_L1": pl.Float64,
    "carry_share_L3": pl.Float64,
    "carry_share_std": pl.Float64,
    "carry_share_d3": pl.Float64,  # see module docstring
    "adot_L3": pl.Float64,
    "rz20_touches_L3": pl.Float64,
    "rz10_touches_L3": pl.Float64,
    "rz20_share_L3": pl.Float64,
    # --- Family 2: Efficiency (deviation from own trailing baseline) -----------
    "ypc_L3_dev": pl.Float64,
    "ypt_L3_dev": pl.Float64,
    "yac_per_rec_L3_dev": pl.Float64,
    "catch_rate_L3_dev": pl.Float64,
    "racr_L3": pl.Float64,
    "td_per_rz_touch_L3_dev": pl.Float64,  # see module docstring
    # --- Family 3: Environment ---------------------------------------------------
    "implied_team_total": pl.Float64,
    "spread_line": pl.Float64,
    "total_line": pl.Float64,
    "wind": pl.Float64,
    "wind_is_missing": pl.Boolean,
    "roof": pl.Utf8,
    "is_indoor": pl.Boolean,
    "temp": pl.Float64,
    "opp_pos_rank_L4": pl.Float64,
    # --- Family 4: Availability (from Phase 2's `signals` table) ---------------
    "p_active": pl.Float64,
    "p_used_given_active": pl.Float64,
    "report_status": pl.Utf8,
    "beneficiary_carries": pl.Float64,
    "beneficiary_targets": pl.Float64,
    "beneficiary_rz": pl.Float64,
}


def empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=FEATURES_SCHEMA)


def finalize(df: pl.DataFrame) -> pl.DataFrame:
    """Cast/reorder an arbitrary-column frame onto the canonical schema, filling any
    column the caller didn't populate with nulls of the right dtype."""
    missing = {c: pl.lit(None, dtype=t) for c, t in FEATURES_SCHEMA.items() if c not in df.columns}
    if missing:
        df = df.with_columns(**missing)
    df = df.select(list(FEATURES_SCHEMA.keys()))
    for col, dtype in FEATURES_SCHEMA.items():
        if df.schema[col] != dtype:
            df = df.with_columns(pl.col(col).cast(dtype, strict=False))
    return df
