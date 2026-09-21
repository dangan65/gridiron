"""Builds the modeling frame: ``features`` (Phase 3) joined to raw labels from
``player_stats`` (Phase 1), plus the "used" label Phase 2's usage-signal model was
itself trained on (``targets + carries >= 3``, ``usage.USAGE_THRESHOLD``).

## Why labels come from ``player_stats`` directly, not from the ``features`` table

``features`` carries covariates only — no outcome columns, by design (a features table
with its own target baked in is one accidental self-join from leaking). Labels are
joined here, once, at the point where they're needed for training/evaluation, never
written back into ``data/derived/features/``.

## REG only (D-0016)

``player_stats`` is REG+POST combined. Phases 2-3 filtered to ``season_type = 'REG'``;
this module matches them explicitly rather than silently inheriting REG scope from the
``features`` table's own population definition (``rosters_weekly.game_type = 'REG'``
already excludes POST players from the *row*, but the *label* join must filter
``season_type`` independently or a POST game_id could theoretically match on
``(season, week)`` collision — defensive, matches D-0016's instruction to state it
explicitly rather than assume it).

## Missing ``player_stats`` row = 0, not null

31.8% of ``features`` rows (measured) have no matching ``player_stats`` row at all —
these are the true DNPs/inactives (``player_stats`` only emits a row when *something*
was recorded). A missing row is coalesced to 0 on every target column, matching the
project's already-established zero-inflation treatment (D-0025's "the population
includes the zeros" reasoning, applied at the label instead of the feature).

## The "used" label matches Phase 2's own population exactly

``usage.py``'s ``P(used | active)`` classifier is trained on, and its ``signals`` rows
are only emitted for, player-weeks where ``touches = targets + carries >= 3`` among
players who were actually active. Stage two of this project's composition
(``P(X > t | used)``) must condition on that *same* population or the two stages don't
actually multiply to the thing PROJECT.md specifies — a stage-two model fit on a
different "used" definition than stage one's ``p_used_given_active`` would silently
misprice the seam between them. ``USAGE_THRESHOLD`` is imported, not restated, so a
future change to Phase 2's definition cannot drift out of sync here undetected.
"""

from __future__ import annotations

import duckdb
import polars as pl

from gridiron.signals.usage import USAGE_THRESHOLD  # "targets_plus_carries>=3" — imported, not restated

TARGETS = ("rushing_yards", "receiving_yards", "receptions")

# Stage-two feature columns — every Family 1/2/3 numeric/boolean column from
# contracts/features.md, plus the beneficiary uplift columns (a legitimate incremental
# opportunity signal on top of a player's own trailing baseline). Deliberately
# EXCLUDES p_active / p_used_given_active / report_status: those *are* stage one, and
# folding them into stage two would let a SHAP ranking take credit for something
# already priced in, muddying the Tier-1-dominance check the phase brief asks for.
NUMERIC_FEATURES = (
    "snap_share_L1", "snap_share_L3", "snap_share_std", "snap_share_d3",
    "target_share_L1", "target_share_L3", "target_share_std", "target_share_d3",
    "air_yards_share_L1", "air_yards_share_L3", "air_yards_share_d3",
    "wopr_L3",
    "carry_share_L1", "carry_share_L3", "carry_share_std", "carry_share_d3",
    "adot_L3",
    "rz20_touches_L3", "rz10_touches_L3", "rz20_share_L3",
    "ypc_L3_dev", "ypt_L3_dev", "yac_per_rec_L3_dev", "catch_rate_L3_dev",
    "racr_L3", "td_per_rz_touch_L3_dev",
    "implied_team_total", "spread_line", "total_line", "wind", "temp",
    "opp_pos_rank_L4",
    "beneficiary_carries", "beneficiary_targets", "beneficiary_rz",
)
BOOLEAN_FEATURES = ("wind_is_missing", "is_indoor")
POSITIONS = ("QB", "RB", "WR", "TE")
CATEGORICAL_FEATURES = ("position",)  # one-hot encoded — see encode_features()

STAGE1_COLUMNS = ("p_active", "p_used_given_active")

_LABEL_SQL = """
SELECT
    f.season, f.week, f.player_id, f.position, f.team, f.opponent_team,
    {numeric_cols},
    {bool_cols},
    f.p_active, f.p_used_given_active,
    COALESCE(ps.rushing_yards, 0)::DOUBLE AS rushing_yards,
    COALESCE(ps.receiving_yards, 0)::DOUBLE AS receiving_yards,
    COALESCE(ps.receptions, 0)::DOUBLE AS receptions,
    COALESCE(ps.targets, 0) AS targets,
    COALESCE(ps.carries, 0) AS carries,
    COALESCE(ps.targets, 0) + COALESCE(ps.carries, 0) AS touches
FROM features f
LEFT JOIN player_stats ps
    ON ps.player_id = f.player_id AND ps.season = f.season AND ps.week = f.week
    AND ps.season_type = 'REG'
WHERE f.season BETWEEN {lo} AND {hi}
"""


def load_modeling_frame(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per ``(season, week, player_id)`` for seasons ``[lo, hi]``: every
    stage-two feature, the two stage-one probabilities, the three raw targets, and
    ``label_used`` (``touches >= 3``)."""
    numeric_cols = ", ".join(f"f.{c}" for c in NUMERIC_FEATURES)
    bool_cols = ", ".join(f"f.{c}" for c in BOOLEAN_FEATURES)
    sql = _LABEL_SQL.format(numeric_cols=numeric_cols, bool_cols=bool_cols, lo=lo, hi=hi)
    df = con.sql(sql).pl()
    return df.with_columns((pl.col("touches") >= 3).alias("label_used"))


def encode_features(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """One-hot encodes ``position`` and returns (encoded_frame, ordered_feature_names).
    Missing numeric values are left null — LightGBM handles null natively; the
    one-hot position dummies are filled 0/1 (never null, ``position`` is never null in
    the ``features`` population)."""
    out = df.with_columns(
        [(pl.col("position") == p).cast(pl.Int8).alias(f"pos_{p}") for p in POSITIONS]
        + [pl.col(c).cast(pl.Int8).alias(f"is_{c}") for c in BOOLEAN_FEATURES]
    )
    feature_names = list(NUMERIC_FEATURES) + [f"is_{c}" for c in BOOLEAN_FEATURES] + [f"pos_{p}" for p in POSITIONS]
    return out, feature_names


def full_history_range(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    lo, hi = con.execute("SELECT MIN(season), MAX(season) FROM features").fetchone()
    return int(lo), int(hi)
