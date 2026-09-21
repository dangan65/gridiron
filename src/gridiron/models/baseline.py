"""The dumb baseline every target is benchmarked against: **trailing 3-week average,
adjusted for opponent.** Per PROJECT.md/the backtest-protocol skill — "tying it is a
finding, not a failure to hide," so this must be a genuine, independently-computed
point predictor, not a strawman.

## Construction

- **Trailing 3-week average**: each player's own mean of the raw target stat
  (``rushing_yards`` / ``receiving_yards`` / ``receptions``) over his three most
  recent prior games *in the population* (bye/inactive weeks with no ``player_stats``
  row are 0, matching ``dataset.py``'s label treatment — a trailing average that
  silently skipped zero weeks would overstate a part-time player's expected output).
  Computed with ``shift(1)`` before the rolling window so week N never sees itself.
- **Adjusted for opponent**: multiplied by a mild linear factor from
  ``opp_pos_rank_L4`` (1 = stingiest defense against the position, 32 = most
  generous — see ``features/environment.py``), centered at rank 16.5 (league-average)
  with a +/-15% swing at the extremes. This is a deliberately modest adjustment — the
  rank itself is "near-meaningless before ~week 6" per the feature's own contract note,
  and a dumb baseline should not be handed a sophisticated adjustment the point of the
  comparison is to beat.

Unlike the model's composed ``P(active and used) x P(X > t | used)``, this baseline
has no notion of a zero-inflation stage — it is deliberately naive, scored against the
*same* raw target (including true zeros) so the comparison is apples-to-apples.
"""

from __future__ import annotations

import duckdb
import polars as pl

_OPP_ADJUSTMENT_SWING = 0.15  # +/-15% at rank 1 vs rank 32, 0% at league-average (16.5)

_SQL = """
SELECT f.season, f.week, f.player_id, f.position, f.opp_pos_rank_L4,
       COALESCE(ps.rushing_yards, 0)::DOUBLE AS rushing_yards,
       COALESCE(ps.receiving_yards, 0)::DOUBLE AS receiving_yards,
       COALESCE(ps.receptions, 0)::DOUBLE AS receptions
FROM features f
LEFT JOIN player_stats ps
    ON ps.player_id = f.player_id AND ps.season = f.season AND ps.week = f.week
    AND ps.season_type = 'REG'
WHERE f.season BETWEEN {lo} AND {hi}
"""


def load_raw_targets(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    return con.sql(_SQL.format(lo=lo, hi=hi)).pl().sort(["player_id", "season", "week"])


def add_baseline_predictions(df: pl.DataFrame, target: str) -> pl.DataFrame:
    """Adds ``{target}_baseline`` — trailing-3, opponent-adjusted — computed
    strictly walk-forward (``shift(1)`` before the rolling mean, so week N's baseline
    never uses week N's own outcome)."""
    trail_col = f"{target}_trail3"
    out = df.with_columns(
        pl.col(target)
        .shift(1)
        .over("player_id")
        .rolling_mean(window_size=3, min_samples=1)
        .over("player_id")
        .alias(trail_col)
    )
    factor = 1.0 + _OPP_ADJUSTMENT_SWING * ((pl.col("opp_pos_rank_L4") - 16.5) / 15.5)
    out = out.with_columns(
        pl.when(pl.col("opp_pos_rank_L4").is_not_null())
        .then(pl.col(trail_col) * factor)
        .otherwise(pl.col(trail_col))
        .clip(lower_bound=0.0)
        .fill_null(0.0)
        .alias(f"{target}_baseline")
    )
    return out
