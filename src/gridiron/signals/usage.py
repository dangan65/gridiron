"""P(meaningful usage | active) — the second stage.

A player can dress and take the field and still see almost no offensive work. This
module answers, conditional on having been active (per ``availability.py``'s chosen
label, ``offense_snaps > 0``), whether the player got a *meaningful* share of the
offense that week.

## ``usage_threshold`` — the explicit definition, recorded on every row

**"Meaningful usage" = ``targets + carries >= 3`` in that game.** Chosen over a
snap-count or snap-share threshold because this project prices receiving/rushing
*yards and receptions* directly — a touches threshold is the closest proxy to "did he
have a realistic chance to clear a posted line" without baking in a specific yardage
number. Below 3 combined touches, a real prop line is very rarely offered and, when it
is, the zero/near-zero outcome dominates regardless of anything else measured here.

This is a modeling choice, not a measured fact, and is recorded verbatim in every row's
``usage_threshold`` field per the contract ("the number is meaningless without it").

## Population and leakage

Conditioned on the *ground-truth* active label (offense_snaps > 0) — i.e. this table is
only ever evaluated/trained on player-weeks where the player is already known (after
the fact) to have taken an offensive snap. In live use this stage is only ever queried
for a player who is itself being priced with a nontrivial ``p_active`` — the conditional
structure `P(active) x P(used | active)` composes exactly as PROJECT.md specifies.

Predictive features are trailing (week N-1 and earlier) target share, carry share, and
snap share — no current-week information. Walk-forward, same discipline as
``availability.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from gridiron.signals.availability import (
    _full_history_range,
    load_kickoffs,
    load_population,
    load_report_status,
    safe_observed_at,
    wilson_ci,
)
from gridiron.signals.schema import finalize, signal_id

USAGE_THRESHOLD = "targets_plus_carries>=3"


def load_touches_and_active(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    q = f"""
        WITH xwalk AS (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL),
        sc AS (
            SELECT x.gsis_id, s.season, s.week,
                   MAX(CASE WHEN s.offense_snaps > 0 THEN 1 ELSE 0 END) AS active
            FROM snap_counts s
            JOIN xwalk x ON x.pfr_id = s.pfr_player_id
            WHERE s.season BETWEEN {lo} AND {hi}
            GROUP BY x.gsis_id, s.season, s.week
        ),
        ps AS (
            SELECT player_id AS gsis_id, season, week,
                   COALESCE(targets, 0) + COALESCE(carries, 0) AS touches
            FROM player_stats
            WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
        )
        SELECT sc.gsis_id, sc.season, sc.week, sc.active, COALESCE(ps.touches, 0) AS touches
        FROM sc
        LEFT JOIN ps ON ps.gsis_id = sc.gsis_id AND ps.season = sc.season AND ps.week = sc.week
        WHERE sc.active = 1
    """
    return con.sql(q).pl()


def load_trailing_usage_shares(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """Trailing L3 target_share (native) + carry_share (derived) + snap_share
    (offense_pct), each shifted so week N never includes itself."""
    q = f"""
        SELECT player_id AS gsis_id, season, week,
               COALESCE(target_share, 0.0) AS target_share,
               CASE WHEN team_carries > 0 THEN carries * 1.0 / team_carries ELSE 0.0 END AS carry_share
        FROM (
            SELECT ps.*, SUM(carries) OVER (PARTITION BY season, week, team) AS team_carries
            FROM player_stats ps
            WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
        )
    """
    shares = con.sql(q).pl().sort(["gsis_id", "season", "week"])

    xwalk_q = f"""
        SELECT x.gsis_id, s.season, s.week, s.offense_pct
        FROM snap_counts s
        JOIN (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL) x
          ON x.pfr_id = s.pfr_player_id
        WHERE s.season BETWEEN {lo} AND {hi}
    """
    snaps = con.sql(xwalk_q).pl().sort(["gsis_id", "season", "week"])

    def trailing_l3(df: pl.DataFrame, col: str, out: str) -> pl.DataFrame:
        return df.with_columns(
            pl.col(col).shift(1).over("gsis_id").rolling_mean(window_size=3, min_samples=1).over("gsis_id").alias(out)
        )

    shares = trailing_l3(shares, "target_share", "target_share_L3")
    shares = trailing_l3(shares, "carry_share", "carry_share_L3")
    snaps = trailing_l3(snaps, "offense_pct", "snap_share_L3")

    return shares.select(["gsis_id", "season", "week", "target_share_L3", "carry_share_L3"]).join(
        snaps.select(["gsis_id", "season", "week", "snap_share_L3"]),
        on=["gsis_id", "season", "week"],
        how="full",
        coalesce=True,
    )


def measure_used_rate(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Pooled measured P(used | active) — no slicing, the headline number, with n
    and a 95% CI, per the project's statistical-honesty rule."""
    lo, hi = _full_history_range(con)
    ta = load_touches_and_active(con, lo, hi)
    n = ta.height
    k = int((ta["touches"] >= 3).sum())
    ci = wilson_ci(k, n)
    return pl.DataFrame(
        [{"usage_threshold": USAGE_THRESHOLD, "n": n, "k_used": k, "used_rate": k / n, "ci_lo_95": ci[0], "ci_hi_95": ci[1]}]
    )


@dataclass
class UsageWalkForwardResult:
    predictions: pl.DataFrame
    reliability: pl.DataFrame


def _design_matrix(df: pl.DataFrame) -> np.ndarray:
    d = df.with_columns(
        [
            pl.col("target_share_L3").fill_null(0.0),
            pl.col("carry_share_L3").fill_null(0.0),
            pl.col("snap_share_L3").fill_null(0.0),
            (pl.col("position") == "QB").cast(pl.Int8).alias("pos_qb"),
            (pl.col("position") == "RB").cast(pl.Int8).alias("pos_rb"),
            (pl.col("position") == "WR").cast(pl.Int8).alias("pos_wr"),
        ]
    )
    return d.select(
        ["target_share_L3", "carry_share_L3", "snap_share_L3", "pos_qb", "pos_rb", "pos_wr"]
    ).to_numpy()


def run_walk_forward(con: duckdb.DuckDBPyConnection) -> UsageWalkForwardResult:
    lo, hi = _full_history_range(con)
    pop = load_population(con, lo, hi)
    ta = load_touches_and_active(con, lo, hi)
    shares = load_trailing_usage_shares(con, lo, hi)

    base = (
        ta.join(pop.select(["season", "week", "gsis_id", "team", "position"]), on=["season", "week", "gsis_id"], how="left")
        .join(shares, on=["season", "week", "gsis_id"], how="left")
        .with_columns((pl.col("touches") >= 3).cast(pl.Int8).alias("label_used"))
        .drop_nulls("position")
    )

    seasons = sorted(base["season"].unique().to_list())
    all_preds: list[pl.DataFrame] = []
    pooled_rate = float(base["label_used"].mean())

    for i, test_season in enumerate(seasons):
        train_seasons = seasons[:i]
        test_df = base.filter(pl.col("season") == test_season)
        if test_df.height == 0:
            continue
        if not train_seasons:
            p_hat = np.full(test_df.height, pooled_rate)  # unfit prior, first season only
        else:
            train_df = base.filter(pl.col("season").is_in(train_seasons))
            X_train = _design_matrix(train_df)
            y_train = train_df["label_used"].to_numpy()
            X_test = _design_matrix(test_df)
            if len(np.unique(y_train)) < 2:
                p_hat = np.full(X_test.shape[0], float(y_train.mean()))
            else:
                model = LogisticRegression(max_iter=2000, C=1.0)
                model.fit(X_train, y_train)
                p_hat = model.predict_proba(X_test)[:, 1]

        pred = test_df.select(["season", "week", "gsis_id", "team", "position", "label_used"]).with_columns(
            pl.Series("p_used", p_hat)
        )
        all_preds.append(pred)

    predictions = pl.concat(all_preds, how="vertical_relaxed")

    reliab = predictions.with_columns((pl.col("p_used") * 10).floor().clip(0, 9).cast(pl.Int32).alias("decile"))
    rows = []
    for decile, g in reliab.group_by("decile"):
        decile = decile[0] if isinstance(decile, tuple) else decile
        n = g.height
        k = int(g["label_used"].sum())
        lo_ci, hi_ci = wilson_ci(k, n)
        rows.append(
            {"decile": int(decile), "predicted_mean": float(g["p_used"].mean()), "actual_rate": k / n, "n": n, "ci_lo_95": lo_ci, "ci_hi_95": hi_ci}
        )
    reliability = pl.DataFrame(rows).sort("decile")
    return UsageWalkForwardResult(predictions=predictions, reliability=reliability)


def build_usage_rows(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    result = run_walk_forward(con)
    measured = measure_used_rate(con)

    lo, hi = _full_history_range(con)
    status = load_report_status(con, lo, hi).select(["season", "week", "gsis_id", "date_modified"])
    kickoffs = load_kickoffs(con, lo, hi)

    preds = result.predictions.filter(pl.col("season").is_in(seasons))
    preds = preds.join(status, on=["season", "week", "gsis_id"], how="left")
    preds = preds.join(kickoffs, on=["season", "week", "team"], how="left")

    rows = preds.with_columns(
        [
            pl.struct(["season", "week", "gsis_id"]).map_elements(
                lambda s: signal_id("usage_given_active", s["season"], s["week"], s["gsis_id"]),
                return_dtype=pl.Utf8,
            ).alias("signal_id"),
            pl.col("gsis_id").alias("player_id"),
            pl.lit("usage_given_active").alias("signal_type"),
            pl.lit(USAGE_THRESHOLD).alias("usage_threshold"),
            pl.col("date_modified").dt.convert_time_zone("UTC").alias("observed_at_raw"),
            pl.lit(True).alias("backtestable"),
            pl.lit(None, dtype=pl.Utf8).alias("supersedes"),
            pl.lit(None, dtype=pl.Utf8).alias("source_url"),
            # confidence: this is a trailing-usage-share-driven model, not a
            # rule-parsed structured field — moderate ceiling, never in the
            # regex-match 0.9+ band. n is large (tens of thousands), so it sits at
            # the top of the "credible, model-inferred" band from the skill.
            pl.lit(0.65).alias("confidence"),
        ]
    )
    rows = safe_observed_at(rows).drop("label_used")

    return finalize(rows), result.reliability, measured
