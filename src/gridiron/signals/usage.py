"""P(meaningful usage | active) — the second stage.

A player can dress and take the field and still see almost no offensive work. This
module answers, from trailing features only, whether the player is likely to get a
*meaningful* share of the offense **if he plays** — a question that must be
computable before kickoff, when whether he plays is exactly the thing not yet known.

## 2026-09-21 correction (orchestrator finding, Phase 4 review)

The first version of this module trained the classifier on the active-only
population (correct — that is the population that defines the conditional
relationship "given a player is active, does he get 3+ touches") but then **scored
it on that same active-only population**, emitting a row only for player-weeks where
the player turned out to have played. Measured directly against the built features
table: 100% of non-snap player-weeks had a null ``p_used_given_active``, and 0% of
snap player-weeks did — the missingness was a perfect encoding of the outcome. In
production, at the moment you actually want ``P(active) x P(used | active)`` for an
upcoming game, you do not yet know whether the player will be active — that is
`p_active`'s entire job. A signal that only exists for players who turned out active
cannot be emitted for the one week you want to price. The fix keeps the training
population conditioned on active (the classifier itself was fine) and changes what
it is **applied to**: every row the availability model is eligible to score, active
or not, using only trailing features that were already always leakage-safe.

A second, smaller bug surfaced while rebuilding this: the original active/touches
query joined ``snap_counts`` with **no position filter at all**, pulling in offensive
linemen, fullbacks, and even occasional defensive/special-teams rows (verified: `T`,
`G`, `C`, `FB`, `OL` were present with real row counts in the training population).
The rebuilt population is drawn from the same ``QB``/``RB``/``WR``/``TE``,
roster-status-filtered population `availability.py` uses, closing that gap too.

## ``usage_threshold`` — the explicit definition, recorded on every row

**"Meaningful usage" = ``targets + carries >= 3`` in that game.** Chosen over a
snap-count or snap-share threshold because this project prices receiving/rushing
*yards and receptions* directly — a touches threshold is the closest proxy to "did he
have a realistic chance to clear a posted line" without baking in a specific yardage
number. Below 3 combined touches, a real prop line is very rarely offered and, when it
is, the zero/near-zero outcome dominates regardless of anything else measured here.
Note this is computable for *every* player-week regardless of activity status: an
inactive player trivially has 0 touches (no ``player_stats`` row at all), which is the
correct, true value for that row — not a missing one.

This is a modeling choice, not a measured fact, and is recorded verbatim in every row's
``usage_threshold`` field per the contract ("the number is meaningless without it").

## Population, training vs. scoring, and leakage

- **Training population**: player-weeks where the player was active (per
  ``availability.py``'s chosen label, ``offense_snaps > 0``) — the correct
  conditional population for learning "given active, does he get meaningful touches."
- **Scoring population**: every ``QB``/``RB``/``WR``/``TE`` player-week the
  availability model is eligible to score (same population as
  ``availability.load_population``), regardless of whether that player ends up
  active. This is the population `contracts/signals.md` needs — the feature table
  joins on every row availability scores, not just the ones that turned out active.
- Predictive features are trailing (week N-1 and earlier) target share, carry share,
  and snap share — no current-week information, and computed identically whether or
  not the row is later found to be active. Walk-forward, same discipline as
  ``availability.py``, including the boundary-season week-granular handling.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from gridiron.signals import availability as av
from gridiron.signals.availability import (
    _full_history_range,
    completed_team_weeks_sql,
    load_kickoffs,
    load_population,
    load_report_status,
    safe_observed_at,
    wilson_ci,
)
from gridiron.signals.schema import finalize, signal_id

USAGE_THRESHOLD = "targets_plus_carries>=3"

# An undated, unfit prior — used only for the boundary season's first week(s), where
# there is genuinely no trailing data (of any kind) and no prior season to fit a
# model on. A round number, not measured, matching the same discipline as
# availability.py's _UNFIT_PRIOR (D-0006-adjacent: a rule with no measured history
# enters at its prior and is labeled so).
_UNFIT_PRIOR_USED = 0.30
_MIN_INTRASEASON_FIT_N = av._MIN_INTRASEASON_FIT_N


def load_full_population_touches(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """``touches`` (targets + carries) for every player-week with a ``player_stats``
    row. Left-joined against the full scoring population elsewhere; a player-week
    with no row here gets 0 touches, correctly — whether that is because the player
    was inactive, or because he was active but the box score credited him with
    nothing (both are genuinely 0 touches, not missing data; see the structural note
    in contracts/observed_schemas.md)."""
    q = f"""
        SELECT player_id AS gsis_id, season, week,
               COALESCE(targets, 0) + COALESCE(carries, 0) AS touches
        FROM player_stats
        WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
    """
    return con.sql(q).pl()


def load_trailing_usage_shares(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """Trailing L3 target_share (native) + carry_share (derived) + snap_share
    (offense_pct), each shifted so week N never includes itself."""
    # Both frames below take their *rows* from the roster population and their *values*
    # from the post-game tables, never the other way round. See D-0039: a frame built
    # directly on player_stats or snap_counts has no row at all for a week that has not
    # been played, so every player silently vanished from it when projecting an upcoming
    # week and was scored as having no usage history. It is invisible on history, where
    # the row is always present, and total the moment you project a real Sunday.
    # Regular season only. `stats` below is REG-only, so a POST roster row joined to
    # nothing and was coalesced to 0.0: every prior-season playoff team's players
    # entered week 1 with up to three zero weeks in their trailing share, deflating
    # p_used by up to 18pp in weeks 1-3 (AUDIT.md A2).
    pop_sql = f"""
        SELECT DISTINCT r.gsis_id, r.season, r.week, done.team IS NOT NULL AS played
        FROM rosters_weekly r
        LEFT JOIN ({completed_team_weeks_sql(lo, hi)}) done
          ON done.season = r.season AND done.week = r.week AND done.team = r.team
        WHERE r.season BETWEEN {lo} AND {hi} AND r.gsis_id IS NOT NULL AND r.game_type = 'REG'
    """

    q = f"""
        WITH pop AS ({pop_sql}),
        stats AS (
            SELECT player_id AS gsis_id, season, week,
                   COALESCE(target_share, 0.0) AS target_share,
                   CASE WHEN team_carries > 0 THEN carries * 1.0 / team_carries ELSE 0.0 END AS carry_share
            FROM (
                SELECT ps.*, SUM(carries) OVER (PARTITION BY season, week, team) AS team_carries
                FROM player_stats ps
                WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
            )
        )
        -- 0.0 for a completed game with no stat row; NULL for a game not played
        -- (upcoming, postponed, cancelled), which the rolling mean skips (D15).
        SELECT pop.gsis_id, pop.season, pop.week,
               CASE WHEN BOOL_OR(pop.played) THEN COALESCE(MAX(stats.target_share), 0.0) END AS target_share,
               CASE WHEN BOOL_OR(pop.played) THEN COALESCE(MAX(stats.carry_share), 0.0) END AS carry_share
        FROM pop
        LEFT JOIN stats USING (gsis_id, season, week)
        GROUP BY 1, 2, 3
    """
    shares = con.sql(q).pl().sort(["gsis_id", "season", "week"])

    xwalk_q = f"""
        WITH pop AS ({pop_sql}),
        played AS (
            SELECT x.gsis_id, s.season, s.week, s.offense_pct
            FROM snap_counts s
            JOIN (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL) x
              ON x.pfr_id = s.pfr_player_id
            WHERE s.season BETWEEN {lo} AND {hi} AND s.game_type = 'REG'
        )
        SELECT pop.gsis_id, pop.season, pop.week,
               CASE WHEN BOOL_OR(pop.played) THEN COALESCE(MAX(played.offense_pct), 0.0) END AS offense_pct
        FROM pop
        LEFT JOIN played USING (gsis_id, season, week)
        GROUP BY 1, 2, 3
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


def _build_base(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """One row per (season, week, gsis_id) in the QB/RB/WR/TE, roster-eligible
    scoring population, carrying: whether the player was active (ground-truth label,
    used only to select the *training* subset), the true touches-based usage label
    (defined and correct for every row, active or not), and trailing usage shares."""
    lo, hi = _full_history_range(con)
    pop = load_population(con, lo, hi)
    active_labels = av.load_active_labels(con, lo, hi).select(["gsis_id", "season", "week", "label_offsnap"])
    touches = load_full_population_touches(con, lo, hi)
    shares = load_trailing_usage_shares(con, lo, hi)

    base = (
        pop.join(active_labels, on=["season", "week", "gsis_id"], how="left")
        .join(touches, on=["season", "week", "gsis_id"], how="left")
        .join(shares, on=["season", "week", "gsis_id"], how="left")
        .with_columns(
            [
                pl.col("label_offsnap").fill_null(0).cast(pl.Int8).alias("is_active"),
                pl.col("touches").fill_null(0),
            ]
        )
        .with_columns((pl.col("touches") >= 3).cast(pl.Int8).alias("label_used"))
    )
    return base


def measure_used_rate(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Pooled measured **full-population** P(meaningful usage) — no slicing, the
    headline number, with n and a 95% CI, per the project's statistical-honesty rule.

    This is measured over every QB/RB/WR/TE roster-eligible player-week, active or
    not (an inactive week trivially contributes a 0), which is why it reads much
    lower than the 34.82% figure the first version of this module reported: that
    figure was conditioned on the outcome (active-only), which is exactly the
    selection-on-the-outcome bug this revision fixes."""
    base = _build_base(con)
    n = base.height
    k = int(base["label_used"].sum())
    ci = wilson_ci(k, n)
    return pl.DataFrame(
        [{"usage_threshold": USAGE_THRESHOLD, "n": n, "k_used": k, "used_rate": k / n, "ci_lo_95": ci[0], "ci_hi_95": ci[1]}]
    )


@dataclass
class UsageWalkForwardResult:
    predictions: pl.DataFrame
    reliability: dict[str, pl.DataFrame]  # {position_group: reliability curve, full-population}


def _design_matrix(df: pl.DataFrame, include_position: bool) -> np.ndarray:
    # Tried adding an explicit ``no_trailing`` indicator here, mirroring
    # availability.py's design (where it mattered a great deal). Measured, it made
    # things worse: QB's bin-MAE improved slightly (0.083 -> 0.075) but RB/WR/TE —
    # the much larger group — got markedly worse (0.050 -> 0.091), almost certainly
    # because the flag is collinear with the three trailing features already being
    # filled to exactly 0.0 in the same rows, destabilizing the fit. Reverted; the
    # filled-to-zero trailing features alone calibrate better here. Kept as a
    # documented negative result rather than silently dropped, since availability.py
    # took the opposite conclusion for the same-shaped choice.
    cols = ["target_share_L3_filled", "carry_share_L3_filled", "snap_share_L3_filled"]
    exprs = [
        pl.col("target_share_L3").fill_null(0.0).alias("target_share_L3_filled"),
        pl.col("carry_share_L3").fill_null(0.0).alias("carry_share_L3_filled"),
        pl.col("snap_share_L3").fill_null(0.0).alias("snap_share_L3_filled"),
    ]
    if include_position:
        exprs += [
            (pl.col("position") == "RB").cast(pl.Int8).alias("pos_rb"),
            (pl.col("position") == "WR").cast(pl.Int8).alias("pos_wr"),
        ]
        cols += ["pos_rb", "pos_wr"]
    return df.with_columns(exprs).select(cols).to_numpy()


def _fit_and_predict(train_active_df: pl.DataFrame, test_df: pl.DataFrame, include_position: bool) -> np.ndarray:
    """Fit on the **active-only** training subset (the correct conditional
    population), predict on ``test_df`` **regardless of its own active status** —
    this is the mechanism that makes the row usable before kickoff."""
    X_train = _design_matrix(train_active_df, include_position)
    y_train = train_active_df["label_used"].to_numpy()
    X_test = _design_matrix(test_df, include_position)

    if len(np.unique(y_train)) < 2:
        return np.full(X_test.shape[0], float(y_train.mean()))
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def _predict_boundary_season(season_df: pl.DataFrame, include_position: bool) -> pl.DataFrame:
    """The first season in a position group's history: walked forward week-by-week
    against itself, exactly like availability.py's boundary-season handling. Each
    week's *training* subset is the active-only rows from strictly earlier weeks of
    this same season; each week's *scoring* set is every row (active or not) of that
    week. Week 1 (and any early week with too little same-season history) has no
    information at all and falls back to the flat, undated ``_UNFIT_PRIOR_USED``."""
    weeks = sorted(season_df["week"].unique().to_list())
    out: list[pl.DataFrame] = []
    for j, w in enumerate(weeks):
        week_test = season_df.filter(pl.col("week") == w)
        weeks_prior = weeks[:j]
        week_train_active = (
            season_df.filter(pl.col("week").is_in(weeks_prior) & (pl.col("is_active") == 1)) if weeks_prior else None
        )

        if week_train_active is None or week_train_active.height < _MIN_INTRASEASON_FIT_N or week_train_active["label_used"].n_unique() < 2:
            p_hat = np.full(week_test.height, _UNFIT_PRIOR_USED)
        else:
            p_hat = _fit_and_predict(week_train_active, week_test, include_position)

        out.append(
            week_test.select(["season", "week", "gsis_id", "team", "position", "is_active", "label_used"]).with_columns(
                pl.Series("p_used", p_hat)
            )
        )
    return pl.concat(out, how="vertical_relaxed")


def _fit_predict_group(group_base: pl.DataFrame, include_position: bool, min_train_seasons: int = 1) -> pl.DataFrame:
    """Expanding-window walk-forward, one position group at a time. Trains only on
    the active-only subset of strictly-earlier seasons; **scores every row of the
    test season, active or not** — the fix this revision exists to make."""
    seasons = sorted(group_base["season"].unique().to_list())
    all_preds: list[pl.DataFrame] = []

    for i, test_season in enumerate(seasons):
        train_seasons = seasons[:i]
        test_df = group_base.filter(pl.col("season") == test_season)
        if test_df.height == 0:
            continue

        if len(train_seasons) < min_train_seasons:
            pred = _predict_boundary_season(test_df, include_position)
        else:
            train_active_df = group_base.filter(pl.col("season").is_in(train_seasons) & (pl.col("is_active") == 1))
            p_hat = _fit_and_predict(train_active_df, test_df, include_position)
            pred = test_df.select(
                ["season", "week", "gsis_id", "team", "position", "is_active", "label_used"]
            ).with_columns(pl.Series("p_used", p_hat))

        all_preds.append(pred)

    return pl.concat(all_preds, how="vertical_relaxed")


def run_walk_forward(con: duckdb.DuckDBPyConnection) -> UsageWalkForwardResult:
    base = _build_base(con)

    reliability: dict[str, pl.DataFrame] = {}
    all_preds: list[pl.DataFrame] = []

    for group_name, positions in av._POSITION_GROUPS.items():
        group_base = base.filter(pl.col("position").is_in(positions))
        include_position = len(positions) > 1
        preds = _fit_predict_group(group_base, include_position)
        reliability[group_name] = av._reliability_curve(preds, "p_used", label_col="label_used")
        all_preds.append(preds.with_columns(pl.lit(group_name).alias("position_group")))

    predictions = pl.concat(all_preds, how="vertical_relaxed")
    return UsageWalkForwardResult(predictions=predictions, reliability=reliability)


def build_usage_rows(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> tuple[pl.DataFrame, dict, pl.DataFrame]:
    """Returns ``(rows, reliability, measured_rate_table)`` where ``reliability`` is
    ``{position_group: reliability_curve}`` on the **full scoring population** —
    every row the availability model is eligible to score, not just the ones that
    turned out active. ``rows`` carries one row per (season, week, player_id) in that
    population; no row is dropped for being predicted inactive."""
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
    rows = safe_observed_at(rows).drop(["label_used", "is_active", "position_group"])

    return finalize(rows), result.reliability, measured
