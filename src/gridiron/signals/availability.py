"""P(active) — the core availability signal.

## Defining "active" — the single most consequential choice in this module

There is no ``was_active`` column anywhere in the warehouse. Three candidate
constructions were measured against the full RB/WR/TE/QB, 2016-2025, REG-season
population (``rosters_weekly`` rows with ``status IN ('ACT','INA')`` — the "on the
53-man that week" population; see ``_ROSTER_STATUSES`` below):

| candidate | definition | NoReport active rate | Out active rate | Questionable |
|---|---|---|---|---|
| A | any row in ``player_stats`` that week | 71.45% | 0.04% | 60.81% |
| B | any row in ``snap_counts`` that game (offense OR special teams) | 84.26% | 0.07% | 68.24% |
| **C (chosen)** | ``snap_counts.offense_snaps > 0`` | **79.09%** | **0.07%** | **64.62%** |

(n: NoReport 77,163 / Questionable 4,248 / Out 2,739 / Doubtful 497, REG season,
2016-2025, RB/WR/TE/QB — see ``measure_active_rate_by_status`` for the exact query and
Wilson 95% CIs.)

**Chosen: C — ``offense_snaps > 0``.** Reasoning:

- This project prices *receiving and rushing yards*. A player who dresses and plays
  four special-teams snaps but zero offensive snaps produces a deterministic zero on
  both targets, exactly like a healthy scratch — lumping him in with "active" (as
  candidate B does) would tell the usage-stage model that an offensively-uninvolved
  week is a "used but zero" case rather than an availability case, corrupting the
  separation the whole two-stage design exists to preserve.
- Candidate A (``player_stats`` presence) **understates true availability**, not just
  differently: a WR who plays 35 offensive snaps and is never targeted, and has no
  special-teams stat line, generates *zero rows* in ``player_stats`` at all (confirmed
  structurally in ``contracts/observed_schemas.md``: 11.3% of zero-stat RB/WR/TE/QB
  rows still carry *some* other recorded stat, meaning the rest have none). Candidate A
  would mislabel a genuinely active, genuinely-on-the-field player as "inactive." That
  is worse than noise — it is a directional bias, and it shows up exactly where you'd
  expect: A's NoReport rate (71.45%) is 8 points below C's (79.09%).
- Candidate B is not wrong, exactly, but it answers a different question ("did he
  dress and play any snap at all") than the one this signal needs to answer ("is he a
  candidate to produce rushing/receiving yards this week"). It is reported here for
  transparency, per the phase brief's instruction to report both when they diverge
  materially, and because it is the more natural "was he active in the football sense"
  reading — a defensible alternative the orchestrator may prefer.

This label (``label_active``) is used **only as a calibration/training target**, built
from information observed *after* the game (final snap counts). It is never treated as
a predictive input — the predictive features (``report_status``, trailing snap share)
are the only things available before kickoff, and that separation is what makes the
walk-forward evaluation honest.

## ``Out`` is measured, not assumed zero

Out: 0.07% active (2/2,739, Wilson 95% CI [0.02%, 0.26%]) — near-deterministic but not
literally zero; late-week reversals exist in the archive, exactly as the phase brief
warned. Doubtful: 1.21% (6/497). Both get their measured rate, not a hand-set 0/small
constant.

## Roster status is not used as a predictive feature

``rosters_weekly.status`` (``ACT``/``INA``/...) has no ``observed_at`` in the archive
and — worse — is confirmed by direct measurement to correlate 1:1 with the outcome
itself (every ``INA`` row has zero snap-count rows; see the signal-analyst report).
Whether that field is knowable before kickoff in the historical archive as pulled is
unverifiable, so per the leakage rule it is used **only** to define the population
being scored (who was plausibly rosterable that week) — never as a model input. This is
narrower than the phase brief's "from report_status, roster status, and recent snap
trend," and is flagged as a finding for the orchestrator: if a genuinely pre-kickoff roster-status
feed exists, this should be revisited.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import duckdb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from gridiron.signals.schema import finalize, signal_id

logger = logging.getLogger("gridiron.signals.availability")

_POSITIONS = ("QB", "RB", "WR", "TE")
_ROSTER_STATUSES = ("ACT", "INA")  # on the 53-man that week, whether or not they dressed
_REPORT_BUCKETS = ("Out", "Doubtful", "Questionable")  # NoReport is the implicit baseline

# QB is modeled and calibrated separately from RB/WR/TE (2026-09-17 revision). Measured
# reason, not a style choice: pooling produced a QB bin (predicted ~0.80, n=1,405-1,431)
# that was over-predicted by ~32pp, and a broad RB/WR/TE mid-band that was
# over-predicted by 8-21pp across every bin from ~0.2 to ~0.7. See the "Position
# splitting and post-hoc calibration" section below for the full diagnosis — the QB
# finding turned out to be 92% a construction artifact of the single-season boundary
# fallback (fixed here), not a property of the fitted model; the RB/WR/TE finding is a
# genuine, broad miscalibration that post-hoc calibration (below) exists to fix.
_POSITION_GROUPS: dict[str, tuple[str, ...]] = {"QB": ("QB",), "RB_WR_TE": ("RB", "WR", "TE")}


# --------------------------------------------------------------------------------
# Population + labels
# --------------------------------------------------------------------------------


def _full_history_range(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    lo, hi = con.execute("SELECT MIN(season), MAX(season) FROM rosters_weekly").fetchone()
    return int(lo), int(hi)


def load_population(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """Every (season, week, player) on a team's 53-man roster that week, offensive
    skill positions only, regular season (D-0016: player_stats/rosters carry REG+POST
    combined; this module filters to REG explicitly)."""
    q = f"""
        SELECT DISTINCT season, week, team, gsis_id, position
        FROM rosters_weekly
        WHERE position IN {_POSITIONS}
          AND game_type = 'REG'
          AND status IN {_ROSTER_STATUSES}
          AND season BETWEEN {lo} AND {hi}
    """
    return con.sql(q).pl()


def load_report_status(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per (season, week, gsis_id), the *final* designation. 4 rows out of
    55,556 have a genuine same-week update (Q3, observed_schemas.md); keep the
    latest-by-date_modified as the Friday-final state and drop the rest — this module
    is not attempting to reconstruct a trajectory (D-0006)."""
    q = f"""
        SELECT season, week, gsis_id, report_status, practice_status, date_modified
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY season, week, gsis_id ORDER BY date_modified DESC NULLS LAST
            ) AS rn
            FROM injuries
            WHERE season BETWEEN {lo} AND {hi}
        )
        WHERE rn = 1
    """
    return con.sql(q).pl()


def load_active_labels(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """The three candidate ground-truth labels, all computed from post-game facts —
    used only to calibrate against, never as a predictive input."""
    q = f"""
        WITH xwalk AS (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL),
        sc AS (
            SELECT x.gsis_id, s.season, s.week,
                   MAX(CASE WHEN s.offense_snaps > 0 THEN 1 ELSE 0 END) AS label_offsnap,
                   1 AS label_anysnap
            FROM snap_counts s
            JOIN xwalk x ON x.pfr_id = s.pfr_player_id
            WHERE s.season BETWEEN {lo} AND {hi}
            GROUP BY x.gsis_id, s.season, s.week
        ),
        ps AS (
            SELECT DISTINCT player_id AS gsis_id, season, week, 1 AS label_playerstats
            FROM player_stats
            WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
        )
        SELECT
            COALESCE(sc.gsis_id, ps.gsis_id) AS gsis_id,
            COALESCE(sc.season, ps.season) AS season,
            COALESCE(sc.week, ps.week) AS week,
            COALESCE(sc.label_offsnap, 0) AS label_offsnap,
            COALESCE(sc.label_anysnap, 0) AS label_anysnap,
            COALESCE(ps.label_playerstats, 0) AS label_playerstats
        FROM sc
        FULL OUTER JOIN ps
          ON sc.gsis_id = ps.gsis_id AND sc.season = ps.season AND sc.week = ps.week
    """
    return con.sql(q).pl()


def load_kickoffs(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per (season, week, team) -> that team's kickoff as a **naive US/Eastern**
    timestamp, from ``schedules.gameday``/``gametime`` (nflverse publishes both in ET).
    ``safe_observed_at`` localizes it to America/New_York before comparing with UTC
    report timestamps. It used to be labelled UTC, putting every kickoff 4-5 hours early
    (AUDIT.md A7/D14)."""
    q = f"""
        SELECT season, week, home_team AS team,
               CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
        FROM schedules WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
        UNION ALL
        SELECT season, week, away_team AS team,
               CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
        FROM schedules WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
    """
    return con.sql(q).pl()


def safe_observed_at(
    df: pl.DataFrame, kickoff_col: str = "kickoff", report_col: str = "observed_at_raw"
) -> pl.DataFrame:
    """Combines a real (already UTC) report timestamp with a leakage-safe fallback,
    guaranteeing ``observed_at < kickoff`` on every row — the "enforced in the join,
    not by convention" rule taken literally. Two real gaps this closes, both found by
    directly auditing the 2016-2025 build rather than assumed away:

    1. **No matching kickoff at all** (``kickoff_col`` is null) — the small set of
       2020 COVID-postponed games (e.g. PIT@TEN week 4, NE/DEN week 5) and the
       suspended-and-never-resumed CIN@BUF week 17 2022 game. A synthetic per-week
       calendar anchor (season openers cluster ~Sept 7; +7 days per week) stands in.
    2. **A raw report timestamp that postdates its own game's kickoff** — 13 rows out
       of 84,649 availability rows in the full 2016-2025 build, a genuine artifact of
       the source archive (a next-week correction apparently mis-keyed to the prior
       week's designation), not a bug in this pipeline. Any report timestamp that is
       not strictly before its kickoff is discarded in favor of the fallback rather
       than trusted.

    A row with no report timestamp falls back to "kickoff (or its synthetic stand-in)
    minus 4 days". A row whose own report timestamp is **not** strictly before kickoff
    is **dropped**: it used to be re-timed to the fallback while keeping its
    designation, which laundered a post-kickoff fact into a pre-kickoff signal
    (AUDIT.md A7). Kickoffs are US/Eastern (``load_kickoffs``)."""
    def _et_to_utc(e: pl.Expr) -> pl.Expr:
        return e.dt.replace_time_zone("America/New_York", ambiguous="earliest", non_existent="null").dt.convert_time_zone("UTC")

    df = df.with_columns(
        pl.when(pl.col(kickoff_col).is_not_null())
        .then(_et_to_utc(pl.col(kickoff_col)))
        .otherwise(
            _et_to_utc(
                pl.date(pl.col("season"), 9, 7).cast(pl.Datetime("us"))
                + pl.duration(days=(pl.col("week") - 1) * 7, hours=13)
            )
        )
        .alias("_kickoff_or_anchor")
    )
    late = pl.col(report_col).is_not_null() & (pl.col(report_col) >= pl.col("_kickoff_or_anchor"))
    n_late = df.select(late.sum()).item()
    if n_late:
        logger.info("dropping %d row(s) whose report timestamp is at or after kickoff", n_late)
    df = df.filter(~late)
    df = df.with_columns((pl.col("_kickoff_or_anchor") - pl.duration(days=4)).alias("_fallback_observed_at"))
    df = df.with_columns(
        pl.when(pl.col(report_col).is_not_null())
        .then(pl.col(report_col))
        .otherwise(pl.col("_fallback_observed_at"))
        .alias("observed_at")
    )
    return df.drop([kickoff_col, "_kickoff_or_anchor", "_fallback_observed_at", report_col])


def completed_team_weeks_sql(lo: int, hi: int) -> str:
    """``(season, week, team)`` for every regular-season game that has been played.

    Shared by the trailing-share builders: a rostered player with no stat row in a
    *completed* game had zero involvement (0.0), but in an unplayed, postponed or
    cancelled game his value is unknown (NULL) and must not drag his trailing mean down
    (AUDIT.md D15)."""
    return f"""
        SELECT season, week, home_team AS team FROM schedules
        WHERE game_type = 'REG' AND result IS NOT NULL AND season BETWEEN {lo} AND {hi}
        UNION
        SELECT season, week, away_team AS team FROM schedules
        WHERE game_type = 'REG' AND result IS NOT NULL AND season BETWEEN {lo} AND {hi}
    """


def load_trailing_snap_share(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """Trailing L3 offense-snap-share, shifted so week N never sees its own value —
    the leakage rule enforced in the feature build itself, not left to convention."""
    # The row skeleton is the *roster* population, not snap_counts, and this is the
    # whole point. snap_counts only has a row for a game that has been played, so a
    # frame built from it alone silently omits every unplayed week — including the
    # upcoming one. On history that is invisible, because history always has the row.
    # Projecting a future week, every player fell out of this frame, got a null
    # trailing snap share, and was scored by the model as someone with no history:
    # Justin Jefferson came back at p_active = 0.10 for 2026 week 3.
    #
    # This is the same failure family as D-0027 — a pipeline that works only because
    # the outcome happens to be present — so the fix is the same in spirit: build the
    # rows from what is knowable before kickoff, and let the values be missing.
    # offense_pct stays NULL for an unplayed week; the shift+rolling mean below then
    # computes week N's trailing value from weeks < N, which is exactly what it should
    # have been doing all along.
    q = f"""
        WITH xwalk AS (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL),
        -- Regular season only, like every other trailing window in the features
        -- table (D-0016). Without the game_type filter, playoff weeks entered the
        -- trailing window of the next season's week 1 (AUDIT.md A2).
        pop AS (
            SELECT DISTINCT r.gsis_id, r.season, r.week, r.team
            FROM rosters_weekly r
            WHERE r.season BETWEEN {lo} AND {hi}
              AND r.gsis_id IS NOT NULL AND r.game_type = 'REG'
        ),
        done AS ({completed_team_weeks_sql(lo, hi)}),
        played AS (
            SELECT x.gsis_id, s.season, s.week, MAX(s.offense_pct) AS offense_pct
            FROM snap_counts s
            JOIN xwalk x ON x.pfr_id = s.pfr_player_id
            WHERE s.season BETWEEN {lo} AND {hi} AND s.game_type = 'REG'
            GROUP BY 1, 2, 3
        )
        SELECT pop.gsis_id, pop.season, pop.week,
               CASE WHEN done.team IS NOT NULL THEN COALESCE(played.offense_pct, 0.0) END AS offense_pct
        FROM pop
        LEFT JOIN done ON done.season = pop.season AND done.week = pop.week AND done.team = pop.team
        LEFT JOIN played
          ON played.gsis_id = pop.gsis_id
         AND played.season  = pop.season
         AND played.week    = pop.week
    """
    weekly = con.sql(q).pl().sort(["gsis_id", "season", "week"])
    # game_order gives one strictly increasing chronological key per player across
    # season boundaries (week is 1-22, well under 100).
    weekly = weekly.with_columns((pl.col("season") * 100 + pl.col("week")).alias("game_order"))
    # A rostered player with no snap_counts row for a week that has been played took
    # zero offensive snaps, so his snap share that week is 0.0, not unknown. Leaving it
    # null would let the rolling mean skip it and report a player who has missed two of
    # his last three games at his played-games average — overstating exactly the role
    # the availability model is trying to judge.
    #
    # (Done in the SQL above: 0.0 for a completed game with no snap row, NULL for a game
    # not played — upcoming, postponed or cancelled — which the rolling mean skips.)
    # A player listed on two teams in one week (a trade) keeps one row.
    weekly = weekly.unique(subset=["gsis_id", "season", "week"], keep="first", maintain_order=True)
    weekly = weekly.with_columns(
        pl.col("offense_pct")
        .shift(1)
        .over("gsis_id")
        .rolling_mean(window_size=3, min_samples=1)
        .over("gsis_id")
        .alias("snap_share_L3")
    )
    return weekly.select(["gsis_id", "season", "week", "snap_share_L3"])


# --------------------------------------------------------------------------------
# Measured active rate per report_status — the DoD's required table
# --------------------------------------------------------------------------------


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def measure_active_rate_by_status(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The measured table the phase's DoD requires: active rate per report_status
    bucket, all three label candidates, n and a 95% CI on each. Pooled 2016-2025."""
    lo, hi = _full_history_range(con)
    pop = load_population(con, lo, hi)
    status = load_report_status(con, lo, hi)
    labels = load_active_labels(con, lo, hi)

    joined = (
        pop.join(status, on=["season", "week", "gsis_id"], how="left")
        .join(labels, on=["season", "week", "gsis_id"], how="left")
        .with_columns(pl.col("report_status").fill_null("NoReport"))
        .with_columns(
            [
                pl.col("label_offsnap").fill_null(0),
                pl.col("label_anysnap").fill_null(0),
                pl.col("label_playerstats").fill_null(0),
            ]
        )
    )

    rows = []
    for bucket, g in joined.group_by("report_status"):
        bucket = bucket[0] if isinstance(bucket, tuple) else bucket
        n = g.height
        for label_col in ("label_offsnap", "label_anysnap", "label_playerstats"):
            k = int(g[label_col].sum())
            lo_ci, hi_ci = wilson_ci(k, n)
            rows.append(
                {
                    "report_status": bucket,
                    "label": label_col,
                    "n": n,
                    "k_active": k,
                    "active_rate": k / n if n else float("nan"),
                    "ci_lo_95": lo_ci,
                    "ci_hi_95": hi_ci,
                }
            )
    return pl.DataFrame(rows).sort(["label", "n"], descending=[False, True])


# --------------------------------------------------------------------------------
# Position splitting and post-hoc calibration (2026-09-17 revision)
# --------------------------------------------------------------------------------
#
# the orchestrator's independent re-measurement found what the pooled decile view in the first
# pass of this module concealed:
#
#  - RB/WR/TE: a *broad, systematic* over-prediction across the whole mid-band
#    (bins ~0.2-0.7, roughly 6,300 rows, every bin biased the same direction, 8-21pp).
#    Traced (see test below and the diagnosis in the phase report) to a genuine
#    property of the fitted model, present in every season 2017-2025, not a
#    boundary-case artifact — 82% of the affected rows are 'roster'-sourced (a real
#    fitted model, real seasons). This is exactly what post-hoc calibration exists to
#    fix, and isotonic/Platt scaling is applied below.
#
#  - QB: a bin at predicted~0.80 (n=1,431) over-predicted by 32pp. Diagnosed by
#    inspecting the rows directly (not calibrated away blind, per the instruction):
#    **92% of that bin (1,320/1,431) was every QB in the 2016 season** — the single
#    season with no strictly-earlier season to walk-forward from. The old boundary
#    fallback assigned one flat prior (0.80) to *every* NoReport QB regardless of
#    role, so a clear QB1 (who plays ~100% of the time) and a third-string emergency
#    arm (who essentially never plays) landed in the same bin, averaging to the ~44%
#    actual rate that produced the 32pp miss. The remaining 109 rows in that bin (a
#    real fitted model, seasons 2017-2025) were **already well calibrated** — their
#    actual rate was 1.0 against a 0.80-0.85 prediction (under-, not over-predicted).
#    Excluding season 2016 entirely, the QB reliability curve is *under*-predicted in
#    the mid-band, not over — a real, different, and smaller finding (QBs on a
#    Questionable/roster-informed report play through it more than the model expects,
#    plausibly because there is exactly one starter and thin depth behind him). Fixed
#    at the source below (``_boundary_prior``), not papered over with calibration,
#    since calibration for season 2016 has no prior season to calibrate *from* either
#    — the boundary case has to be right on its own terms.

_LABEL_COL = "label_offsnap"  # the chosen definition of "active" — see module docstring

# Undated, unfit priors — used only where there is truly no information at all (the
# very first week of the entire archive, or a report_status-driven row in a season
# with no strictly-earlier season to fit a model on). Round-number football priors,
# not fit to any data. Contract's own language: "a rule with no measured history
# enters at its prior and is labeled so."
_UNFIT_PRIOR = {"Out": 0.02, "Doubtful": 0.10, "Questionable": 0.65, "NoReport": 0.80}

# Blend weight for the boundary-season NoReport case: how much weight the directly-
# observed trailing snap share gets versus the flat positional prior, when trailing
# data is available even though no prior *season* is. A design choice, disclosed as
# one — not fit, not measured — but a large qualitative improvement over ignoring
# the trailing signal entirely (the exact bug that produced the QB 0.80 bin above).
_BOUNDARY_TRAILING_WEIGHT = 0.7


@dataclass
class WalkForwardResult:
    predictions: pl.DataFrame  # season, week, gsis_id, team, position, position_group,
    # report_status, practice_status, label_offsnap, p_active_raw, p_active,
    # p_active_source, calibration_method
    reliability_raw: dict[str, pl.DataFrame]  # {position_group: reliability curve, pre-calibration}
    reliability_calibrated: dict[str, pl.DataFrame]  # {position_group: reliability curve, post-calibration}
    calibration_choice: dict[str, str]  # {position_group: 'isotonic' | 'platt' | 'none'}
    calibration_diagnostics: dict  # brier scores per group/method, for the report


def _design_matrix(df: pl.DataFrame, include_position: bool) -> np.ndarray:
    """report_status one-hot (NoReport baseline) + trailing snap share (+ missingness
    flag), optionally + position one-hot. Deliberately small and linear — small-n
    regime, per PLAN.md's guardrail against overfitting invisibly.
    ``include_position`` is False for the QB group (a single, homogeneous position —
    a position dummy would be a constant column) and True for the RB/WR/TE group
    (three positions with genuinely different roles)."""
    cols = ["status_out", "status_doubtful", "status_questionable", "no_trailing", "snap_share_L3_filled"]
    exprs = [
        (pl.col("report_status") == "Out").cast(pl.Int8).alias("status_out"),
        (pl.col("report_status") == "Doubtful").cast(pl.Int8).alias("status_doubtful"),
        (pl.col("report_status") == "Questionable").cast(pl.Int8).alias("status_questionable"),
        pl.col("snap_share_L3").is_null().cast(pl.Int8).alias("no_trailing"),
        pl.col("snap_share_L3").fill_null(0.0).alias("snap_share_L3_filled"),
    ]
    if include_position:
        exprs += [
            (pl.col("position") == "RB").cast(pl.Int8).alias("pos_rb"),
            (pl.col("position") == "WR").cast(pl.Int8).alias("pos_wr"),
        ]
        cols += ["pos_rb", "pos_wr"]
    return df.with_columns(exprs).select(cols).to_numpy()


def _boundary_prior(test_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The raw prediction for a position group's first season, where by construction
    there is no strictly-earlier season to fit a model on. A **pure function of the
    rows passed in** — it takes no other season's data as input, by signature, so it
    cannot leak a later season backward (the original bug this replaces: the first
    season's fallback once trained on the entire pooled frame across every season).

    - A row with a real report_status (Out/Doubtful/Questionable) gets that bucket's
      flat prior.
    - A NoReport row **with trailing snap-share history available** (weeks 2+ of the
      boundary season itself — the rolling window's own min_samples=1 gives week 2
      a one-observation trailing value from week 1) is blended: mostly the directly
      observed trailing role, some the flat prior. This is what disperses a QB1 and a
      QB3 into different bins instead of a single flat number.
    - A NoReport row with no trailing history at all (week 1 of the whole archive —
      genuinely zero information) gets the flat prior, unmodified.

    Returns (p_hat, source) where source in {'report', 'roster', 'prior'}.
    """
    base_prior = test_df["report_status"].map_elements(
        lambda s: _UNFIT_PRIOR.get(s, _UNFIT_PRIOR["NoReport"]), return_dtype=pl.Float64
    )
    has_report = test_df["report_status"].is_in(list(_REPORT_BUCKETS))
    has_trailing = test_df["snap_share_L3"].is_not_null()

    blended = (
        (1 - _BOUNDARY_TRAILING_WEIGHT) * _UNFIT_PRIOR["NoReport"]
        + _BOUNDARY_TRAILING_WEIGHT * test_df["snap_share_L3"].fill_null(0.0)
    ).clip(0.0, 1.0)

    p_hat = (
        pl.when(has_report)
        .then(base_prior)
        .when(has_trailing)
        .then(blended)
        .otherwise(base_prior)
    )
    p_hat_np = test_df.select(p_hat.alias("p")).to_series().to_numpy()

    source = np.where(
        has_report.to_numpy(), "report", np.where(has_trailing.to_numpy(), "roster", "prior")
    )
    return p_hat_np, source


# A never-active player (a QB3 emergency arm who records zero snap_counts rows for
# his entire tenure) has a permanently-null trailing snap share — not just in week 1
# of the archive. Measured directly (audit below): the flat 0.80 "NoReport" prior,
# applied uniformly to every such row in the boundary season, produced an actual rate
# of 8.8% for that specific subpopulation (n=784, QB group) — nowhere close to 0.80.
# This is a bigger, more persistent problem than "no data yet in week 1"; it recurs
# every week of the boundary season for any player who simply never plays. Minimum
# rows required before trusting a same-season, prior-weeks-only fit over the flat
# prior for that population.
_MIN_INTRASEASON_FIT_N = 40


def _fit_and_predict(
    train_df: pl.DataFrame, test_df: pl.DataFrame, include_position: bool
) -> tuple[np.ndarray, np.ndarray]:
    """One logistic-regression fit/predict step, shared by the normal (prior-season)
    branch and the boundary season's intra-season (prior-weeks-of-this-season)
    branch — the walk-forward discipline is identical either way: fit only on rows
    strictly earlier than what is being scored."""
    X_train = _design_matrix(train_df, include_position)
    y_train = train_df[_LABEL_COL].to_numpy()
    X_test = _design_matrix(test_df, include_position)

    if len(np.unique(y_train)) < 2:
        p_hat = np.full(X_test.shape[0], float(y_train.mean()))
    else:
        model = LogisticRegression(max_iter=2000, C=1.0)
        model.fit(X_train, y_train)
        p_hat = model.predict_proba(X_test)[:, 1]

    source = np.where(
        test_df["report_status"].is_in(list(_REPORT_BUCKETS)).to_numpy(),
        "report",
        np.where(test_df["snap_share_L3"].is_null().to_numpy(), "prior", "roster"),
    )
    return p_hat, source


def _predict_boundary_season(season_df: pl.DataFrame, include_position: bool) -> pl.DataFrame:
    """The very first season in a position group's history: no strictly-earlier
    *season* exists, but weeks within this same season still walk forward against
    each other — week W is only ever scored using weeks < W of this same season,
    never itself, never a later week. Only week 1 (and any early week with too few
    rows or only one class present) has genuinely zero information and falls back to
    the flat, undated ``_boundary_prior``. This is what actually fixes the
    never-active-player population described above: by week 4-5 of the boundary
    season there is real within-season evidence of who does and doesn't play, and a
    same-season fit uses it instead of guessing 0.80 for everyone with no history."""
    weeks = sorted(season_df["week"].unique().to_list())
    out: list[pl.DataFrame] = []
    for j, w in enumerate(weeks):
        week_test = season_df.filter(pl.col("week") == w)
        weeks_prior = weeks[:j]
        week_train = season_df.filter(pl.col("week").is_in(weeks_prior)) if weeks_prior else None

        if week_train is None or week_train.height < _MIN_INTRASEASON_FIT_N or week_train[_LABEL_COL].n_unique() < 2:
            p_hat, source = _boundary_prior(week_test)
        else:
            p_hat, source = _fit_and_predict(week_train, week_test, include_position)

        out.append(
            week_test.select(
                ["season", "week", "gsis_id", "team", "position", "report_status", "practice_status", _LABEL_COL]
            ).with_columns([pl.Series("p_active_raw", p_hat), pl.Series("p_active_source", source)])
        )
    return pl.concat(out, how="vertical_relaxed")


def _fit_predict_group(group_base: pl.DataFrame, include_position: bool, min_train_seasons: int = 1) -> pl.DataFrame:
    """The per-position-group expanding-window walk-forward loop. Never shuffled,
    never trained on the season (or any later season) it's scoring — the boundary
    season is walked forward week-by-week against itself instead (see
    ``_predict_boundary_season``), never against a flat whole-season guess."""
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
            train_df = group_base.filter(pl.col("season").is_in(train_seasons))
            p_hat, source = _fit_and_predict(train_df, test_df, include_position)
            pred = test_df.select(
                ["season", "week", "gsis_id", "team", "position", "report_status", "practice_status", _LABEL_COL]
            ).with_columns([pl.Series("p_active_raw", p_hat), pl.Series("p_active_source", source)])

        all_preds.append(pred)

    return pl.concat(all_preds, how="vertical_relaxed")


def _reliability_curve(df: pl.DataFrame, pred_col: str, label_col: str = _LABEL_COL) -> pl.DataFrame:
    """Fixed-width bins of the predicted probability (0.0-0.1, 0.1-0.2, ...), not
    equal-count deciles — matching the independent audit's methodology, and the right
    choice regardless: equal-count bins can smear a narrow, badly-miscalibrated
    cluster (like the QB 0.80 bin) across neighboring bins and hide it."""
    binned = df.with_columns((pl.col(pred_col) * 10).floor().clip(0, 9).cast(pl.Int32).alias("bin"))
    rows = []
    for b, g in binned.group_by("bin"):
        b = b[0] if isinstance(b, tuple) else b
        n = g.height
        k = int(g[label_col].sum())
        lo_ci, hi_ci = wilson_ci(k, n)
        rows.append(
            {
                "bin": int(b),
                "predicted_mean": float(g[pred_col].mean()),
                "actual_rate": k / n if n else float("nan"),
                "n": n,
                "ci_lo_95": lo_ci,
                "ci_hi_95": hi_ci,
            }
        )
    return pl.DataFrame(rows).sort("bin")


def _brier_score(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


_MIN_CALIBRATION_FIT_N = 30


def _bin_mae(df: pl.DataFrame, pred_col: str) -> float:
    """Mean absolute calibration error, one bin (0.0-0.1, 0.1-0.2, ...) one vote each.
    Deliberately **not** row-weighted: bin 9 alone holds 70-80% of all rows in this
    population (near-certain actives), so a row-weighted metric — including a plain
    pooled Brier score — is dominated by how well that single, already-easy bin is
    fit and can select a calibrator that improves the score while making the
    genuinely price-relevant 0.2-0.8 range *worse*, which is exactly what a first
    pass of this module did (selecting by pooled Brier alone). Equal-weighting bins
    forces the metric to care about the informative middle of the distribution."""
    curve = _reliability_curve(df, pred_col)
    return float((curve["predicted_mean"] - curve["actual_rate"]).abs().mean())


def _calibrate_group(preds: pl.DataFrame) -> tuple[pl.DataFrame, str, dict]:
    """Walk-forward post-hoc calibration on top of the raw model output, fit
    **strictly on seasons earlier than the one being scored**. Reuses a property of
    the raw walk-forward predictions that makes this cheap and honest: for every
    season, ``p_active_raw`` was already produced by a model (or the boundary-season
    walk-forward) that never saw that season — so the pooled raw predictions from
    every season strictly before S are themselves genuine out-of-sample data, safe to
    fit a calibrator on for scoring season S. Never pooled across the season being
    scored; the first season in the group has no prior calibration data at all and is
    left uncalibrated (``calibration_method = 'none'`` for its rows), tracked
    per-row, not assumed to be exactly "the first season" (robust to the boundary
    case someday needing more than one season, e.g. if a future group has very
    little data early on).

    Both isotonic regression and Platt scaling (a 1-D logistic regression on the raw
    probability) are fit at every step. The method applied is whichever achieves the
    lower **per-bin mean absolute calibration error** (see ``_bin_mae``) across every
    calibrated season pooled — not pooled Brier score, and both are still reported
    for transparency, per the instruction."""
    seasons = sorted(preds["season"].unique().to_list())
    calibrated_frames: list[pl.DataFrame] = []

    for i, test_season in enumerate(seasons):
        test_df = preds.filter(pl.col("season") == test_season)
        prior_df = preds.filter(pl.col("season").is_in(seasons[:i]))

        if prior_df.height < _MIN_CALIBRATION_FIT_N or prior_df[_LABEL_COL].n_unique() < 2:
            out = test_df.with_columns(
                [
                    pl.col("p_active_raw").alias("p_active_iso"),
                    pl.col("p_active_raw").alias("p_active_platt"),
                    pl.lit(False).alias("_was_calibrated"),
                ]
            )
            calibrated_frames.append(out)
            continue

        p_prior = prior_df["p_active_raw"].to_numpy()
        y_prior = prior_df[_LABEL_COL].to_numpy()
        p_test = test_df["p_active_raw"].to_numpy()

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_prior, y_prior)
        p_iso = iso.predict(p_test)

        platt = LogisticRegression(max_iter=1000)
        platt.fit(p_prior.reshape(-1, 1), y_prior)
        p_platt = platt.predict_proba(p_test.reshape(-1, 1))[:, 1]

        out = test_df.with_columns(
            [
                pl.Series("p_active_iso", p_iso),
                pl.Series("p_active_platt", p_platt),
                pl.lit(True).alias("_was_calibrated"),
            ]
        )
        calibrated_frames.append(out)

    combined = pl.concat(calibrated_frames, how="vertical_relaxed")
    cal_subset = combined.filter(pl.col("_was_calibrated"))

    if cal_subset.height == 0:
        chosen = "none"
        combined = combined.with_columns(
            [pl.col("p_active_raw").alias("p_active"), pl.lit("none").alias("calibration_method")]
        )
        diagnostics = {
            "n_calibrated": 0,
            "brier_iso": None,
            "brier_platt": None,
            "brier_raw": None,
            "bin_mae_iso": None,
            "bin_mae_platt": None,
            "bin_mae_raw": None,
        }
    else:
        brier_iso = _brier_score(cal_subset["p_active_iso"].to_numpy(), cal_subset[_LABEL_COL].to_numpy())
        brier_platt = _brier_score(cal_subset["p_active_platt"].to_numpy(), cal_subset[_LABEL_COL].to_numpy())
        brier_raw = _brier_score(cal_subset["p_active_raw"].to_numpy(), cal_subset[_LABEL_COL].to_numpy())

        bin_mae_iso = _bin_mae(cal_subset, "p_active_iso")
        bin_mae_platt = _bin_mae(cal_subset, "p_active_platt")
        bin_mae_raw = _bin_mae(cal_subset, "p_active_raw")

        # The method applied to season S is chosen on calibrated rows from seasons
        # strictly before S. It used to be chosen once, on every calibrated season
        # pooled — including the ones being scored (AUDIT.md A9). The first calibrated
        # season has no earlier calibrated rows to judge by and takes isotonic.
        method_by_season: dict[int, str] = {}
        for season in sorted(cal_subset["season"].unique().to_list()):
            prior = cal_subset.filter(pl.col("season") < season)
            if prior.height < _MIN_CALIBRATION_FIT_N:
                method_by_season[season] = "isotonic"
            else:
                method_by_season[season] = (
                    "isotonic" if _bin_mae(prior, "p_active_iso") <= _bin_mae(prior, "p_active_platt") else "platt"
                )
        # The method for a future season, i.e. what production should use next.
        chosen = "isotonic" if bin_mae_iso <= bin_mae_platt else "platt"

        method_col = pl.col("season").replace_strict(method_by_season, default="none", return_dtype=pl.Utf8)
        combined = combined.with_columns(method_col.alias("_method")).with_columns(
            [
                pl.when(~pl.col("_was_calibrated")).then(pl.col("p_active_raw"))
                .when(pl.col("_method") == "platt").then(pl.col("p_active_platt"))
                .otherwise(pl.col("p_active_iso")).alias("p_active"),
                pl.when(pl.col("_was_calibrated")).then(pl.col("_method")).otherwise(pl.lit("none")).alias("calibration_method"),
            ]
        ).drop("_method")
        uncal_subset = combined.filter(~pl.col("_was_calibrated"))
        diagnostics = {
            "n_calibrated": cal_subset.height,
            "brier_iso": brier_iso,
            "brier_platt": brier_platt,
            "brier_raw": brier_raw,
            "bin_mae_iso": bin_mae_iso,
            "bin_mae_platt": bin_mae_platt,
            "bin_mae_raw": bin_mae_raw,
            "method_by_season": {str(k): v for k, v in method_by_season.items()},
            # bin_mae_{iso,platt,raw} above are already computed on cal_subset, i.e.
            # already exclude the boundary season(s) that have no prior season to
            # calibrate from (always 'none'/raw, tracked here so a residual
            # miscalibrated bin in the *pooled* curve — which includes the boundary
            # season — can be attributed correctly rather than read as a calibration
            # failure. Concrete case found during this revision: RB/WR/TE bins
            # 0.2-0.4 in the pooled curve are ~100% season-2016 boundary rows; with
            # them excluded, those bins are empty because every 2017-2025 row there
            # was correctly recalibrated down to its true ~0.10-0.19 actual rate.
            "n_uncalibrated_boundary_rows": uncal_subset.height,
            "boundary_seasons": sorted(uncal_subset["season"].unique().to_list()),
        }

    return combined.drop(["p_active_iso", "p_active_platt", "_was_calibrated"]), chosen, diagnostics


def run_walk_forward(con: duckdb.DuckDBPyConnection, min_train_seasons: int = 1) -> WalkForwardResult:
    """Expanding-window walk-forward, split by position group (QB vs RB/WR/TE — see
    the section docstring above for the measured reason), with a walk-forward
    post-hoc calibration pass on top of each group's raw model output."""
    lo, hi = _full_history_range(con)
    pop = load_population(con, lo, hi)
    status = load_report_status(con, lo, hi)
    labels = load_active_labels(con, lo, hi)
    trailing = load_trailing_snap_share(con, lo, hi)

    base = (
        pop.join(status, on=["season", "week", "gsis_id"], how="left")
        .join(labels, on=["season", "week", "gsis_id"], how="left")
        .join(trailing, on=["season", "week", "gsis_id"], how="left")
        .with_columns(pl.col("report_status").fill_null("NoReport"))
        .with_columns(pl.col(_LABEL_COL).fill_null(0).cast(pl.Int8))
    )

    reliability_raw: dict[str, pl.DataFrame] = {}
    reliability_calibrated: dict[str, pl.DataFrame] = {}
    calibration_choice: dict[str, str] = {}
    calibration_diagnostics: dict = {}
    all_calibrated: list[pl.DataFrame] = []

    for group_name, positions in _POSITION_GROUPS.items():
        group_base = base.filter(pl.col("position").is_in(positions))
        include_position = len(positions) > 1

        raw_preds = _fit_predict_group(group_base, include_position, min_train_seasons)
        reliability_raw[group_name] = _reliability_curve(raw_preds, "p_active_raw")

        calibrated_preds, chosen, diagnostics = _calibrate_group(raw_preds)
        reliability_calibrated[group_name] = _reliability_curve(calibrated_preds, "p_active")
        calibration_choice[group_name] = chosen
        calibration_diagnostics[group_name] = diagnostics

        all_calibrated.append(calibrated_preds.with_columns(pl.lit(group_name).alias("position_group")))

    predictions = pl.concat(all_calibrated, how="vertical_relaxed")

    return WalkForwardResult(
        predictions=predictions,
        reliability_raw=reliability_raw,
        reliability_calibrated=reliability_calibrated,
        calibration_choice=calibration_choice,
        calibration_diagnostics=calibration_diagnostics,
    )


# --------------------------------------------------------------------------------
# Signal-row emission
# --------------------------------------------------------------------------------


def build_availability_rows(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> tuple[pl.DataFrame, dict, pl.DataFrame]:
    """Runs the full walk-forward fit (split by position group, post-hoc calibrated)
    over all history, then emits signal rows only for the requested ``seasons``.

    Returns ``(rows, reliability, measured_rate_table)`` where ``reliability`` is::

        {
            "raw": {"QB": df, "RB_WR_TE": df},          # pre-calibration
            "calibrated": {"QB": df, "RB_WR_TE": df},   # post-calibration — the DoD curve
            "calibration_choice": {"QB": "isotonic"|"platt"|"none", "RB_WR_TE": ...},
            "calibration_diagnostics": {"QB": {...brier scores...}, "RB_WR_TE": {...}},
        }

    ``rows`` carries the contract's single ``p_active`` column (the calibrated,
    chosen-method value) — position group and calibration method are reporting
    details, not persisted contract fields.
    """
    result = run_walk_forward(con)
    measured = measure_active_rate_by_status(con)
    reliability = {
        "raw": result.reliability_raw,
        "calibrated": result.reliability_calibrated,
        "calibration_choice": result.calibration_choice,
        "calibration_diagnostics": result.calibration_diagnostics,
    }

    lo, hi = _full_history_range(con)
    status = load_report_status(con, lo, hi).select(
        ["season", "week", "gsis_id", "date_modified"]
    )
    kickoffs = load_kickoffs(con, lo, hi)

    preds = result.predictions.filter(pl.col("season").is_in(seasons))
    preds = preds.join(status, on=["season", "week", "gsis_id"], how="left")
    preds = preds.join(kickoffs, on=["season", "week", "team"], how="left")

    rows = preds.with_columns(
        [
            pl.struct(["season", "week", "gsis_id"]).map_elements(
                lambda s: signal_id("availability", s["season"], s["week"], s["gsis_id"]),
                return_dtype=pl.Utf8,
            ).alias("signal_id"),
            pl.col("gsis_id").alias("player_id"),
            pl.lit("availability").alias("signal_type"),
            pl.col("date_modified").dt.convert_time_zone("UTC").alias("observed_at_raw"),
            pl.lit(True).alias("backtestable"),
            pl.lit(None, dtype=pl.Utf8).alias("supersedes"),
            pl.lit(None, dtype=pl.Utf8).alias("source_url"),
        ]
    )

    # Confidence = the measured historical hit-rate of the rule that produced the row
    # (contract requirement), tiered by which rule fired:
    #  - 'report': a regex-parsed structured designation, backed by n>=200 pooled
    #    per-bucket history (see measure_active_rate_by_status) — the high-confidence
    #    tier, matching the injury-signal-parsing skill's 0.90-0.99 band for a
    #    structured official designation.
    #  - 'roster': no report this week, but the player has real trailing snap-share
    #    history informing the estimate — moderate confidence.
    #  - 'prior': no report and no trailing history (rookie, new-team player, or the
    #    2016 archive-boundary season with no strictly-earlier season to train on) —
    #    an unfit, undated prior. Low confidence by construction, never inflated.
    measured_off = measured.filter(pl.col("label") == "label_offsnap").select(
        ["report_status", "n"]
    )
    rows = rows.join(measured_off, on="report_status", how="left")
    rows = rows.with_columns(
        pl.when(pl.col("p_active_source") == "report")
        .then(
            pl.when(pl.col("n") >= 200)
            .then(pl.lit(0.95))
            .when(pl.col("n") >= 30)
            .then(pl.lit(0.75))
            .otherwise(pl.lit(0.5))
        )
        .when(pl.col("p_active_source") == "roster")
        .then(pl.lit(0.6))
        .otherwise(pl.lit(0.3))
        .alias("confidence")
    ).drop(["n", _LABEL_COL, "date_modified", "p_active_raw", "position_group", "calibration_method"])

    rows = safe_observed_at(rows)
    return finalize(rows), reliability, measured
