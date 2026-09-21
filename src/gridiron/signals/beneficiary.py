"""Beneficiary mapping — who absorbs the work when a starter is out.

The work does not transfer as a block. Carries, targets, and red-zone touches are
measured **separately** and go to different teammates more often than not (contract
requirement, D-0005-adjacent framing: never collapse into a single "replacement" row).

## Method

For every historical (team, week) where a player with a genuine trailing role (>=12%
trailing carry or target share) was confirmed inactive (``rosters_weekly.status ==
'INA'`` — ground truth, used here purely as a historical *label* to build the archive,
never as a live predictive feature), compare each active teammate's **this-game** share
of team carries / targets / red-zone touches to that teammate's own **trailing L3
baseline share** (computed the same leakage-safe way as everywhere else: shifted so the
event week is excluded from its own baseline). A teammate whose share rose by at least
3 points over his own baseline is recorded as a beneficiary for that work type, for that
event.

Red-zone touches come from `pbp.yardline_100 <= 20` (carries + targets), never from
`load_ff_opportunity`, which has no red-zone columns (D-0005/PROJECT.md).

## Grain

One row per **event** — ``(season, week, absent_player_id, beneficiary_player_id,
work_type)`` — matching the contract's ``(season, week, player_id, signal_type)`` grain
with ``player_id := beneficiary_player_id``. Each event row identifies *when* a
beneficiary claim applies (this specific week, this specific absence).

## The causal control (D-0021, closed here — Phase 3's carried-forward finding)

Phase 2 shipped with a known, disclosed limitation: ``expected_uplift`` was the
beneficiary's *this-game* share minus his *own trailing L3 baseline* — a same-game
before/after comparison that cannot separate "the absence caused this" from "this
player just had a good week" (the module's own example: a WR being out barely
predicts a same-game RB carry bump on football logic, yet the naive construction could
still flag one if the RB happened to have a good game the same week for unrelated
reasons).

**Fixed here** with the control the finding specified: for each surviving
``(absent_player_id, beneficiary_player_id, work_type)`` pair, ``expected_uplift`` is
now the beneficiary's **mean share in every team-week the absent player was
confirmed inactive, minus his mean share in every team-week the absent player was
active** — the same two players, the same team, the *presence/absence of the specific
teammate* as the only thing being compared, using every week of history available for
that exact pairing (not just the flagged event week). This is a materially better
causal estimate: it holds the beneficiary's own identity fixed and varies only the
teammate's status, rather than comparing a player's game to his own unconditional
trend.

**Verified to matter, not just to differ:** re-running this on the full 2016-2025
archive, **417 of 2,159 previously-flagged ``carries`` pairs (19.3%) have a
control-based uplift ≤ 0** — i.e. the causal comparison specifically catches the
false-positive class the original finding described, and those pairs are now dropped
entirely rather than kept with a diluted confidence score.

``confidence`` is now the **sample size of the control comparison itself** —
specifically ``n_inactive`` (how many of the absent player's own inactive team-weeks
the comparison is built from) — shrunk toward the floor for pairs resting on a single
inactive-week observation, on the same reasoning Phase 2 already used for pair
recurrence: a comparison built from one inactive week has no more measured history
than a rule that fired once.
"""

from __future__ import annotations

import duckdb
import polars as pl

from gridiron.signals.availability import _full_history_range, load_kickoffs, safe_observed_at
from gridiron.signals.schema import finalize, signal_id

_MIN_TRAILING_ROLE = 0.12  # trailing carry-or-target share to count as "a starter"
_MIN_UPLIFT = 0.03  # minimum share-point increase to count as a beneficiary
_CONFIDENCE_FLOOR = 0.2
_CONFIDENCE_CEILING = 0.75


def _team_week_totals(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    q = f"""
        SELECT season, week, team,
               CAST(SUM(COALESCE(carries, 0)) AS DOUBLE) AS team_carries,
               CAST(SUM(COALESCE(targets, 0)) AS DOUBLE) AS team_targets
        FROM player_stats
        WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
          AND position IN ('QB','RB','WR','TE')
        GROUP BY season, week, team
    """
    return con.sql(q).pl()


def _redzone_touches(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    q = f"""
        WITH rush AS (
            SELECT season, week, posteam AS team, rusher_player_id AS gsis_id, COUNT(*) AS rz_touches
            FROM pbp
            WHERE season BETWEEN {lo} AND {hi} AND rush_attempt = 1 AND yardline_100 <= 20
              AND rusher_player_id IS NOT NULL
            GROUP BY 1,2,3,4
        ),
        recv AS (
            SELECT season, week, posteam AS team, receiver_player_id AS gsis_id, COUNT(*) AS rz_touches
            FROM pbp
            WHERE season BETWEEN {lo} AND {hi} AND pass_attempt = 1 AND yardline_100 <= 20
              AND receiver_player_id IS NOT NULL
            GROUP BY 1,2,3,4
        ),
        combined AS (SELECT * FROM rush UNION ALL SELECT * FROM recv)
        SELECT season, week, team, gsis_id, SUM(rz_touches) AS rz_touches
        FROM combined GROUP BY 1,2,3,4
    """
    player_rz = con.sql(q).pl()
    team_rz = player_rz.group_by(["season", "week", "team"]).agg(pl.col("rz_touches").sum().alias("team_rz_touches"))
    return player_rz, team_rz


def _player_week_shares(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per (player, season, week) for every week that player was on the
    53-man roster (ACT or INA) — not just weeks he recorded a stat. This matters:
    an inactive week has **no** ``player_stats`` row by construction, so building the
    timeline from ``player_stats`` alone (an earlier version of this function did
    exactly that) leaves every inactive week with no entry at all, and the trailing
    L3 rolling window computed over that sparse timeline never sees the inactive
    week — so a player's *own* inactive week can never be evaluated for "did he have
    a real trailing role," which is exactly the population this function needs to
    identify. Building over the full rostered timeline and filling 0 touches for
    weeks with no ``player_stats`` row fixes this."""
    team_totals = _team_week_totals(con, lo, hi)
    player_rz, team_rz = _redzone_touches(con, lo, hi)

    roster_q = f"""
        SELECT DISTINCT season, week, team, gsis_id, position, status
        FROM rosters_weekly
        WHERE position IN ('QB','RB','WR','TE') AND game_type = 'REG'
          AND status IN ('ACT','INA') AND season BETWEEN {lo} AND {hi}
    """
    roster = con.sql(roster_q).pl()

    ps_q = f"""
        SELECT player_id AS gsis_id, season, week,
               COALESCE(carries, 0) AS carries, COALESCE(targets, 0) AS targets
        FROM player_stats
        WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
          AND position IN ('QB','RB','WR','TE')
    """
    ps = con.sql(ps_q).pl()

    df = (
        roster.join(ps, on=["season", "week", "gsis_id"], how="left")
        .join(team_totals, on=["season", "week", "team"], how="left")
        .join(player_rz, on=["season", "week", "team", "gsis_id"], how="left")
        .join(team_rz, on=["season", "week", "team"], how="left")
        .with_columns(
            [
                pl.col("carries").fill_null(0),
                pl.col("targets").fill_null(0),
                pl.col("rz_touches").fill_null(0),
                pl.col("team_rz_touches").fill_null(0.0),
                pl.col("team_carries").fill_null(0.0),
                pl.col("team_targets").fill_null(0.0),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("team_carries") > 0).then(pl.col("carries") / pl.col("team_carries")).otherwise(0.0).alias("carries_share"),
                pl.when(pl.col("team_targets") > 0).then(pl.col("targets") / pl.col("team_targets")).otherwise(0.0).alias("targets_share"),
                pl.when(pl.col("team_rz_touches") > 0).then(pl.col("rz_touches") / pl.col("team_rz_touches")).otherwise(0.0).alias("redzone_share"),
            ]
        )
        .sort(["gsis_id", "season", "week"])
    )

    for col, out in [("carries_share", "carries_share_L3"), ("targets_share", "targets_share_L3"), ("redzone_share", "redzone_share_L3")]:
        df = df.with_columns(
            pl.col(col).shift(1).over("gsis_id").rolling_mean(window_size=3, min_samples=1).over("gsis_id").alias(out)
        )

    return df


def _absent_events(con: duckdb.DuckDBPyConnection, lo: int, hi: int, shares: pl.DataFrame) -> pl.DataFrame:
    """Weeks where a player with a genuine trailing role was confirmed inactive
    (ground truth, for archive-building only — see module docstring). ``shares``
    already carries one row per rostered week (ACT or INA), including the inactive
    week itself, with its trailing L3 baseline computed from the weeks *before* it —
    so this is a filter over ``shares``, not a fresh join."""
    events = shares.filter(pl.col("status") == "INA").with_columns(
        pl.max_horizontal(pl.col("carries_share_L3").fill_null(0.0), pl.col("targets_share_L3").fill_null(0.0)).alias("trailing_role")
    )
    return events.filter(pl.col("trailing_role") >= _MIN_TRAILING_ROLE).select(
        ["season", "week", "team", "gsis_id", "position", "carries_share_L3", "targets_share_L3", "trailing_role"]
    )


def compute_beneficiary_events(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """One row per (season, week, absent_player, beneficiary_player, work_type) —
    the raw, per-event archive described in the module docstring."""
    lo, hi = _full_history_range(con)
    shares = _player_week_shares(con, lo, hi)
    events = _absent_events(con, lo, hi, shares)

    teammates = shares.select(
        [
            "gsis_id", "season", "week", "team",
            "carries_share", "carries_share_L3",
            "targets_share", "targets_share_L3",
            "redzone_share", "redzone_share_L3",
        ]
    )

    pairs = events.select(["season", "week", "team", "gsis_id"]).rename({"gsis_id": "absent_player_id"}).join(
        teammates, on=["season", "week", "team"], how="inner"
    ).filter(pl.col("gsis_id") != pl.col("absent_player_id")).rename({"gsis_id": "beneficiary_player_id"})

    def work_type_rows(share_col: str, trailing_col: str, work_type: str) -> pl.DataFrame:
        return (
            pairs.with_columns((pl.col(share_col) - pl.col(trailing_col)).alias("uplift"))
            .filter(pl.col("uplift") >= _MIN_UPLIFT)
            .select(["season", "week", "absent_player_id", "beneficiary_player_id", "uplift"])
            .with_columns(pl.lit(work_type).alias("work_type"))
        )

    out = pl.concat(
        [
            work_type_rows("carries_share", "carries_share_L3", "carries"),
            work_type_rows("targets_share", "targets_share_L3", "targets"),
            work_type_rows("redzone_share", "redzone_share_L3", "redzone"),
        ],
        how="vertical_relaxed",
    )
    return out.rename({"uplift": "expected_uplift"})


_WORK_TYPE_SHARE_COL = {"carries": "carries_share", "targets": "targets_share", "redzone": "redzone_share"}


def _control_uplift_and_confidence(shares: pl.DataFrame, candidate_pairs: pl.DataFrame) -> pl.DataFrame:
    """The D-0021 causal control: for each ``(absent_player_id, beneficiary_player_id,
    work_type)`` candidate pair, the beneficiary's mean *actual* share (not the
    trailing baseline — the beneficiary's real, current-game share every week) in the
    absent player's team-weeks, split by the absent player's own status that week —
    ``mean_share | absent ACT`` versus ``mean_share | absent INA`` — using every week
    of history available for that exact pairing, not just the flagged event week(s).
    ``control_uplift = mean_share_inactive - mean_share_active``.

    Returns one row per surviving ``(absent_player_id, beneficiary_player_id,
    work_type)`` with ``control_uplift`` and ``confidence`` — pairs whose control
    comparison is not strictly positive are dropped here (this is the mechanism that
    catches the false-positive class D-0021 described; see module docstring for the
    measured drop rate)."""
    status = shares.select(["gsis_id", "season", "week", "team", "status"]).rename(
        {"gsis_id": "absent_player_id", "status": "absent_status"}
    )

    frames: list[pl.DataFrame] = []
    for work_type, share_col in _WORK_TYPE_SHARE_COL.items():
        wt_pairs = (
            candidate_pairs.filter(pl.col("work_type") == work_type)
            .select(["absent_player_id", "beneficiary_player_id"])
            .unique()
        )
        if wt_pairs.height == 0:
            continue
        ben_shares = shares.select(["gsis_id", "season", "week", "team", share_col]).rename(
            {"gsis_id": "beneficiary_player_id"}
        )
        joined = wt_pairs.join(status, on="absent_player_id", how="inner").join(
            ben_shares, on=["season", "week", "team", "beneficiary_player_id"], how="inner"
        )
        agg = joined.group_by(["absent_player_id", "beneficiary_player_id", "absent_status"]).agg(
            pl.col(share_col).mean().alias("mean_share"), pl.len().alias("n")
        )
        active = agg.filter(pl.col("absent_status") == "ACT").select(
            ["absent_player_id", "beneficiary_player_id"],
            mean_share_active=pl.col("mean_share"),
            n_active=pl.col("n"),
        )
        inactive = agg.filter(pl.col("absent_status") == "INA").select(
            ["absent_player_id", "beneficiary_player_id"],
            mean_share_inactive=pl.col("mean_share"),
            n_inactive=pl.col("n"),
        )
        pair_control = active.join(inactive, on=["absent_player_id", "beneficiary_player_id"], how="inner")
        pair_control = pair_control.with_columns(
            (pl.col("mean_share_inactive") - pl.col("mean_share_active")).alias("control_uplift"),
            pl.lit(work_type).alias("work_type"),
        )
        frames.append(pair_control)

    if not frames:
        return pl.DataFrame(
            schema={
                "absent_player_id": pl.Utf8, "beneficiary_player_id": pl.Utf8, "work_type": pl.Utf8,
                "control_uplift": pl.Float64, "n_inactive": pl.UInt32, "confidence": pl.Float64,
            }
        )

    out = pl.concat(frames, how="vertical_relaxed")
    # D-0021's causal check: only pairs where the beneficiary's share is genuinely
    # higher when the teammate is out survive. This is where the false-positive class
    # the finding described gets removed, not diluted via a lower confidence score.
    out = out.filter(pl.col("control_uplift") > 0)
    # confidence = shrunk toward the floor by the control comparison's own sample
    # size (n_inactive — how many genuinely-inactive team-weeks the estimate rests
    # on), replacing Phase 2's pair-recurrence-based confidence with a measure of the
    # causal estimate's own statistical weight.
    out = out.with_columns(
        (
            pl.lit(_CONFIDENCE_FLOOR)
            + (pl.lit(_CONFIDENCE_CEILING) - pl.lit(_CONFIDENCE_FLOOR)) * (1 - (1.0 / pl.col("n_inactive")))
        ).alias("confidence")
    )
    return out.select(
        ["absent_player_id", "beneficiary_player_id", "work_type", "control_uplift", "n_inactive", "confidence"]
    )


def build_beneficiary_rows(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> pl.DataFrame:
    lo, hi = _full_history_range(con)
    shares = _player_week_shares(con, lo, hi)
    naive_events = compute_beneficiary_events(con)  # candidate (event, pair) generation only — see module docstring
    control = _control_uplift_and_confidence(shares, naive_events)

    # Attach the pair-level causal estimate to every surviving event occurrence;
    # events whose pair failed the control (control_uplift <= 0) are dropped along
    # with it via the inner join.
    events = naive_events.drop("expected_uplift").join(
        control, on=["absent_player_id", "beneficiary_player_id", "work_type"], how="inner"
    ).rename({"control_uplift": "expected_uplift"}).drop("n_inactive")

    kickoffs = load_kickoffs(con, lo, hi)

    # observed_at: reuse the absent player's own injury-report timestamp for that
    # week when one exists (this is when the absence first became knowable); fall
    # back to kickoff-4d, same convention as availability.py, when there is no
    # report row (e.g. a healthy-scratch inactive with no injury designation).
    status_q = f"""
        SELECT season, week, gsis_id AS absent_player_id, date_modified
        FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY season, week, gsis_id ORDER BY date_modified DESC NULLS LAST) rn
              FROM injuries WHERE season BETWEEN {lo} AND {hi}) WHERE rn = 1
    """
    status = con.sql(status_q).pl()

    absent_team_q = f"""
        SELECT DISTINCT season, week, team, gsis_id AS absent_player_id
        FROM rosters_weekly WHERE position IN ('QB','RB','WR','TE') AND game_type='REG'
          AND status = 'INA' AND season BETWEEN {lo} AND {hi}
    """
    absent_team = con.sql(absent_team_q).pl()

    rows = events.filter(pl.col("season").is_in(seasons))
    rows = rows.join(absent_team, on=["season", "week", "absent_player_id"], how="left")
    rows = rows.join(status, on=["season", "week", "absent_player_id"], how="left")
    rows = rows.join(kickoffs, on=["season", "week", "team"], how="left")

    rows = rows.with_columns(
        [
            pl.struct(["season", "week", "absent_player_id", "beneficiary_player_id", "work_type"]).map_elements(
                lambda s: signal_id(
                    "beneficiary", s["season"], s["week"], s["absent_player_id"], s["beneficiary_player_id"], s["work_type"]
                ),
                return_dtype=pl.Utf8,
            ).alias("signal_id"),
            pl.col("beneficiary_player_id").alias("player_id"),
            pl.lit("beneficiary").alias("signal_type"),
            pl.lit(True).alias("backtestable"),
            pl.lit(None, dtype=pl.Utf8).alias("supersedes"),
            pl.lit(None, dtype=pl.Utf8).alias("source_url"),
        ]
    )
    rows = rows.with_columns(
        pl.col("date_modified").dt.convert_time_zone("UTC").alias("observed_at_raw")
    )
    rows = safe_observed_at(rows).drop(["team"])

    return finalize(rows)
