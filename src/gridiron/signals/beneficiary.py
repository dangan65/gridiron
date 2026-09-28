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
# Injury-report designations treated as an absence for the forward-looking trigger.
# Measured active rates (Phase 2, pooled 2016-2025): Out 0.07%, Doubtful 1.21%.
# Questionable (64.6% active) is excluded — see forward_absent_events.
_ABSENCE_DESIGNATIONS = ("Out", "Doubtful")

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

    # `status` is ground truth but retrospective: INA is the confirmed inactive list,
    # published ~90 minutes before kickoff, so it is empty for a week that has not been
    # played. `report_status` is the Friday designation and IS available before an
    # upcoming game. Both are carried; see `_absent_events` for how each is used
    # (D-0042).
    roster_q = f"""
        SELECT DISTINCT r.season, r.week, r.team, r.gsis_id, r.position, r.status,
               i.report_status
        FROM rosters_weekly r
        LEFT JOIN (
            SELECT season, week, gsis_id, report_status FROM (
                SELECT season, week, gsis_id, report_status,
                       ROW_NUMBER() OVER (PARTITION BY season, week, gsis_id
                                          ORDER BY date_modified DESC NULLS LAST) rn
                FROM injuries WHERE season BETWEEN {lo} AND {hi}
            ) WHERE rn = 1
        ) i ON i.season = r.season AND i.week = r.week AND i.gsis_id = r.gsis_id
        WHERE r.position IN ('QB','RB','WR','TE') AND r.game_type = 'REG'
          AND r.status IN ('ACT','INA') AND r.season BETWEEN {lo} AND {hi}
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


def forward_absent_events(shares: pl.DataFrame) -> pl.DataFrame:
    """Absences that are knowable *before* kickoff, for projecting a week not yet played.

    ``_absent_events`` triggers on ``status == 'INA'`` — the confirmed inactive list,
    published about 90 minutes before kickoff. It is ground truth and it is the right
    basis for building the historical archive, but it is **empty for an upcoming week**,
    so beneficiary signals contributed nothing at all to a live projection (D-0042).

    This trigger is the Friday injury report instead. ``Out`` and ``Doubtful`` are
    treated as absences on Phase 2's own measured active rates — **Out 0.07% active,
    Doubtful 1.21%** — so calling them absent is a measurement, not an assumption.
    ``Questionable`` is deliberately excluded: at 64.6% active it is not an absence, and
    routing a starter's workload away on a coin flip would be worse than routing none.

    Only the *trigger* is forward-looking. The uplift magnitudes still come from
    ``_control_uplift_and_confidence``, learned from weeks the player genuinely missed,
    so a pair that has never been observed produces nothing here — which is the honest
    outcome when there is no evidence for it.
    """
    events = shares.filter(pl.col("report_status").is_in(_ABSENCE_DESIGNATIONS)).with_columns(
        pl.max_horizontal(
            pl.col("carries_share_L3").fill_null(0.0), pl.col("targets_share_L3").fill_null(0.0)
        ).alias("trailing_role")
    )
    return events.filter(pl.col("trailing_role") >= _MIN_TRAILING_ROLE).select(
        ["season", "week", "team", "gsis_id", "position", "trailing_role"]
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


def _unplayed_team_weeks(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """``(season, week, team)`` rows whose game has not been played.

    **Team-week, not week.** A week is routinely part-played: on 2026-09-27, ATL and GB
    had played Thursday while thirty teams kicked off that afternoon. Week-granular logic
    classified the whole of week 3 as "played" the moment the Thursday snap counts landed,
    which silenced this trigger for every Sunday team — precisely when 69 players were
    listed Out and the signal was most wanted.

    ``schedules.result`` is the signal rather than snap-count presence: it is null until
    the game is complete, and it is per game rather than per week.
    """
    q = f"""
        SELECT season, week, home_team AS team FROM schedules
        WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi} AND result IS NULL
        UNION ALL
        SELECT season, week, away_team AS team FROM schedules
        WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi} AND result IS NULL
    """
    return con.sql(q).pl()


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
    ).rename({"control_uplift": "expected_uplift"}).drop("n_inactive").with_columns(
        pl.lit("inactive").alias("absence_trigger")
    )

    # D-0042: the forward path. Candidate *discovery* above needs outcomes — it compares
    # a teammate's realized share against his trailing baseline — so it can only ever
    # look backwards. But the learned pair table is exactly what an upcoming week needs:
    # for a player reported Out, who has historically absorbed his work, and by how much.
    # Only the trigger is forward-looking; every magnitude still comes from weeks the
    # player genuinely missed.
    # Restricted to weeks that have not been played. For a played week the archive must
    # record what actually happened — the confirmed-inactive trigger plus the observed
    # uplift — and applying the learned expectation there instead would fill history
    # with beneficiaries who did not in fact receive the work (measured: it inflated the
    # archive from 9,264 rows to 25,275). The learned expectation is the right answer
    # only where the outcome does not exist yet.
    unplayed = _unplayed_team_weeks(con, lo, hi)

    # The pair table is learned from history, when these two WERE teammates. Applying it
    # forward without checking the current roster routes a starter's workload to a player
    # on another team: on 2026-09-27 this handed Rico Dowdle's (PIT) carries to Tony
    # Pollard (TEN) and his targets to CeeDee Lamb (DAL) — 18 of 56 rows crossed teams.
    # A beneficiary must be a teammate in the week being projected.
    roster_now = shares.select(["season", "week", "gsis_id", "team"]).unique()
    forward = (
        forward_absent_events(shares)
        .join(unplayed, on=["season", "week", "team"], how="inner")
        .select(["season", "week", "team", "gsis_id"])
        .rename({"gsis_id": "absent_player_id"})
        .join(control, on="absent_player_id", how="inner")
        .join(
            roster_now.rename({"gsis_id": "beneficiary_player_id", "team": "beneficiary_team"}),
            on=["season", "week", "beneficiary_player_id"],
            how="inner",
        )
        .filter(pl.col("team") == pl.col("beneficiary_team"))
        .drop("beneficiary_team")
        .rename({"control_uplift": "expected_uplift"})
        .drop("n_inactive")
        .with_columns(pl.lit("report").alias("absence_trigger"))
    )

    # A week that has been played uses the confirmed-inactive row, which is ground
    # truth; the report-triggered row for the same absence is redundant there. `unique`
    # keeps the first occurrence, and `events` is concatenated first, so historical rows
    # win every collision and the forward path only ever adds weeks nothing else covers.
    key = ["season", "week", "absent_player_id", "beneficiary_player_id", "work_type"]
    events = pl.concat([events, forward.select(events.columns)], how="vertical_relaxed").unique(
        subset=key, keep="first", maintain_order=True
    )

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

    # No status filter: this only answers "which team was the absent player on that
    # week", which is true regardless of whether he was confirmed inactive or merely
    # reported Out. Filtering to INA here left every forward-path row (D-0042) with a
    # null team, hence no kickoff, hence a fallback observed_at it did not need.
    absent_team_q = f"""
        SELECT DISTINCT season, week, team, gsis_id AS absent_player_id
        FROM rosters_weekly WHERE position IN ('QB','RB','WR','TE') AND game_type='REG'
          AND status IN ('ACT','INA') AND season BETWEEN {lo} AND {hi}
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
