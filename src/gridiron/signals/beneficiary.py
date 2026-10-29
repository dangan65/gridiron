"""Beneficiary mapping — who absorbs the work when a starter is out.

The work does not transfer as a block. Carries, targets, and red-zone touches are
measured **separately** and go to different teammates more often than not (contract
requirement, D-0005-adjacent framing: never collapse into a single "replacement" row).

## Method (D-0052 — rebuilt after the 2026-10-14 audit)

For a week ``(S, W)`` being predicted, played or not:

1. **Trigger.** A player with a genuine trailing role (>=12% trailing carry or target
   share, shifted so week ``W`` is excluded) is designated **Out or Doubtful** on that
   week's injury report (``forward_absent_events``). Measured active rates: Out 0.07%,
   Doubtful 1.21%; Questionable (64.6%) is not an absence.
2. **Candidates.** Every teammate rostered that week, whatever he went on to do.
3. **Magnitude.** The D-0021 causal control for that exact pair — the teammate's mean
   share in weeks the absent player was confirmed inactive minus his mean share in weeks
   the absent player was active — computed **only from weeks strictly before ``(S, W)``**
   (``_pair_history`` + ``_asof_uplift``). Rows below ``_MIN_UPLIFT`` are not emitted.

**Why it changed.** The previous version discovered candidates by comparing each
teammate's *this-game* share against his trailing baseline and kept only those whose
share rose — so a beneficiary row existed for a historical week only if the beneficiary
had in fact received the work. Players with zero touches never carried a nonzero
beneficiary feature (0 of 33,607 player-weeks), and the uplift was averaged over every
season including future ones. The gate scored those leaked features, and live weeks —
which used the report trigger and the learned table — fed the model a feature
distribution it had only ever seen on outcome-confirmed rows (AUDIT.md A1).

The confirmed inactive list (``rosters_weekly.status == 'INA'``) is still used, but only
as a *label* for weeks already in the past when learning a pair's magnitude. It is never
the trigger, because it publishes ~90 minutes before kickoff and is empty for every
upcoming week.

``rosters_weekly`` carries no INA status before 2019 (D6 in AUDIT.md), so no pair can be
learned from 2016-2018 and beneficiary features are 0 for those seasons.

Red-zone touches come from `pbp.yardline_100 <= 20` (carries + targets), never from
`load_ff_opportunity`, which has no red-zone columns (D-0005/PROJECT.md).

## Grain

One row per ``(season, week, absent_player_id, beneficiary_player_id, work_type)``,
matching the contract's ``(season, week, player_id, signal_type)`` grain with
``player_id := beneficiary_player_id``.

``confidence`` is shrunk toward the floor by ``n_inactive``, the number of prior
inactive weeks the pair's estimate rests on.
"""

from __future__ import annotations

import duckdb
import polars as pl

from gridiron.signals.availability import _full_history_range, load_kickoffs, safe_observed_at
from gridiron.signals.schema import finalize, signal_id

_MIN_TRAILING_ROLE = 0.12  # trailing carry-or-target share to count as "a starter"
_MIN_UPLIFT = 0.03  # minimum share-point increase to count as a beneficiary
# A pair's "absent player active" baseline needs a few weeks behind it; one game with
# the starter active is not a baseline.
_MIN_PRIOR_ACTIVE_WEEKS = 3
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
    # upcoming game. Both are carried: `report_status` is the trigger, `status` the
    # label used when learning a pair from past weeks (D-0042, D-0052).
    roster_q = f"""
        SELECT DISTINCT r.season, r.week, r.team, r.gsis_id, r.position, r.status,
               i.report_status
        FROM rosters_weekly r
        LEFT JOIN (
            SELECT season, week, gsis_id, report_status FROM (
                SELECT season, week, gsis_id, report_status,
                       ROW_NUMBER() OVER (PARTITION BY season, week, gsis_id
                                          ORDER BY date_modified DESC NULLS LAST, report_status) rn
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


def forward_absent_events(shares: pl.DataFrame) -> pl.DataFrame:
    """Absences that are knowable *before* kickoff — the trigger for every week, played
    or not (D-0052), so training and serving see the same feature.

    The confirmed inactive list (``status == 'INA'``) publishes about 90 minutes before
    kickoff and is empty for an upcoming week (D-0042), so it cannot be the trigger
    without giving training and serving different features.

    This trigger is the injury report instead. ``Out`` and ``Doubtful`` are
    treated as absences on Phase 2's own measured active rates — **Out 0.07% active,
    Doubtful 1.21%** — so calling them absent is a measurement, not an assumption.
    ``Questionable`` is deliberately excluded: at 64.6% active it is not an absence, and
    routing a starter's workload away on a coin flip would be worse than routing none.

    The uplift magnitudes come from ``_asof_uplift``, learned from earlier weeks the
    player genuinely missed, so a pair that has never been observed produces nothing —
    the honest outcome when there is no evidence for it.
    """
    events = shares.filter(pl.col("report_status").is_in(_ABSENCE_DESIGNATIONS)).with_columns(
        pl.max_horizontal(
            pl.col("carries_share_L3").fill_null(0.0), pl.col("targets_share_L3").fill_null(0.0)
        ).alias("trailing_role")
    )
    return events.filter(pl.col("trailing_role") >= _MIN_TRAILING_ROLE).select(
        ["season", "week", "team", "gsis_id", "position", "trailing_role"]
    )


_SHARE_COLS = {"carries": "carries_share", "targets": "targets_share", "redzone": "redzone_share"}


def _pair_history(shares: pl.DataFrame, absent_ids: pl.Series) -> pl.DataFrame:
    """Learning rows for the pair table: one row per ``(absent_player_id,
    beneficiary_player_id, season, week)`` where the two were on the same team, the
    beneficiary was **active**, and the absent player was either active or confirmed
    inactive. Each row carries the beneficiary's realized shares that week and running
    totals **inclusive of that week**, split by the absent player's status.

    Only absent players who can ever be queried (``absent_ids``) are kept — every other
    pair is dead weight. The running totals are consumed by an as-of join that excludes
    the exact week (``_asof_uplift``), so a week's own outcome never reaches its own
    estimate."""
    a = shares.filter(
        pl.col("status").is_in(["ACT", "INA"]) & pl.col("gsis_id").is_in(absent_ids.implode())
    ).select(
        "season", "week", "team",
        pl.col("gsis_id").alias("absent_player_id"),
        (pl.col("status") == "INA").alias("a_inactive"),
    )
    b = shares.filter(pl.col("status") == "ACT").select(
        "season", "week", "team",
        pl.col("gsis_id").alias("beneficiary_player_id"),
        *list(_SHARE_COLS.values()),
    )
    hist = (
        a.join(b, on=["season", "week", "team"], how="inner")
        .filter(pl.col("absent_player_id") != pl.col("beneficiary_player_id"))
        .with_columns((pl.col("season") * 100 + pl.col("week")).alias("t"))
        .sort(["absent_player_id", "beneficiary_player_id", "t"])
    )
    pair = ["absent_player_id", "beneficiary_player_id"]
    ina = pl.col("a_inactive").cast(pl.Int32)
    act = (~pl.col("a_inactive")).cast(pl.Int32)
    cums = [ina.cum_sum().over(pair).alias("n_ina"), act.cum_sum().over(pair).alias("n_act")]
    for wt, col in _SHARE_COLS.items():
        cums.append((pl.col(col) * ina).cum_sum().over(pair).alias(f"sum_ina_{wt}"))
        cums.append((pl.col(col) * act).cum_sum().over(pair).alias(f"sum_act_{wt}"))
    return hist.with_columns(cums).select(["t", *pair, "n_ina", "n_act", *[c for wt in _SHARE_COLS for c in (f"sum_ina_{wt}", f"sum_act_{wt}")]])


def _asof_uplift(events: pl.DataFrame, history: pl.DataFrame) -> pl.DataFrame:
    """For each ``(season, week, absent, beneficiary)`` candidate, the D-0021 control
    estimate computed from **strictly earlier weeks only**:
    ``mean share | absent inactive − mean share | absent active``, per work type.

    Returns long-form rows ``(season, week, team, absent_player_id, beneficiary_player_id,
    work_type, expected_uplift, n_inactive)`` for estimates that clear ``_MIN_UPLIFT``
    with at least one prior inactive and ``_MIN_PRIOR_ACTIVE_WEEKS`` prior active weeks.
    """
    ev = events.with_columns((pl.col("season") * 100 + pl.col("week")).alias("t")).sort("t")
    joined = ev.join_asof(
        history.sort("t"),
        on="t",
        by=["absent_player_id", "beneficiary_player_id"],
        strategy="backward",
        allow_exact_matches=False,  # the week being predicted never informs itself
        check_sortedness=False,
    ).filter((pl.col("n_ina") >= 1) & (pl.col("n_act") >= _MIN_PRIOR_ACTIVE_WEEKS))

    frames = []
    for wt in _SHARE_COLS:
        frames.append(
            joined.select(
                "season", "week", "team", "absent_player_id", "beneficiary_player_id",
                pl.lit(wt).alias("work_type"),
                (pl.col(f"sum_ina_{wt}") / pl.col("n_ina") - pl.col(f"sum_act_{wt}") / pl.col("n_act")).alias("expected_uplift"),
                pl.col("n_ina").cast(pl.UInt32).alias("n_inactive"),
            ).filter(pl.col("expected_uplift") >= _MIN_UPLIFT)
        )
    return pl.concat(frames, how="vertical_relaxed")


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
    """One row per ``(season, week, absent_player_id, beneficiary_player_id, work_type)``.

    Every input is knowable before kickoff of the week the row is for, and the same
    code path serves played and unplayed weeks (see the module docstring, D-0052):

    - **Trigger:** the absent player is designated Out/Doubtful on that week's injury
      report and has a genuine trailing role (``forward_absent_events``).
    - **Who and how much:** the pair's control estimate learned from weeks strictly
      before this one (``_asof_uplift``).
    - **Population:** every rostered teammate that week, whatever he went on to do.
    """
    lo, hi = _full_history_range(con)
    shares = _player_week_shares(con, lo, hi)

    absences = forward_absent_events(shares).select(["season", "week", "team", "gsis_id"]).rename(
        {"gsis_id": "absent_player_id"}
    )
    absences = absences.filter(pl.col("season").is_in(seasons))
    teammates = shares.select(["season", "week", "team", pl.col("gsis_id").alias("beneficiary_player_id")]).unique()
    candidates = absences.join(teammates, on=["season", "week", "team"], how="inner").filter(
        pl.col("absent_player_id") != pl.col("beneficiary_player_id")
    )

    history = _pair_history(shares, absences["absent_player_id"].unique())
    events = _asof_uplift(candidates, history).with_columns(
        (
            pl.lit(_CONFIDENCE_FLOOR)
            + (pl.lit(_CONFIDENCE_CEILING) - pl.lit(_CONFIDENCE_FLOOR)) * (1 - (1.0 / pl.col("n_inactive")))
        ).alias("confidence"),
        pl.lit("report").alias("absence_trigger"),
    ).drop("n_inactive")

    kickoffs = load_kickoffs(con, lo, hi)

    # observed_at: the absent player's own injury-report timestamp for that week (the
    # trigger IS that report, so this is when the row became knowable). Falls back to
    # kickoff-4d, same convention as availability.py, when the report row carries no
    # timestamp (every 2025-26 row — see A7 in AUDIT.md).
    status_q = f"""
        SELECT season, week, gsis_id AS absent_player_id, date_modified
        FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY season, week, gsis_id
                                           ORDER BY date_modified DESC NULLS LAST, report_status) rn
              FROM injuries WHERE season BETWEEN {lo} AND {hi}) WHERE rn = 1
    """
    status = con.sql(status_q).pl()

    # `team` comes from the absent player's own roster row in the week being predicted,
    # carried through from `forward_absent_events`; the beneficiary was joined on it, so
    # a pair can never route work across teams.
    rows = events.join(status, on=["season", "week", "absent_player_id"], how="left")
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
