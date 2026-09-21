"""Family 1 (Opportunity) and Family 2 (Efficiency) — one query, one base table.

Both families are trailing-window transforms of the same per-``(season, week,
gsis_id)`` timeline, so they are built together here rather than in separate
modules that would each have to reconstruct the same population/team-totals/
red-zone joins.

## Leakage safety — how it is proven, not just claimed

Every trailing feature is a DuckDB window aggregate of the form::

    AVG(col) OVER (PARTITION BY gsis_id ORDER BY game_order
                    ROWS BETWEEN <n> PRECEDING AND 1 PRECEDING)

``ROWS BETWEEN ... AND 1 PRECEDING`` excludes the current row *by construction* — the
frame never contains the row being computed, so there is no shift-by-one arithmetic
that can be gotten backwards (the single most common leakage bug per the phase brief).
This is asserted directly in ``tests/test_features.py`` with a synthetic timeline
where week N's own value is a sentinel that must never appear in week N's own
trailing feature.

Three window shapes are used:

- ``w_l1`` — exactly the immediately preceding game (``1 PRECEDING AND 1 PRECEDING``).
- ``w_l3`` — the trailing up-to-3 games (``3 PRECEDING AND 1 PRECEDING``), spanning
  season boundaries, matching the precedent set by ``signals/availability.py`` and
  ``signals/beneficiary.py`` (both compute trailing L3 across the season boundary,
  not reset at it).
- ``w_std`` — season-to-date, **reset every season**
  (``PARTITION BY gsis_id, season ... UNBOUNDED PRECEDING AND 1 PRECEDING``). This is
  the literal reading of the contract's "season-to-date baseline" language for the
  Family 2 deviation features, and matches the "_std" suffix already established for
  Family 1's own season-to-date columns.

## Zero-fill vs. null-preserve — the other leakage-adjacent correctness bug

A player who is on the roster (``rosters_weekly`` ACT/INA) for a real game week but
records no stat (inactive, healthy scratch, zero involvement) produces **no row** in
``player_stats`` or ``snap_counts`` — confirmed structurally in
``contracts/observed_schemas.md`` and already handled once, for the beneficiary
signal, in ``signals/beneficiary.py``'s module docstring. Two different fixes are
needed for two different feature shapes:

- **Share-type numerators** (``offense_pct``, ``target_share``, ``air_yards_share``,
  ``wopr``, carries/targets/red-zone-touch counts) are **zero-filled**: a rostered,
  real-game-week player who wasn't used genuinely had 0% share that week, and a
  trailing average that silently skipped that week (by leaving it null) would
  overstate his role.
- **Ratio-type per-game values** (``ypc``, ``ypt``, ``yac_per_rec``, ``catch_rate``,
  ``adot``, ``td_per_rz``) are **left null** when their denominator is 0 (0 carries,
  0 targets, 0 red-zone touches): the rate is genuinely undefined that week, not 0,
  and SQL's ``AVG`` ignores nulls in a window automatically — the correct behavior
  here, verified directly against the warehouse before this module was written
  (a player's trailing YPC baseline over weeks 13-14, both zero-carry, was unaffected
  when compared to the same computation with those weeks excluded entirely).

Bye weeks need no special handling: ``rosters_weekly`` has **zero rows** for a team on
its bye (verified directly: KC's 2019 week-12 bye returns 0 rosters_weekly rows), so
the population never contains a bye-week row to zero-fill or null-preserve in the
first place.
"""

from __future__ import annotations

import duckdb
import polars as pl

_POSITIONS = ("QB", "RB", "WR", "TE")

_SQL = """
WITH population AS (
    SELECT DISTINCT season, week, team, gsis_id, position
    FROM rosters_weekly
    WHERE position IN {positions}
      AND game_type = 'REG'
      AND status IN ('ACT', 'INA')
      AND season BETWEEN {lo} AND {hi}
),
xwalk AS (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL),
team_opponent AS (
    -- opponent derived from schedules, independent of player_stats presence, so an
    -- inactive player (no player_stats row) still carries his team's real opponent.
    SELECT season, week, home_team AS team, away_team AS opponent_team
    FROM schedules WHERE season BETWEEN {lo} AND {hi}
    UNION ALL
    SELECT season, week, away_team AS team, home_team AS opponent_team
    FROM schedules WHERE season BETWEEN {lo} AND {hi}
),
snaps AS (
    SELECT x.gsis_id, s.season, s.week, s.offense_pct
    FROM snap_counts s
    JOIN xwalk x ON x.pfr_id = s.pfr_player_id
    WHERE s.season BETWEEN {lo} AND {hi}
),
ps AS (
    SELECT player_id AS gsis_id, season, week, team, opponent_team,
           COALESCE(carries, 0) AS carries,
           COALESCE(rushing_yards, 0) AS rushing_yards,
           COALESCE(targets, 0) AS targets,
           COALESCE(receptions, 0) AS receptions,
           COALESCE(receiving_yards, 0) AS receiving_yards,
           COALESCE(receiving_air_yards, 0) AS receiving_air_yards,
           COALESCE(receiving_yards_after_catch, 0) AS receiving_yards_after_catch,
           target_share, air_yards_share, wopr, racr
    FROM player_stats
    WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
),
team_totals AS (
    SELECT season, week, team,
           SUM(COALESCE(carries, 0)) AS team_carries
    FROM player_stats
    WHERE season_type = 'REG' AND season BETWEEN {lo} AND {hi}
    GROUP BY season, week, team
),
rz_player AS (
    SELECT season, week, posteam AS team, rusher_player_id AS gsis_id,
           SUM(CASE WHEN yardline_100 <= 20 THEN 1 ELSE 0 END) AS rz20_touches,
           SUM(CASE WHEN yardline_100 <= 10 THEN 1 ELSE 0 END) AS rz10_touches,
           SUM(CASE WHEN yardline_100 <= 20 AND touchdown = 1 THEN 1 ELSE 0 END) AS rz20_tds
    FROM pbp
    WHERE rush_attempt = 1 AND rusher_player_id IS NOT NULL AND season BETWEEN {lo} AND {hi}
    GROUP BY 1, 2, 3, 4
    UNION ALL
    SELECT season, week, posteam AS team, receiver_player_id AS gsis_id,
           SUM(CASE WHEN yardline_100 <= 20 THEN 1 ELSE 0 END),
           SUM(CASE WHEN yardline_100 <= 10 THEN 1 ELSE 0 END),
           SUM(CASE WHEN yardline_100 <= 20 AND touchdown = 1 THEN 1 ELSE 0 END)
    FROM pbp
    WHERE pass_attempt = 1 AND receiver_player_id IS NOT NULL AND season BETWEEN {lo} AND {hi}
    GROUP BY 1, 2, 3, 4
),
rz_agg AS (
    SELECT season, week, team, gsis_id,
           SUM(rz20_touches) AS rz20_touches,
           SUM(rz10_touches) AS rz10_touches,
           SUM(rz20_tds) AS rz20_tds
    FROM rz_player
    GROUP BY 1, 2, 3, 4
),
rz_team AS (
    SELECT season, week, team, SUM(rz20_touches) AS team_rz20_touches
    FROM rz_agg
    GROUP BY 1, 2, 3
),
base AS (
    SELECT
        p.season, p.week, p.team, p.gsis_id, p.position,
        (p.season * 100 + p.week) AS game_order,
        tw.opponent_team AS opponent_team,
        -- share-type numerators: zero-filled (see module docstring)
        COALESCE(sn.offense_pct, 0.0) AS offense_pct,
        COALESCE(ps.target_share, 0.0) AS target_share,
        COALESCE(ps.air_yards_share, 0.0) AS air_yards_share,
        COALESCE(ps.wopr, 0.0) AS wopr,
        CASE WHEN COALESCE(tt.team_carries, 0) > 0
             THEN COALESCE(ps.carries, 0) / tt.team_carries ELSE 0.0 END AS carry_share,
        CASE WHEN COALESCE(rzt.team_rz20_touches, 0) > 0
             THEN COALESCE(rz.rz20_touches, 0) / rzt.team_rz20_touches ELSE 0.0 END AS rz20_share,
        COALESCE(rz.rz20_touches, 0) AS rz20_touches,
        COALESCE(rz.rz10_touches, 0) AS rz10_touches,
        -- ratio-type per-game values: null-preserved on a zero denominator
        CASE WHEN COALESCE(ps.carries, 0) > 0 THEN ps.rushing_yards * 1.0 / ps.carries ELSE NULL END AS ypc_game,
        CASE WHEN COALESCE(ps.targets, 0) > 0 THEN ps.receiving_yards * 1.0 / ps.targets ELSE NULL END AS ypt_game,
        CASE WHEN COALESCE(ps.receptions, 0) > 0
             THEN ps.receiving_yards_after_catch * 1.0 / ps.receptions ELSE NULL END AS yac_per_rec_game,
        CASE WHEN COALESCE(ps.targets, 0) > 0 THEN ps.receptions * 1.0 / ps.targets ELSE NULL END AS catch_rate_game,
        CASE WHEN COALESCE(ps.targets, 0) > 0
             THEN ps.receiving_air_yards * 1.0 / ps.targets ELSE NULL END AS adot_game,
        CASE WHEN COALESCE(rz.rz20_touches, 0) > 0
             THEN rz.rz20_tds * 1.0 / rz.rz20_touches ELSE NULL END AS td_per_rz_game,
        ps.racr AS racr_game
    FROM population p
    LEFT JOIN team_opponent tw ON tw.season = p.season AND tw.week = p.week AND tw.team = p.team
    LEFT JOIN snaps sn ON sn.gsis_id = p.gsis_id AND sn.season = p.season AND sn.week = p.week
    LEFT JOIN ps ON ps.gsis_id = p.gsis_id AND ps.season = p.season AND ps.week = p.week
    LEFT JOIN team_totals tt ON tt.season = p.season AND tt.week = p.week AND tt.team = p.team
    LEFT JOIN rz_agg rz ON rz.gsis_id = p.gsis_id AND rz.season = p.season AND rz.week = p.week AND rz.team = p.team
    LEFT JOIN rz_team rzt ON rzt.season = p.season AND rzt.week = p.week AND rzt.team = p.team
)
SELECT
    season, week, team, gsis_id AS player_id, position, opponent_team,
    snap_share_L1, snap_share_L3, snap_share_std, (snap_share_L1 - snap_share_L3) AS snap_share_d3,
    target_share_L1, target_share_L3, target_share_std, (target_share_L1 - target_share_L3) AS target_share_d3,
    air_yards_share_L1, air_yards_share_L3, (air_yards_share_L1 - air_yards_share_L3) AS air_yards_share_d3,
    wopr_L3,
    carry_share_L1, carry_share_L3, carry_share_std, (carry_share_L1 - carry_share_L3) AS carry_share_d3,
    adot_L3,
    rz20_touches_L3, rz10_touches_L3, rz20_share_L3,
    (ypc_L3 - ypc_std) AS ypc_L3_dev,
    (ypt_L3 - ypt_std) AS ypt_L3_dev,
    (yac_per_rec_L3 - yac_per_rec_std) AS yac_per_rec_L3_dev,
    (catch_rate_L3 - catch_rate_std) AS catch_rate_L3_dev,
    racr_L3,
    (td_per_rz_L3 - td_per_rz_std) AS td_per_rz_touch_L3_dev
FROM (
    SELECT *,
        AVG(offense_pct) OVER w_l1 AS snap_share_L1,
        AVG(offense_pct) OVER w_l3 AS snap_share_L3,
        AVG(offense_pct) OVER w_std AS snap_share_std,
        AVG(target_share) OVER w_l1 AS target_share_L1,
        AVG(target_share) OVER w_l3 AS target_share_L3,
        AVG(target_share) OVER w_std AS target_share_std,
        AVG(air_yards_share) OVER w_l1 AS air_yards_share_L1,
        AVG(air_yards_share) OVER w_l3 AS air_yards_share_L3,
        AVG(wopr) OVER w_l3 AS wopr_L3,
        AVG(carry_share) OVER w_l1 AS carry_share_L1,
        AVG(carry_share) OVER w_l3 AS carry_share_L3,
        AVG(carry_share) OVER w_std AS carry_share_std,
        AVG(adot_game) OVER w_l3 AS adot_L3,
        AVG(rz20_touches) OVER w_l3 AS rz20_touches_L3,
        AVG(rz10_touches) OVER w_l3 AS rz10_touches_L3,
        AVG(rz20_share) OVER w_l3 AS rz20_share_L3,
        AVG(ypc_game) OVER w_l3 AS ypc_L3,
        AVG(ypc_game) OVER w_std AS ypc_std,
        AVG(ypt_game) OVER w_l3 AS ypt_L3,
        AVG(ypt_game) OVER w_std AS ypt_std,
        AVG(yac_per_rec_game) OVER w_l3 AS yac_per_rec_L3,
        AVG(yac_per_rec_game) OVER w_std AS yac_per_rec_std,
        AVG(catch_rate_game) OVER w_l3 AS catch_rate_L3,
        AVG(catch_rate_game) OVER w_std AS catch_rate_std,
        AVG(racr_game) OVER w_l3 AS racr_L3,
        AVG(td_per_rz_game) OVER w_l3 AS td_per_rz_L3,
        AVG(td_per_rz_game) OVER w_std AS td_per_rz_std
    FROM base
    WINDOW
        w_l1 AS (PARTITION BY gsis_id ORDER BY game_order ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING),
        w_l3 AS (PARTITION BY gsis_id ORDER BY game_order ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
        w_std AS (PARTITION BY gsis_id, season ORDER BY game_order ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
) windowed
"""


def build_opportunity_efficiency(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per ``(season, week, player_id)`` in ``[lo, hi]``, every Family-1 and
    Family-2 column, all leakage-safe by the ``ROWS BETWEEN ... AND 1 PRECEDING``
    construction documented in the module docstring. Caller (``build.py``) filters to
    the seasons actually being written; the full ``[lo, hi]`` range is always used to
    fit the trailing windows so an early requested season's week-1 trailing values are
    computed from real prior data when it exists, matching the walk-forward precedent
    set by ``signals/*.py``."""
    sql = _SQL.format(positions=_POSITIONS, lo=lo, hi=hi)
    return con.sql(sql).pl()
