"""Family 3 — Environment (weighted low, per ``projection-methodology``).

## Implied team total — derived properly, not approximated

``schedules.spread_line`` sign convention was verified empirically against this
warehouse (not assumed — this project's own standing rule), by comparing games where
the home team was a well-known lopsided favorite/underdog against the sign of
``spread_line``: **positive ``spread_line`` means the home team is favored by that
many points; negative means the home team is the underdog.** From there:

    home_implied_total = total_line / 2 + spread_line / 2
    away_implied_total = total_line / 2 - spread_line / 2

Both `spread_line` and `total_line` are 0.0% null 2016-2025 (Phase 0, confirmed here
unchanged), so `implied_team_total` is complete wherever `schedules` has a row for the
game, which is every game in this warehouse.

**Assumption, not specified by the contract:** the emitted ``spread_line`` column is
re-signed to each row's own team perspective (positive = *this* row's team is
favored), not left as the raw home-team-referenced value from ``schedules``. The
contract's table only says "posted game spread" without specifying whose perspective;
team-relative sign is what ``implied_team_total`` already assumes internally and is
the more directly usable form for a player-week feature, since the model should not
have to know whether the player's team was home or away to interpret the sign.
``total_line`` is unaffected — a game total is the same for both teams.

## As-of-kickoff rule for Vegas lines

`load_schedules` carries one static line per game — the closing line, since that is
what nflverse's historical archive stores. That is legal under the as-of-kickoff rule
for a **historical/backtest** row: the closing line is, by definition, the last line
posted before kickoff (the market stops moving once the game starts), so a historical
`spread_line`/`total_line` value is always genuinely available before that game's
kickoff. PROJECT.md's "use the last quote before kickoff, not a closing line pulled
after" caveat is a live-ingestion-process rule (don't fetch this week's number a day
late), not a rule this table can violate historically.

## Wind — never imputed (D-0007), and not a model input (D-0054)

``wind``, ``temp`` and ``wind_is_missing`` stay in the features table (contract), but the
stage-two models no longer train on them (``models/dataset.py``). Weather comes from
play-by-play, so for every upcoming game all three are missing, while in training
"missing" overwhelmingly meant "dome" — the same feature meant different things at fit
and serve (D-0041). ``is_indoor`` (from ``schedules.roof``, known ahead) carries the
honest part of that signal.

``wind_is_missing = (wind IS NULL)``, unconditionally — including domes/closed roofs,
where `wind` is structurally null (not a genuine gap). This is deliberate: `is_indoor`
already carries the "this game had no wind by construction" information, so the model
can learn `is_indoor=True` and `wind_is_missing=True` together mean "uninformative by
construction," while `is_indoor=False` and `wind_is_missing=True` means the genuine,
season-dependent outdoor gap D-0007 exists to flag (46.0% of outdoor games in 2022,
20.6% in 2023). Collapsing the two into a "genuine gap only" indicator would require
inferring intent from `roof`, which the model can already do itself from the `roof`
column directly — simpler to let it.

## Opponent positional rank — trailing, real games only, near-meaningless before ~wk6

``opp_pos_rank_L4``: for the player's own position, rank (1 = stingiest, i.e. fewest
fantasy points allowed to that position; higher = more generous matchup) of the
week's *opponent* defense, computed from a trailing L4 average of points allowed to
that position **using only games that defense has already played** (a `ROWS BETWEEN
4 PRECEDING AND 1 PRECEDING` window over the defense's own chronological game order,
identical construction to `opportunity.py`'s leakage-safe windows). Per the
methodology skill, this is real signal but noisy, especially early season on a thin
sample (a defense's week-4 "trailing L4" rank is built from only 3 games) — Phase 4 is
expected to weight it low, this module only builds it honestly.

Built as **two separate queries, joined by ``build.py``** rather than one fanned-out
query: ``build_environment_team`` is grain ``(season, week, team)`` (game/Vegas/
weather context, identical for every position on that team that week);
``build_opp_pos_rank`` is grain ``(season, week, defteam, position)``. Keeping them
separate avoids a spurious null-position row wherever a defense's opponent that week
happened to generate zero recorded plays at one of the four positions (rare, but
verified present — 38 of 2022 rows in a single-season fan-out prototype) — the
team-level columns must never depend on that edge case's presence or absence.
"""

from __future__ import annotations

import duckdb
import polars as pl

_POSITIONS = ("QB", "RB", "WR", "TE")

_TEAM_SQL = """
-- A retractable-roof stadium's roof state is only recorded once the game is played, so
-- an upcoming game there had roof = NULL and is_indoor = NULL (19% of week-5 rows),
-- a state training never saw (AUDIT.md A8). Such a game takes the stadium's most common
-- recorded state. A game with its own recorded roof always keeps it.
WITH stadium_roof AS (
    SELECT stadium_id, mode(roof) AS modal_roof
    FROM schedules WHERE roof IS NOT NULL
    GROUP BY stadium_id
),
sched AS (
    SELECT s.*, COALESCE(s.roof, sr.modal_roof) AS roof_filled
    FROM schedules s LEFT JOIN stadium_roof sr USING (stadium_id)
    WHERE s.game_type = 'REG' AND s.season BETWEEN {lo} AND {hi}
),
team_game AS (
    SELECT season, week, home_team AS team, away_team AS opponent_team,
           spread_line, total_line, wind, temp, roof_filled AS roof
    FROM sched
    UNION ALL
    SELECT season, week, away_team AS team, home_team AS opponent_team,
           -spread_line AS spread_line, total_line, wind, temp, roof_filled AS roof
    FROM sched
)
SELECT
    season, week, team, opponent_team,
    spread_line, total_line,
    (total_line / 2.0 + spread_line / 2.0) AS implied_team_total,
    wind, (wind IS NULL) AS wind_is_missing,
    roof, (roof IN ('dome', 'closed')) AS is_indoor,
    temp
FROM team_game
"""

_OPP_RANK_SQL = """
WITH played AS (
    SELECT position, opponent_team AS defteam, season, week,
           SUM(COALESCE(fantasy_points_ppr, 0.0)) AS pts_allowed
    FROM player_stats
    WHERE season_type = 'REG' AND position IN {positions} AND season BETWEEN {lo} AND {hi}
    GROUP BY 1, 2, 3, 4
),
-- D-0039: the row skeleton is the SCHEDULE, not player_stats. Built on player_stats
-- alone, a defense has a row only for a week that has already been played, so the
-- upcoming week has no row for the trailing window to attach to and every player in
-- it gets a null opponent rank. The schedule is known months ahead; the points allowed
-- are not, and that is exactly the split. Bye weeks correctly produce no row at all,
-- since a team with no game has no schedule row either.
sched AS (
    SELECT season, week, home_team AS defteam FROM schedules
    WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
    UNION ALL
    SELECT season, week, away_team AS defteam FROM schedules
    WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
),
positions(position) AS (VALUES {positions_values}),
skeleton AS (
    SELECT s.season, s.week, s.defteam, p.position
    FROM sched s CROSS JOIN positions p
),
pts_allowed AS (
    SELECT k.position, k.defteam, k.season, k.week, pl.pts_allowed
    FROM skeleton k
    LEFT JOIN played pl
      ON pl.season = k.season AND pl.week = k.week
     AND pl.defteam = k.defteam AND pl.position = k.position
),
pts_allowed_trailing AS (
    -- AVG ignores NULLs, so the unplayed week's own missing value never pollutes the
    -- trailing mean; the window still reads the 4 weeks strictly before it.
    SELECT *,
        AVG(pts_allowed) OVER (
            PARTITION BY defteam, position ORDER BY (season * 100 + week)
            ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
        ) AS pts_allowed_L4
    FROM pts_allowed
)
SELECT
    position, defteam, season, week,
    CASE WHEN pts_allowed_L4 IS NULL THEN NULL
         ELSE RANK() OVER (PARTITION BY season, week, position ORDER BY pts_allowed_L4 ASC)
    END AS opp_pos_rank_L4
FROM pts_allowed_trailing
"""


def build_environment_team(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per ``(season, week, team)`` in ``[lo, hi]``: Vegas lines, implied
    team total, and weather. Join target for every player on that team that week."""
    sql = _TEAM_SQL.format(lo=lo, hi=hi)
    return con.sql(sql).pl()


def build_opp_pos_rank(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per ``(season, week, defteam, position)`` in ``[lo, hi]``:
    ``opp_pos_rank_L4``. Join target on ``(season, week, opponent_team, position)`` —
    a player's own position, against the defense he faces that week."""
    sql = _OPP_RANK_SQL.format(
        positions=_POSITIONS,
        positions_values=", ".join(f"('{p}')" for p in _POSITIONS),
        lo=lo,
        hi=hi,
    )
    return con.sql(sql).pl()
