"""Family 4 — Availability, consumed from Phase 2's ``signals`` table.

Per the contract: ``p_active``, ``p_used_given_active``, ``report_status``, and
``beneficiary_carries``/``_targets``/``_rz`` (the "signal-adjusted projected share"
the Phase 3 brief calls out as a first-class feature, not an afterthought — this join
*is* that feature: a beneficiary row only exists, and only carries a nonzero uplift,
when ``signal-analyst`` recorded a teammate's absence that week).

## ``observed_at < kickoff`` — enforced in the join predicate, not by convention

Every ``signals`` row already carries ``observed_at < kickoff`` as a guarantee from
Phase 2 (``safe_observed_at``, asserted by ``tests/test_signals.py``'s leakage suite).
This module does not trust that guarantee by convention — it re-derives each player's
kickoff independently (same construction as ``signals/availability.py``'s
``load_kickoffs``) and puts ``observed_at < kickoff`` directly in the `ON` clause of
every join against ``signals``, so a signal row that somehow violated the rule would
be silently excluded from the feature (a non-match), not silently included. This is
the literal reading of the phase brief's "enforced in the join predicate, not by
convention" instruction, applied a second time at the point of consumption rather
than trusted from the point of production.

## Beneficiary aggregation

A player can be the recorded beneficiary of more than one absent teammate in the same
work type in the same week (rare, but structurally possible — e.g. both a team's
starting RB and its short-yardage back inactive the same week). Uplift is **summed**
across absent teammates per work type, not maxed, on the reasoning that if the
uplift signal is genuine, multiple absences compound the opportunity; a player with no
beneficiary signal for a work type gets ``0.0`` (no informative uplift), not null —
null would be indistinguishable from "not joined at all," which is never the intended
state for a first-class feature.
"""

from __future__ import annotations

import duckdb
import polars as pl

_POSITIONS = ("QB", "RB", "WR", "TE")

_SQL = """
WITH kickoffs AS (
    SELECT season, week, home_team AS team,
           CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
    FROM schedules WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
    UNION ALL
    SELECT season, week, away_team AS team,
           CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
    FROM schedules WHERE game_type = 'REG' AND season BETWEEN {lo} AND {hi}
),
population AS (
    SELECT DISTINCT season, week, team, gsis_id AS player_id
    FROM rosters_weekly
    WHERE position IN {positions} AND game_type = 'REG' AND status IN ('ACT', 'INA')
      AND season BETWEEN {lo} AND {hi}
),
pop_k AS (
    SELECT p.season, p.week, p.team, p.player_id, (k.kickoff AT TIME ZONE 'America/New_York') AS kickoff_utc
    FROM population p
    JOIN kickoffs k ON k.season = p.season AND k.week = p.week AND k.team = p.team
),
avail AS (
    SELECT season, week, player_id, p_active, report_status, observed_at
    FROM signals WHERE signal_type = 'availability' AND backtestable
),
usage AS (
    SELECT season, week, player_id, p_used, observed_at
    FROM signals WHERE signal_type = 'usage_given_active' AND backtestable
),
-- `AND backtestable` on every signal read: a live-only signal (role_change, or any
-- future one) can never enter a trained feature, enforced here rather than by which
-- signal types happen to be listed (AUDIT.md A11, D-0006).
ben AS (
    SELECT season, week, beneficiary_player_id AS player_id, work_type, expected_uplift, observed_at
    FROM signals WHERE signal_type = 'beneficiary' AND backtestable
),
ben_filtered AS (
    SELECT b.season, b.week, b.player_id, b.work_type, SUM(b.expected_uplift) AS uplift
    FROM ben b
    JOIN pop_k pk ON pk.season = b.season AND pk.week = b.week AND pk.player_id = b.player_id
    WHERE b.observed_at < pk.kickoff_utc
    GROUP BY 1, 2, 3, 4
)
SELECT
    pk.season, pk.week, pk.player_id,
    a.p_active, a.report_status,
    u.p_used AS p_used_given_active,
    COALESCE(bc.uplift, 0.0) AS beneficiary_carries,
    COALESCE(bt.uplift, 0.0) AS beneficiary_targets,
    COALESCE(br.uplift, 0.0) AS beneficiary_rz
FROM pop_k pk
LEFT JOIN avail a
    ON a.season = pk.season AND a.week = pk.week AND a.player_id = pk.player_id
    AND a.observed_at < pk.kickoff_utc
LEFT JOIN usage u
    ON u.season = pk.season AND u.week = pk.week AND u.player_id = pk.player_id
    AND u.observed_at < pk.kickoff_utc
LEFT JOIN ben_filtered bc
    ON bc.season = pk.season AND bc.week = pk.week AND bc.player_id = pk.player_id AND bc.work_type = 'carries'
LEFT JOIN ben_filtered bt
    ON bt.season = pk.season AND bt.week = pk.week AND bt.player_id = pk.player_id AND bt.work_type = 'targets'
LEFT JOIN ben_filtered br
    ON br.season = pk.season AND br.week = pk.week AND br.player_id = pk.player_id AND br.work_type = 'redzone'
"""


def build_availability(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """One row per ``(season, week, player_id)`` in ``[lo, hi]``. Requires the
    ``signals`` warehouse view to already be registered (Phase 2's output) — raises a
    plain ``duckdb`` binder error otherwise, which is the correct failure mode: a
    features build with no availability signal is not a features build, it is a
    silently degraded one."""
    sql = _SQL.format(positions=_POSITIONS, lo=lo, hi=hi)
    return con.sql(sql).pl()
