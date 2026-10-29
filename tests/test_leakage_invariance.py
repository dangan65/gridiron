"""Production-code leakage pins (AUDIT.md H7).

The older leakage tests checked re-implementations: a hand-written SQL window, a
hand-written shift. The audit mutated the *production* code — trailing windows widened
to include the current row, ``.shift(1)`` removed, the beneficiary trigger reading the
same game — and those tests kept passing (23 passed / 27 passed).

These tests run the real builders twice: once on the real warehouse, once with one
week's **post-game** tables poisoned (box score, snap counts, play-by-play). Anything
computed for that week must be identical across the two runs, because nothing that
happened in a game is knowable before its kickoff. The following week must differ, or
the poison did nothing and the test proves nothing.
"""

from __future__ import annotations

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gridiron.features import build as feat_build
from gridiron.ingest import warehouse as wh
from gridiron.signals import availability as av
from gridiron.signals import beneficiary as be
from gridiron.signals import usage as us

SEASON, WEEK = 2019, 10
_KEY = ["season", "week"]

_PS_POISON = {
    "targets": "targets + 17",
    "carries": "carries + 23",
    "receptions": "receptions + 9",
    "receiving_yards": "receiving_yards + 211",
    "rushing_yards": "rushing_yards + 187",
    "target_share": "0.97",
    "air_yards_share": "0.93",
    "wopr": "1.7",
    "receiving_air_yards": "receiving_air_yards + 300",
    "receiving_yards_after_catch": "receiving_yards_after_catch + 90",
    "racr": "4.2",
    "fantasy_points_ppr": "fantasy_points_ppr + 55",
}


def _poisoned(sql: str, replacements: dict[str, str]) -> str:
    cols = ", ".join(
        f"CASE WHEN season = {SEASON} AND week = {WEEK} THEN {expr} ELSE {col} END AS {col}"
        for col, expr in replacements.items()
    )
    return f"SELECT * REPLACE ({cols}) FROM ({sql})"


def _connection(poison: bool) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    defs = wh.build_view_defs()
    for name, sql in defs.items():
        if poison and name == "player_stats":
            sql = _poisoned(sql, _PS_POISON)
        elif poison and name == "snap_counts":
            sql = _poisoned(sql, {"offense_pct": "1.0 - COALESCE(offense_pct, 0)", "offense_snaps": "offense_snaps + 70"})
        elif poison and name == "pbp":
            # Remove half of that week's plays: changes red-zone counts, aDOT, everything.
            sql = f"SELECT * FROM ({sql}) WHERE NOT (season = {SEASON} AND week = {WEEK} AND play_id % 2 = 0)"
        con.execute(f"CREATE VIEW {name} AS {sql}")
    return con


@pytest.fixture(scope="module")
def cons():
    clean, dirty = _connection(False), _connection(True)
    yield clean, dirty
    clean.close()
    dirty.close()


def _week(df: pl.DataFrame, week: int, sort: list[str]) -> pl.DataFrame:
    return df.filter((pl.col("season") == SEASON) & (pl.col("week") == week)).sort(sort)


def _assert_invariant_then_moves(clean: pl.DataFrame, dirty: pl.DataFrame, sort: list[str], what: str) -> None:
    a, b = _week(clean, WEEK, sort), _week(dirty, WEEK, sort)
    assert a.height > 0, f"{what}: no rows for the poisoned week — the test would be vacuous"
    assert_frame_equal(a, b, check_exact=False, rel_tol=1e-9, abs_tol=1e-12)
    later_a, later_b = _week(clean, WEEK + 1, sort), _week(dirty, WEEK + 1, sort)
    assert not later_a.equals(later_b), f"{what}: the poison never reached week {WEEK + 1}; test proves nothing"


def test_features_for_a_week_ignore_that_weeks_box_score(cons) -> None:
    clean, dirty = cons
    a = feat_build.build_features_table(clean, SEASON - 1, SEASON)
    b = feat_build.build_features_table(dirty, SEASON - 1, SEASON)
    _assert_invariant_then_moves(a, b, ["player_id"], "features")


def test_usage_trailing_shares_ignore_the_current_week(cons) -> None:
    clean, dirty = cons
    a = us.load_trailing_usage_shares(clean, SEASON - 1, SEASON)
    b = us.load_trailing_usage_shares(dirty, SEASON - 1, SEASON)
    _assert_invariant_then_moves(a, b, ["gsis_id"], "usage trailing shares")


def test_availability_trailing_snap_share_ignores_the_current_week(cons) -> None:
    clean, dirty = cons
    a = av.load_trailing_snap_share(clean, SEASON - 1, SEASON)
    b = av.load_trailing_snap_share(dirty, SEASON - 1, SEASON)
    _assert_invariant_then_moves(a, b, ["gsis_id"], "trailing snap share")


def test_beneficiary_rows_ignore_the_current_week(cons) -> None:
    """A1, pinned on production code: the old trigger kept a row only if the
    beneficiary's share rose in the week itself, so poisoning that week's box score
    changed which rows existed."""
    clean, dirty = cons
    cols = ["season", "week", "absent_player_id", "player_id", "work_type", "expected_uplift", "confidence"]
    a = be.build_beneficiary_rows(clean, [SEASON]).select(cols)
    b = be.build_beneficiary_rows(dirty, [SEASON]).select(cols)
    sort = ["absent_player_id", "player_id", "work_type"]
    wa, wb = _week(a, WEEK, sort), _week(b, WEEK, sort)
    assert_frame_equal(wa, wb, check_exact=False, rel_tol=1e-9, abs_tol=1e-12)
    # Later weeks of 2019 learn from week 10, so somewhere after it the table must move.
    later_a = a.filter(pl.col("week") > WEEK).sort(["week", *sort])
    later_b = b.filter(pl.col("week") > WEEK).sort(["week", *sort])
    assert not later_a.equals(later_b), "poisoning week 10 changed nothing after it; test proves nothing"
