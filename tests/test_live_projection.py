"""The row-skeleton guard (D-0039) — can this pipeline project a week not yet played?

Every other test in this repo scores history, and history cannot expose this class of
bug. A frame built directly on a post-game table (``snap_counts``, ``player_stats``,
``pbp``) has **no row at all** for an unplayed week, so every player silently drops out,
takes a null trailing value, and is scored as someone with no history. On history the row
is always present, so every backtest metric stays healthy while the tool is useless for
its actual purpose.

Measured when this was live: Justin Jefferson projected at **0.8 receiving yards** for
2026 week 3, with ``p_active`` at **0.10** across all 501 players. The player *ordering*
was correct throughout, which is what made it so easy to miss — the model knew exactly
who the good players were and priced every one of them at nearly zero.

A backtest catches a feature whose *values* depend on the outcome (D-0027). It cannot
catch one whose *rows* do. These tests are the standing replacement for that gap, and
they only mean anything while the warehouse contains a genuinely unplayed week — which
is true during a live season and is skipped, loudly, otherwise.
"""

from __future__ import annotations

import duckdb
import polars as pl
import pytest

from gridiron.ingest import warehouse as wh

# Features that are legitimately unknowable before kickoff and must NOT fail this guard.
# Weather comes from play-by-play and this project has no forecast source by design
# (Phase 1); we genuinely do not know Sunday's wind on Tuesday. `wind_is_missing`
# (D-0007) is the mandatory companion that carries that fact into the model — though see
# D-0041, which is a real open problem about what that flag *means* at inference.
LEGITIMATELY_UNKNOWABLE = {"wind", "temp"}

# Was 0.30, which let `is_indoor` go 0% -> 19% null on an unplayed week and pass
# (AUDIT.md A4). Anything legitimately unknowable is named above instead.
NULL_SPIKE_TOLERANCE = 0.05


@pytest.fixture(scope="module")
def con():
    connection = wh.open_warehouse()
    yield connection
    connection.close()


def _live_weeks(con: duckdb.DuckDBPyConnection) -> tuple[int, int, int]:
    """``(season, played_week, unplayed_week)`` for the live season.

    - **Live season:** the latest season with both a completed and an unplayed REG game.
      None (offseason) is the only reason to skip.
    - **unplayed_week:** the earliest week with any game not yet final.
    - **played_week:** the latest week strictly before it in which *every* game is
      final. The old helper took ``MAX(played week <= unplayed week)``, which is the
      unplayed week itself from Thursday night to Monday — the guard then compared a
      week with itself (AUDIT.md A4).
    """
    row = con.execute(
        """
        WITH g AS (SELECT season, week, result FROM schedules WHERE game_type = 'REG'),
        live AS (
            SELECT MAX(season) AS season FROM g
            WHERE season IN (SELECT season FROM g WHERE result IS NULL)
              AND season IN (SELECT season FROM g WHERE result IS NOT NULL)
        ),
        u AS (SELECT MIN(g.week) AS w FROM g, live WHERE g.season = live.season AND g.result IS NULL),
        full_weeks AS (
            SELECT g.week FROM g, live WHERE g.season = live.season
            GROUP BY g.week HAVING COUNT(*) = COUNT(g.result)
        )
        SELECT live.season, (SELECT MAX(f.week) FROM full_weeks f, u WHERE f.week < u.w), u.w
        FROM live, u
        """
    ).fetchone()
    if row is None or row[0] is None or row[1] is None:
        pytest.skip("offseason: no season with both completed and unplayed games")
    return int(row[0]), int(row[1]), int(row[2])


def _played_and_unplayed_week(con: duckdb.DuckDBPyConnection) -> tuple[int, int, int]:
    """As ``_live_weeks``, for tests that need feature rows on the unplayed week. Those
    skip when the week has none; ``test_features_exist_for_an_unplayed_week`` is the one
    that fails for it, so a missing skeleton is reported once, as a failure."""
    season, played, unplayed = _live_weeks(con)
    n = con.execute(
        "SELECT COUNT(*) FROM features WHERE season = ? AND week = ?", [season, unplayed]
    ).fetchone()[0]
    if not n:
        pytest.skip(f"no feature rows for {season} wk{unplayed} — see test_features_exist_for_an_unplayed_week")
    return season, played, unplayed


def test_features_exist_for_an_unplayed_week(con) -> None:
    """The table must have rows for the week we actually want to predict. Used to skip
    in exactly the case it exists to catch: a feature build that emits no rows for the
    upcoming week (mutation-tested by the audit: an inner JOIN to snap counts gave '4
    skipped', exit 0). It skips only when nflverse has not published that week's rosters
    yet — a data-availability fact, not a defect."""
    season, _, unplayed = _live_weeks(con)
    n_roster = con.execute(
        "SELECT COUNT(*) FROM rosters_weekly WHERE season = ? AND week = ? AND game_type = 'REG'",
        [season, unplayed],
    ).fetchone()[0]
    if not n_roster:
        pytest.skip(f"nflverse has not published rosters for {season} wk{unplayed} yet")
    n = con.execute(
        "SELECT COUNT(*) FROM features WHERE season = ? AND week = ?", [season, unplayed]
    ).fetchone()[0]
    assert n > 0, (
        f"rosters exist for {season} wk{unplayed} (unplayed) but features has no rows — "
        f"the D-0039 row-skeleton bug"
    )


def test_no_feature_null_spikes_on_an_unplayed_week(con) -> None:
    """The signature of the D-0039 bug: a feature that is populated for a played week
    and null for an unplayed one, for the same players."""
    season, played, unplayed = _played_and_unplayed_week(con)
    cols = [
        r[0]
        for r in con.execute(
            """SELECT column_name FROM information_schema.columns
               WHERE table_name = 'features'
                 AND data_type IN ('DOUBLE','FLOAT','INTEGER','BIGINT','BOOLEAN')"""
        ).fetchall()
        if r[0] not in {"season", "week"} and r[0] not in LEGITIMATELY_UNKNOWABLE
    ]
    offenders: list[str] = []
    for c in cols:
        a, b = con.execute(
            f"""
            WITH p AS (SELECT player_id, "{c}" AS v FROM features WHERE season=? AND week=?),
                 u AS (SELECT player_id, "{c}" AS v FROM features WHERE season=? AND week=?)
            SELECT AVG(CASE WHEN p.v IS NULL THEN 1.0 ELSE 0.0 END),
                   AVG(CASE WHEN u.v IS NULL THEN 1.0 ELSE 0.0 END)
            FROM p JOIN u USING (player_id)
            """,
            [season, played, season, unplayed],
        ).fetchone()
        if a is not None and b is not None and (b - a) > NULL_SPIKE_TOLERANCE:
            offenders.append(f"{c}: {a:.0%} null when played -> {b:.0%} when unplayed")
    assert not offenders, (
        f"features lose their values on an unplayed week ({season} wk{unplayed}) — this is "
        f"the D-0039 row-skeleton bug. Build the frame on the roster population or the "
        f"schedule and LEFT JOIN the post-game table onto it:\n  " + "\n  ".join(offenders)
    )


def test_p_active_is_not_collapsed_on_an_unplayed_week(con) -> None:
    """The symptom that surfaced D-0039, pinned directly.

    A null-rate check alone would not have caught it: the trailing frame produced a
    *value*, it was just the value assigned to a player with no history. The population
    median is the honest test — most rostered skill players in any given week are
    expected to play.
    """
    season, played, unplayed = _played_and_unplayed_week(con)
    med_played, med_unplayed = (
        con.execute(
            "SELECT median(p_active) FROM features WHERE season=? AND week=?", [season, w]
        ).fetchone()[0]
        for w in (played, unplayed)
    )
    assert med_unplayed is not None, "p_active is entirely null on the unplayed week"
    assert med_unplayed > 0.5, (
        f"median p_active collapsed to {med_unplayed:.3f} for {season} wk{unplayed} "
        f"(vs {med_played:.3f} for played wk{played}). Jefferson read 0.10 when this bug "
        f"was live — see D-0039."
    )
    assert abs(med_unplayed - med_played) < 0.25, (
        f"median p_active moved {med_played:.3f} -> {med_unplayed:.3f} between a played "
        f"and an unplayed week; the population barely changes, so the model should not."
    )


def test_projection_magnitudes_are_sane_on_an_unplayed_week(con) -> None:
    """End-to-end through the real Predictor: the top projected receiver in an unplayed
    week should look like an NFL receiver. When D-0039 was live this read 0.9 yards."""
    from gridiron.models.distribution import Predictor

    season, _, unplayed = _played_and_unplayed_week(con)
    df = pl.from_arrow(
        con.execute(
            "SELECT * FROM features WHERE season = ? AND week = ?", [season, unplayed]
        ).arrow()
    )
    if df.height == 0:
        pytest.skip("no feature rows for the unplayed week")
    try:
        predictor = Predictor.load()
    except FileNotFoundError:
        pytest.skip("no trained model artifacts on disk")

    top = float(predictor.predict_mean(df, "receiving_yards").max())
    assert top > 40.0, (
        f"top projected receiving yards for {season} wk{unplayed} is {top:.1f} — "
        f"implausibly low for a healthy starter; suspect D-0039 before anything else."
    )
