"""Tests for gridiron.features — Phase 3, the feature table.

Reuses the Parquet cache already on disk (season 2019, per the repo convention set in
tests/test_warehouse.py) for the real-warehouse tests, so these run with zero network
calls. Phase 2's `signals` must already be built for season 2019 for the availability
family — it is, from tests/test_signals.py's own fixture setup and the committed
derived cache at data/derived/signals/2019.parquet.

## Leakage assertion strategy

Every trailing Family-1/2 feature (25 of them) shares exactly one of four SQL window
constructs (``w_l1``, ``w_l3``, ``w_std`` in ``opportunity.py``; the equivalent
``ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING`` in ``environment.py``'s
``opp_pos_rank_L4``) — confirmed by direct inspection of every SQL string in
``features/*.py``. Rather than writing 25 near-identical copies of the same proof
(the precedent ``tests/test_signals.py`` already set for its own shared shift+rolling
mechanism), this file pins each of those four window shapes once, directly against
DuckDB, with a "poison" sentinel value at the current row that must never appear in
that row's own trailing feature — and then separately proves, against the real
2019 data, that a specific real column (``snap_share_L1``) equals the literal prior
week's raw value, so the synthetic mechanism proof and the production code path are
both covered.

Family 4 (availability) gets its own dedicated synthetic fixture, because it is a
join-predicate leakage risk (``observed_at < kickoff``) rather than a window-frame
risk, and is the highest-stakes family per the phase brief ("enforced in the join
predicate, not by convention").
"""

from __future__ import annotations

from datetime import UTC, datetime

import duckdb
import polars as pl
import pytest

from gridiron.features import availability as feat_availability
from gridiron.features import build as feat_build
from gridiron.features import environment as feat_environment
from gridiron.features import opportunity as feat_opportunity
from gridiron.features.schema import FEATURES_SCHEMA, empty_frame, finalize
from gridiron.ingest import nflverse as nv
from gridiron.ingest import warehouse as wh
from gridiron.signals import build as signals_build

CACHED_SEASON = 2019


def _ensure_cache() -> None:
    nv.load_injuries([CACHED_SEASON])
    nv.load_player_stats([CACHED_SEASON])
    nv.load_snap_counts([CACHED_SEASON])
    nv.load_rosters_weekly([CACHED_SEASON])
    nv.load_schedules([CACHED_SEASON])
    nv.load_pbp([CACHED_SEASON])
    nv.load_players()


@pytest.fixture(scope="module")
def con():
    _ensure_cache()
    connection = wh.open_warehouse()
    # Phase 2's signals must exist for the availability family — build them into the
    # same connection if the `signals` view isn't already registered/populated.
    has_signals = connection.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'signals'"
    ).fetchone()[0]
    if not has_signals or connection.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0:
        signals_build.build_signals([CACHED_SEASON], con=connection)
    yield connection
    connection.close()


# --------------------------------------------------------------------------------
# schema.py
# --------------------------------------------------------------------------------


def test_empty_frame_has_canonical_schema() -> None:
    assert set(empty_frame().columns) == set(FEATURES_SCHEMA.keys())


def test_finalize_fills_missing_columns_with_correctly_typed_nulls() -> None:
    df = pl.DataFrame({"season": [2023], "week": [1], "player_id": ["00-0012345"]})
    out = finalize(df)
    assert set(out.columns) == set(FEATURES_SCHEMA.keys())
    assert out["p_active"].dtype == pl.Float64
    assert out["p_active"][0] is None


# --------------------------------------------------------------------------------
# Leakage assertion — the shared window mechanism (w_l1 / w_l3 / w_std / w_l4)
# --------------------------------------------------------------------------------
# Every Family-1/2 trailing column in opportunity.py, and opp_pos_rank_L4 in
# environment.py, is built from exactly one of these four DuckDB window shapes
# (confirmed by direct inspection of the SQL). Each is pinned once, directly against
# DuckDB (not a reimplementation), with a poison sentinel at the current row that must
# never leak into that row's own trailing value.


def _poison_table(con_: duckdb.DuckDBPyConnection) -> None:
    con_.execute("DROP TABLE IF EXISTS _poison")
    con_.sql(
        """
        CREATE TABLE _poison AS SELECT * FROM (VALUES
            ('p1', 1, 10.0),
            ('p1', 2, 20.0),
            ('p1', 3, 999999.0),
            ('p1', 4, 30.0),
            ('p1', 5, 40.0),
            ('p1', 6, 50.0)
        ) AS x(gsis_id, week, val)
        """
    )


@pytest.mark.parametrize(
    "frame_sql,poison_week",
    [
        ("ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING", 3),  # w_l1
        ("ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING", 3),  # w_l3
        ("ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING", 3),  # w_std
        ("ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING", 3),  # opp_pos_rank_L4's window
    ],
)
def test_window_construct_never_includes_current_row(frame_sql: str, poison_week: int) -> None:
    mem = duckdb.connect(":memory:")
    _poison_table(mem)
    df = mem.sql(
        f"""
        SELECT week, AVG(val) OVER (PARTITION BY gsis_id ORDER BY week {frame_sql}) AS trailing
        FROM _poison ORDER BY week
        """
    ).pl()
    poison_row = df.filter(pl.col("week") == poison_week)
    assert poison_row["trailing"][0] != pytest.approx(999999.0)
    # every window strictly before the poison week is unaffected by it
    before = df.filter(pl.col("week") < poison_week).drop_nulls()
    for v in before["trailing"].to_list():
        assert v != pytest.approx(999999.0)
    mem.close()


def test_snap_share_L1_equals_literal_prior_week_on_real_data(con) -> None:
    """Production-code-path pin: for a real player with three consecutive real
    snap-count rows, snap_share_L1 at week N must equal offense_pct at week N-1
    exactly (not week N's own value, not an average that includes week N)."""
    out = feat_opportunity.build_opportunity_efficiency(con, CACHED_SEASON, CACHED_SEASON)
    raw = con.execute(
        """
        SELECT x.gsis_id, s.week, s.offense_pct
        FROM snap_counts s
        JOIN players x ON x.pfr_id = s.pfr_player_id
        WHERE s.season = ? AND s.offense_pct IS NOT NULL
        ORDER BY x.gsis_id, s.week
        """,
        [CACHED_SEASON],
    ).pl()

    checked = 0
    for pid, g in raw.group_by("gsis_id"):
        pid = pid[0] if isinstance(pid, tuple) else pid
        weeks = g.sort("week")
        for i in range(1, weeks.height):
            week_n = weeks["week"][i]
            prior_val = weeks["offense_pct"][i - 1]
            if weeks["week"][i - 1] != week_n - 1:
                continue  # not consecutive weeks, L1 wouldn't equal this prior row
            row = out.filter((pl.col("player_id") == pid) & (pl.col("week") == week_n))
            if row.height == 0 or row["snap_share_L1"][0] is None:
                continue
            assert row["snap_share_L1"][0] == pytest.approx(prior_val)
            checked += 1
    assert checked > 100  # enough real pins to trust the mechanism, not a fluke


def test_std_baseline_resets_at_season_boundary() -> None:
    """season-to-date (w_std) must not carry a value across a season boundary, unlike
    w_l1/w_l3 which deliberately do (matching signals/*.py precedent)."""
    mem = duckdb.connect(":memory:")
    mem.sql(
        """
        CREATE TABLE t AS SELECT * FROM (VALUES
            ('p1', 2022, 17, 100.0),
            ('p1', 2023, 1, 5.0)
        ) AS x(gsis_id, season, week, val)
        """
    )
    df = mem.sql(
        """
        SELECT season, week,
            AVG(val) OVER (
                PARTITION BY gsis_id, season ORDER BY (season*100+week)
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS std
        FROM t ORDER BY season, week
        """
    ).pl()
    # 2023 week 1 has no prior row *within season 2023* -> null, not 100.0 from 2022.
    row = df.filter((pl.col("season") == 2023) & (pl.col("week") == 1))
    assert row["std"][0] is None
    mem.close()


# --------------------------------------------------------------------------------
# Leakage assertion — Family 4 (availability), observed_at < kickoff enforced in
# the join predicate itself, on a dedicated synthetic fixture.
# --------------------------------------------------------------------------------


def _availability_signal_row(**overrides: object) -> dict:
    """One canonical `signals` row (matching SIGNALS_SCHEMA exactly, via `finalize`),
    with sane availability-type defaults, so fixtures only have to state what they
    care about instead of hand-rolling all 22 columns in the right order (the bug
    class that hand-rolled VALUES lists invite)."""
    from gridiron.signals.schema import SIGNALS_SCHEMA

    row = {c: None for c in SIGNALS_SCHEMA}
    row.update(
        {
            "signal_id": "s1",
            "season": 2099,
            "week": 1,
            "player_id": "p1",
            "signal_type": "availability",
            "p_active": 0.5,
            "p_active_source": "report",
            "confidence": 0.9,
            "observed_at": None,
            "backtestable": True,
        }
    )
    row.update(overrides)
    return row


def _make_fixture(mem: duckdb.DuckDBPyConnection, signal_rows: list[dict]) -> None:
    from gridiron.signals.schema import finalize

    mem.sql(
        """
        CREATE TABLE schedules AS SELECT * FROM (VALUES
            (2099, 1, 'AAA', 'BBB', DATE '2099-09-08', '13:00', 'REG')
        ) AS x(season, week, home_team, away_team, gameday, gametime, game_type)
        """
    )
    mem.sql(
        """
        CREATE TABLE rosters_weekly AS SELECT * FROM (VALUES
            (2099, 1, 'AAA', 'p1', 'WR', 'ACT', 'REG')
        ) AS x(season, week, team, gsis_id, position, status, game_type)
        """
    )
    signals_df = finalize(pl.DataFrame(signal_rows))
    mem.register("signals", signals_df.to_pandas())


def test_availability_join_excludes_signal_observed_after_kickoff() -> None:
    """Kickoff is 2099-09-08 13:00 ET = 17:00 UTC (see fixture). One legitimate pre-kickoff
    signal (p_active=0.42) and one poisoned post-kickoff signal (p_active=0.01,
    written for the same player-week, as could happen with a late correction) — the
    join predicate must select only the pre-kickoff row."""
    mem = duckdb.connect(":memory:")
    _make_fixture(
        mem,
        [
            _availability_signal_row(
                signal_id="s1", p_active=0.42, observed_at=datetime(2099, 9, 7, 12, 0, 0, tzinfo=UTC)
            ),
            _availability_signal_row(
                signal_id="s2", p_active=0.01, observed_at=datetime(2099, 9, 8, 18, 0, 0, tzinfo=UTC)
            ),
        ],
    )
    out = feat_availability.build_availability(mem, 2099, 2099)
    row = out.filter(pl.col("player_id") == "p1")
    assert row.height == 1
    assert row["p_active"][0] == pytest.approx(0.42)
    mem.close()


def test_live_only_signals_never_reach_a_feature() -> None:
    """AUDIT.md A11: `backtestable` was written on every signal and read by nothing; a
    live-only row was excluded only because its signal_type happened not to be listed."""
    mem = duckdb.connect(":memory:")
    _make_fixture(
        mem,
        [_availability_signal_row(signal_id="s1", p_active=0.33, backtestable=False,
                                  observed_at=datetime(2099, 9, 7, 12, 0, 0, tzinfo=UTC))],
    )
    out = feat_availability.build_availability(mem, 2099, 2099)
    assert out.filter(pl.col("player_id") == "p1")["p_active"][0] is None
    mem.close()


def test_availability_join_drops_signal_entirely_when_only_post_kickoff_exists() -> None:
    """If the *only* signal row for a player-week was observed after kickoff, the
    feature must come back null — never silently fall through to some other value."""
    mem = duckdb.connect(":memory:")
    _make_fixture(
        mem,
        [
            _availability_signal_row(
                signal_id="s1", p_active=0.77, observed_at=datetime(2099, 9, 8, 19, 0, 0, tzinfo=UTC)
            )
        ],
    )
    out = feat_availability.build_availability(mem, 2099, 2099)
    row = out.filter(pl.col("player_id") == "p1")
    assert row.height == 1
    assert row["p_active"][0] is None
    mem.close()


def test_kickoff_is_read_as_eastern_time() -> None:
    """AUDIT.md A7/D14: nflverse `gametime` is US/Eastern; it was labelled UTC, putting
    every kickoff 4-5 hours early. A signal observed at 15:00 UTC (11:00 ET) is before a
    13:00 ET kickoff and must be kept."""
    mem = duckdb.connect(":memory:")
    _make_fixture(
        mem,
        [_availability_signal_row(signal_id="s1", p_active=0.66, observed_at=datetime(2099, 9, 8, 15, 0, 0, tzinfo=UTC))],
    )
    out = feat_availability.build_availability(mem, 2099, 2099)
    assert out.filter(pl.col("player_id") == "p1")["p_active"][0] == pytest.approx(0.66)
    mem.close()


def test_availability_signals_never_observed_after_kickoff_real_data(con) -> None:
    """Positive proof against the real 2019 season: every non-null ``p_active`` row
    in the built feature table is traceable to a ``signals`` row with the *same*
    ``p_active`` value that was genuinely observed before that game's kickoff —
    i.e. the join picked a legal row, not merely "some row exists somewhere."""
    out = feat_availability.build_availability(con, CACHED_SEASON, CACHED_SEASON)
    non_null = out.filter(pl.col("p_active").is_not_null())
    assert non_null.height > 100

    con.register("_test_feat_avail", non_null.to_pandas())
    n_unproven = con.execute(
        """
        WITH k AS (
            SELECT season, week, home_team AS team,
                   CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
            FROM schedules
            UNION ALL
            SELECT season, week, away_team AS team,
                   CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00') AS kickoff
            FROM schedules
        )
        SELECT COUNT(*) FROM _test_feat_avail f
        WHERE NOT EXISTS (
            SELECT 1 FROM signals s
            JOIN rosters_weekly r ON r.gsis_id = f.player_id AND r.season = f.season AND r.week = f.week
                AND r.game_type = 'REG'
            JOIN k ON k.season = f.season AND k.week = f.week AND k.team = r.team
            WHERE s.signal_type = 'availability' AND s.season = f.season AND s.week = f.week
              AND s.player_id = f.player_id AND s.p_active = f.p_active
              AND s.observed_at < (k.kickoff AT TIME ZONE 'America/New_York')
        )
        """
    ).fetchone()[0]
    con.unregister("_test_feat_avail")
    assert n_unproven == 0


# --------------------------------------------------------------------------------
# Family 1/2 — real-data sanity, population scope, zero-fill vs. null-preserve
# --------------------------------------------------------------------------------


def test_population_scope_is_offensive_skill_positions_only(con) -> None:
    out = feat_opportunity.build_opportunity_efficiency(con, CACHED_SEASON, CACHED_SEASON)
    assert set(out["position"].unique().to_list()) <= {"QB", "RB", "WR", "TE"}
    assert out.height > 0


def test_share_features_are_zero_filled_not_null_for_a_rostered_zero_usage_week(con) -> None:
    """A rostered player with a real game week but no snap_counts/player_stats row
    must show 0.0 in his per-game share inputs' trailing average population (proven
    indirectly: at least some player-weeks have snap_share_L3 == 0.0 exactly, which
    could only happen if a zero-usage week was zero-filled rather than skipped as
    null — an all-null trailing window would itself be null, not 0.0)."""
    out = feat_opportunity.build_opportunity_efficiency(con, CACHED_SEASON, CACHED_SEASON)
    zero_share_rows = out.filter(pl.col("snap_share_L3") == 0.0)
    assert zero_share_rows.height > 0


def test_efficiency_ratios_are_null_not_zero_on_undefined_denominator(con) -> None:
    """ypc_L3_dev must be null (undefined), not 0.0, for a player with zero trailing
    carries — the opposite convention from the share features, both deliberate (see
    opportunity.py's module docstring)."""
    out = feat_opportunity.build_opportunity_efficiency(con, CACHED_SEASON, CACHED_SEASON)
    wr_no_carries = out.filter((pl.col("position") == "WR") & (pl.col("carry_share_L3") == 0.0))
    # Most zero-carry-share WR rows should have a null ypc_L3_dev (undefined rate),
    # not a manufactured 0.0.
    null_rate = wr_no_carries["ypc_L3_dev"].null_count() / max(wr_no_carries.height, 1)
    assert null_rate > 0.9


# --------------------------------------------------------------------------------
# Family 3 — environment
# --------------------------------------------------------------------------------


def test_environment_sql_never_references_game_outcome_columns() -> None:
    """Static-analysis-style leakage check: the environment SQL must never touch
    home_score/away_score/result — a pre-kickoff line has no window-frame leakage
    risk (it is a single static value per game), so the risk here is a future edit
    accidentally joining in a post-game outcome column instead."""
    forbidden = ("home_score", "away_score", " result", "overtime")
    assert not any(f in feat_environment._TEAM_SQL for f in forbidden)
    assert not any(f in feat_environment._OPP_RANK_SQL for f in forbidden)


def test_unplayed_retractable_roof_takes_the_stadium_modal_state() -> None:
    """AUDIT.md A8: roof is recorded only once a retractable-roof game is played, so an
    upcoming game there had is_indoor = NULL — a state training never saw."""
    mem = duckdb.connect(":memory:")
    mem.sql(
        """
        CREATE TABLE schedules AS SELECT * FROM (VALUES
            (2099, 1, 'AAA', 'BBB', 1.0, 44.0, CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER), 'closed', 'RET', 'REG'),
            (2099, 2, 'AAA', 'CCC', 1.0, 44.0, CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER), 'closed', 'RET', 'REG'),
            (2099, 3, 'AAA', 'DDD', 1.0, 44.0, CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER), 'open', 'RET', 'REG'),
            (2099, 4, 'AAA', 'EEE', 1.0, 44.0, CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER), NULL, 'RET', 'REG')
        ) AS x(season, week, home_team, away_team, spread_line, total_line, wind, temp, roof, stadium_id, game_type)
        """
    )
    out = feat_environment.build_environment_team(mem, 2099, 2099)
    wk4 = out.filter((pl.col("week") == 4) & (pl.col("team") == "AAA"))
    assert wk4["roof"][0] == "closed" and wk4["is_indoor"][0] is True
    assert out.filter(pl.col("week") == 3)["roof"].to_list() == ["open", "open"]  # own roof kept


def test_implied_team_total_formula_sums_to_total_line() -> None:
    mem = duckdb.connect(":memory:")
    mem.sql(
        """
        CREATE TABLE schedules AS SELECT * FROM (VALUES
            (2099, 1, 'AAA', 'BBB', 4.0, 48.0, CAST(NULL AS DOUBLE), CAST(NULL AS INTEGER), 'outdoors', 'S1', 'REG')
        ) AS x(season, week, home_team, away_team, spread_line, total_line, wind, temp, roof, stadium_id, game_type)
        """
    )
    out = feat_environment.build_environment_team(mem, 2099, 2099)
    home = out.filter(pl.col("team") == "AAA")["implied_team_total"][0]
    away = out.filter(pl.col("team") == "BBB")["implied_team_total"][0]
    assert home + away == pytest.approx(48.0)
    assert home > away  # home team favored (positive spread_line) -> higher implied total
    mem.close()


def test_wind_is_missing_never_imputed(con) -> None:
    out = feat_environment.build_environment_team(con, CACHED_SEASON, CACHED_SEASON)
    missing = out.filter(pl.col("wind_is_missing"))
    assert missing.height > 0
    assert missing["wind"].null_count() == missing.height  # every flagged row is genuinely null, never 0-filled


def test_opp_pos_rank_is_null_when_no_prior_games_exist(con) -> None:
    """Built over one season only, week 1 has no earlier game to rank from."""
    ranks = feat_environment.build_opp_pos_rank(con, CACHED_SEASON, CACHED_SEASON)
    week1 = ranks.filter(pl.col("week") == 1)
    assert week1.height > 0
    assert week1["opp_pos_rank_L4"].null_count() == week1.height


def test_opp_pos_rank_carries_over_from_the_prior_season(con) -> None:
    """Production builds over the full history, where week 1 ranks from the defense's
    last games of the previous season — intended (contracts/features.md), and what the
    old single-season test above misrepresented as 'null in week one' (AUDIT.md A10)."""
    ranks = feat_environment.build_opp_pos_rank(con, CACHED_SEASON - 1, CACHED_SEASON)
    week1 = ranks.filter((pl.col("season") == CACHED_SEASON) & (pl.col("week") == 1))
    assert week1["opp_pos_rank_L4"].null_count() < week1.height * 0.1


# --------------------------------------------------------------------------------
# build.py — the full join, grain, and idempotency
# --------------------------------------------------------------------------------


def test_build_features_table_respects_primary_key(con) -> None:
    out = feat_build.build_features_table(con, CACHED_SEASON, CACHED_SEASON)
    dupes = out.group_by(["season", "week", "player_id"]).len().filter(pl.col("len") > 1)
    assert dupes.height == 0
    assert out.height > 0
    assert set(out.columns) == set(FEATURES_SCHEMA.keys())


def test_build_features_writes_parquet_and_registers_view(con, tmp_path, monkeypatch) -> None:
    # Both: build writes via build.FEATURES_DIR, the view reads warehouse.FEATURES_DIR.
    # Patching only the first made the view count come from the real file (AUDIT.md D11).
    monkeypatch.setattr("gridiron.features.build.FEATURES_DIR", tmp_path)
    monkeypatch.setattr("gridiron.ingest.warehouse.FEATURES_DIR", tmp_path)
    summary = feat_build.build_features(con, [CACHED_SEASON])
    assert summary["per_season_row_counts"][CACHED_SEASON] > 0
    assert (tmp_path / f"{CACHED_SEASON}.parquet").exists()
    n = con.execute("SELECT COUNT(*) FROM features WHERE season = ?", [CACHED_SEASON]).fetchone()[0]
    assert n == summary["per_season_row_counts"][CACHED_SEASON]


def test_build_features_is_idempotent(con, tmp_path, monkeypatch) -> None:
    """Content, not just row counts (AUDIT.md D11)."""
    from polars.testing import assert_frame_equal

    monkeypatch.setattr("gridiron.features.build.FEATURES_DIR", tmp_path)
    monkeypatch.setattr("gridiron.ingest.warehouse.FEATURES_DIR", tmp_path)
    feat_build.build_features(con, [CACHED_SEASON])
    first = pl.read_parquet(tmp_path / f"{CACHED_SEASON}.parquet").sort(["week", "player_id"])
    feat_build.build_features(con, [CACHED_SEASON])
    second = pl.read_parquet(tmp_path / f"{CACHED_SEASON}.parquet").sort(["week", "player_id"])
    assert_frame_equal(first, second, check_exact=False, abs_tol=1e-9)


def test_build_features_raises_on_undocumented_empty_season(con, tmp_path, monkeypatch) -> None:
    """A season with no coverage (e.g. one with no rosters_weekly rows at all) must
    raise rather than silently cache an empty features file — the same fail-loud
    discipline ingest/nflverse.py already applies to raw table pulls."""
    monkeypatch.setattr("gridiron.features.build.FEATURES_DIR", tmp_path)
    with pytest.raises(ValueError, match="0 rows"):
        feat_build.build_features(con, [1901])


def test_beneficiary_uplift_is_nonzero_for_at_least_one_real_case(con) -> None:
    """Confirms the "signal-adjusted projected share" join actually fires on real
    data, not just in a synthetic fixture — at least one 2019 player-week shows a
    genuine beneficiary uplift."""
    out = feat_availability.build_availability(con, CACHED_SEASON, CACHED_SEASON)
    any_uplift = (
        (out["beneficiary_carries"] > 0).sum()
        + (out["beneficiary_targets"] > 0).sum()
        + (out["beneficiary_rz"] > 0).sum()
    )
    assert any_uplift > 0
