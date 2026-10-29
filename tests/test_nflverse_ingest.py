"""Tests for gridiron.ingest.nflverse.

These exercise the fail-loud / known-empty / crosswalk-assertion logic that is the
actual point of Phase 1. Most tests reuse the Parquet cache already on disk (see
PROJECT.md/PLAN.md: "Reuse this cache. Do not re-download ten seasons of
play-by-play.") — the two exceptions that must hit the network are the
``load_snap_counts`` boundary-year tests, which exist specifically to prove D-0008's
two distinct failure modes and cannot be verified any other way.
"""

from __future__ import annotations

import polars as pl
import pytest

from gridiron.ingest import nflverse as nv

# A season already covered by the repo's cached Parquet — every test below should be
# able to run with zero network calls.
CACHED_SEASON = 2019


def test_load_player_stats_nonempty_and_reasonable_shape() -> None:
    df = nv.load_player_stats([CACHED_SEASON])
    assert df.height > 15_000  # REG+POST combined; REG alone was 16,663 per Phase 0
    assert {"player_id", "season", "week", "rushing_yards", "receiving_yards", "receptions"}.issubset(df.columns)
    assert df["season"].n_unique() == 1


def test_load_schedules_row_count_matches_observed_schema() -> None:
    df = nv.load_schedules([CACHED_SEASON])
    # contracts/observed_schemas.md: 2019 -> 267 games
    assert df.height == 267
    assert df["spread_line"].null_count() == 0
    assert df["total_line"].null_count() == 0


def test_load_injuries_dtype_preserved_as_pulled() -> None:
    """D-0009: the raw cache keeps season/week exactly as pulled (Float64) — casting
    is a warehouse-view-layer concern, not an ingest-time one."""
    df = nv.load_injuries([CACHED_SEASON])
    assert df.height > 0
    assert df.schema["season"] == pl.Float64
    assert df.schema["week"] == pl.Float64


def test_load_ff_opportunity_dtype_preserved_as_pulled() -> None:
    df = nv.load_ff_opportunity([CACHED_SEASON])
    assert df.height > 0
    assert df.schema["season"] == pl.String


def test_load_ff_opportunity_has_no_redzone_columns() -> None:
    """Guards against silently rebuilding on the false claim in the repo's first
    draft — load_ff_opportunity carries *_exp columns only, no redzone/inside_* cols."""
    df = nv.load_ff_opportunity([CACHED_SEASON])
    redzone_like = [c for c in df.columns if "redzone" in c.lower() or c.lower().startswith(("rz_", "inside_"))]
    assert redzone_like == []


def test_load_participation_derives_season_and_is_play_level() -> None:
    df = nv.load_participation([CACHED_SEASON])
    assert df.height > 0
    assert "season" in df.columns
    assert df["season"].n_unique() == 1
    assert df["season"][0] == CACHED_SEASON
    # play-level: unique on (nflverse_game_id, play_id), never per-player (D-0005)
    assert df.select(["nflverse_game_id", "play_id"]).is_duplicated().sum() == 0


def test_load_depth_charts_historical_excludes_live_rows() -> None:
    df = nv.load_depth_charts_historical([CACHED_SEASON])
    assert df.height > 0
    assert df["season"].null_count() == 0
    assert df["season"].n_unique() == 1


def test_load_depth_charts_historical_season_2025_is_known_empty() -> None:
    """D-0004/F1: the season/week-tagged schema stops at 2024 — 2025 is a documented,
    asserted-as-known-empty case, not a bug."""
    df = nv.load_depth_charts_historical([2025])
    assert df.height == 0


def test_load_depth_charts_live_has_no_season() -> None:
    df = nv.load_depth_charts_live()
    assert df.height > 0
    assert df["season"].null_count() == df.height  # every row is untagged, by definition
    assert "fetched_at" in df.columns


def test_load_players_crosswalk_table() -> None:
    df = nv.load_players()
    assert df.height > 20_000
    assert {"gsis_id", "pfr_id"}.issubset(df.columns)


def test_assert_nonempty_raises_for_undocumented_empty_result() -> None:
    with pytest.raises(nv.EmptyResultError):
        nv._assert_nonempty(pl.DataFrame({"x": []}), "player_stats", CACHED_SEASON)


def test_assert_nonempty_allows_documented_known_empty() -> None:
    # snap_counts season 2012 is KNOWN_EMPTY (D-0008) — must not raise.
    nv._assert_nonempty(pl.DataFrame({"x": []}), "snap_counts", 2012)


def test_snap_counts_pre_2012_raises_valueerror_and_is_not_swallowed() -> None:
    """D-0008: 2009-2011 raise ValueError from nflreadpy itself; a naive try/except
    around the fetch must not swallow this, or it becomes a second silent-failure
    path. Hits the network — nflreadpy validates the season range client-side before
    any request, so this is effectively instant."""
    with pytest.raises(ValueError):
        nv.load_snap_counts([2011])


def test_snap_counts_2012_boundary_is_silently_empty_not_an_error() -> None:
    """D-0008: only the single boundary year 2012 returns 0 rows with no error."""
    df = nv.load_snap_counts([2012])
    assert df.height == 0


def test_snap_crosswalk_rate_measured_above_floor() -> None:
    snap = nv.load_snap_counts([CACHED_SEASON])
    players = nv.load_players()
    rate = nv.assert_snap_crosswalk(snap, players)
    assert rate >= nv.SNAP_CROSSWALK_MIN_RATE
    assert rate > 0.99  # measured baseline was 99.92% pooled 2016-2025


def test_snap_crosswalk_raises_on_degraded_join() -> None:
    snap = nv.load_snap_counts([CACHED_SEASON])
    players = nv.load_players()
    sabotaged = snap.with_columns(
        pl.when(pl.col("offense_snaps") > 0)
        .then(pl.lit("NOMATCH-SENTINEL"))
        .otherwise(pl.col("pfr_player_id"))
        .alias("pfr_player_id")
    )
    with pytest.raises(nv.CrosswalkError):
        nv.assert_snap_crosswalk(sabotaged, players)


def test_ingest_all_is_idempotent_for_a_single_season() -> None:
    """Re-running must produce identical per-season row counts — the Phase 1 DoD."""
    first = nv.ingest_all([CACHED_SEASON])
    second = nv.ingest_all([CACHED_SEASON])
    assert first["tables"] == second["tables"]
    assert first["snap_crosswalk_rate"] == second["snap_crosswalk_rate"]


# --- AUDIT.md H6 / F2: the live season re-pulls; --refresh means the network -----------


def _fake_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(nv, "RAW_DIR", tmp_path)
    (tmp_path / "schedules").mkdir()
    old = pl.DataFrame({"season": [2026], "week": [1], "result": [None]})
    old.write_parquet(tmp_path / "schedules" / "2026.parquet")
    pl.DataFrame({"season": [2024], "week": [1], "result": [3]}).write_parquet(tmp_path / "schedules" / "2024.parquet")
    # a Phase-0 flat snapshot covering 2024 with a different value
    pl.DataFrame({"season": [2024], "week": [1], "result": [99]}).write_parquet(tmp_path / "schedules.parquet")
    calls: list[list[int]] = []

    def fetch(seasons):
        calls.append(list(seasons))
        return pl.DataFrame({"season": seasons, "week": [1] * len(seasons), "result": [7] * len(seasons)})

    monkeypatch.setattr(nv, "current_nfl_season", lambda today=None: 2026)
    return calls, fetch


def test_current_season_is_always_re_pulled(tmp_path, monkeypatch) -> None:
    calls, fetch = _fake_cache(tmp_path, monkeypatch)
    df = nv._load_season_partitioned("schedules", [2024, 2026], fetch, refresh=False)
    assert calls == [[2026]], "the live season must be re-pulled; a finished, cached one must not"
    assert df.filter(pl.col("season") == 2026)["result"].to_list() == [7]


def test_refresh_pulls_from_the_network_not_the_phase0_snapshot(tmp_path, monkeypatch) -> None:
    calls, fetch = _fake_cache(tmp_path, monkeypatch)
    df = nv._load_season_partitioned("schedules", [2024], fetch, refresh=True)
    assert calls == [[2024]]
    assert df["result"].to_list() == [7], "--refresh served the stale flat snapshot"


def test_failed_live_re_pull_serves_the_cache_instead_of_crashing(tmp_path, monkeypatch) -> None:
    _calls, _ = _fake_cache(tmp_path, monkeypatch)

    def broken(seasons):
        raise ValueError("upstream schema changed")

    df = nv._load_season_partitioned("schedules", [2026], broken, refresh=False)
    assert df.height == 1
