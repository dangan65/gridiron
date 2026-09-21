"""Tests for gridiron.ingest.warehouse — the DuckDB view registration layer.

Assumes the Parquet cache for at least season 2019 already exists (either from the
repo's committed cache or from having run `tests/test_nflverse_ingest.py` first, which
pytest will do in file order). Exercises the D-0009 dtype-cast rule directly, since a
dtype mismatch on a join key is the failure mode that produces zero rows with no error
— the one this project is built to refuse.
"""

from __future__ import annotations

from gridiron.ingest import nflverse as nv
from gridiron.ingest import warehouse as wh


def _ensure_cache() -> None:
    nv.load_injuries([2019])
    nv.load_ff_opportunity([2019])
    nv.load_schedules([2019])
    nv.load_player_stats([2019])


def test_register_views_creates_expected_views(tmp_path, monkeypatch) -> None:
    _ensure_cache()
    import duckdb

    con = duckdb.connect(":memory:")
    created = wh.register_views(con)
    assert "injuries" in created
    assert "ff_opportunity" in created
    assert "schedules" in created
    assert "depth_charts_historical" in created
    assert "depth_charts_live" in created
    con.close()


def test_injuries_season_week_are_cast_to_integer() -> None:
    _ensure_cache()
    import duckdb

    con = duckdb.connect(":memory:")
    wh.register_views(con)
    dtypes = con.execute("SELECT typeof(season), typeof(week) FROM injuries LIMIT 1").fetchone()
    assert dtypes == ("INTEGER", "INTEGER")
    con.close()


def test_ff_opportunity_season_is_cast_to_integer() -> None:
    _ensure_cache()
    import duckdb

    con = duckdb.connect(":memory:")
    wh.register_views(con)
    dtype = con.execute("SELECT typeof(season) FROM ff_opportunity LIMIT 1").fetchone()
    assert dtype == ("INTEGER",)
    con.close()


def test_injuries_join_on_cast_season_returns_rows() -> None:
    """The whole point of D-0009: before the explicit cast, this join silently
    returned zero rows (Float64 season vs. Int32 season never compares equal in a
    naive Polars-side join, and is fragile even under DuckDB's implicit coercion).
    After the cast it must return a plausible nonzero count."""
    _ensure_cache()
    import duckdb

    con = duckdb.connect(":memory:")
    wh.register_views(con)
    n = con.execute(
        "SELECT COUNT(*) FROM injuries i JOIN schedules s "
        "ON i.season = s.season AND i.team = s.home_team"
    ).fetchone()[0]
    assert n > 1000
    con.close()


def test_depth_charts_historical_excludes_season_2025() -> None:
    nv.load_depth_charts_historical([2025])  # populate the known-empty cache file
    import duckdb

    con = duckdb.connect(":memory:")
    wh.register_views(con)
    seasons = {row[0] for row in con.execute("SELECT DISTINCT season FROM depth_charts_historical").fetchall()}
    assert 2025 not in seasons
    con.close()


def test_depth_charts_live_has_no_season_column_populated() -> None:
    nv.load_depth_charts_live()
    import duckdb

    con = duckdb.connect(":memory:")
    wh.register_views(con)
    n_with_season = con.execute("SELECT COUNT(*) FROM depth_charts_live WHERE season IS NOT NULL").fetchone()[0]
    assert n_with_season == 0
    con.close()
