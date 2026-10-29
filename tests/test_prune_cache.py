"""prune_cache had no tests (AUDIT.md F10)."""

from __future__ import annotations

import polars as pl

from gridiron import prune_cache as pc


def _setup(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "nflverse"
    (raw / "schedules").mkdir(parents=True)
    monkeypatch.setattr(pc, "RAW_NFLVERSE", raw)
    return raw


def test_flat_file_is_kept_while_any_of_its_seasons_lacks_a_per_season_file(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch)
    pl.DataFrame({"season": [2016, 2017]}).write_parquet(raw / "schedules.parquet")
    pl.DataFrame({"season": [2016]}).write_parquet(raw / "schedules" / "2016.parquet")
    pc.prune(dry_run=False)
    assert (raw / "schedules.parquet").exists(), "2017 existed only in the flat file"


def test_fully_covered_flat_file_is_removed_and_dry_run_removes_nothing(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch)
    pl.DataFrame({"season": [2016]}).write_parquet(raw / "schedules.parquet")
    pl.DataFrame({"season": [2016]}).write_parquet(raw / "schedules" / "2016.parquet")
    pc.prune(dry_run=True)
    assert (raw / "schedules.parquet").exists()
    pc.prune(dry_run=False)
    assert not (raw / "schedules.parquet").exists()


def test_fallback_and_seasonless_files_are_never_pruned(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch)
    (raw / "depth_charts").mkdir()
    pl.DataFrame({"season": [2016]}).write_parquet(raw / "depth_charts.parquet")
    pl.DataFrame({"season": [2016]}).write_parquet(raw / "depth_charts" / "2016.parquet")
    pl.DataFrame({"gsis_id": ["x"]}).write_parquet(raw / "players.parquet")
    pc.prune(dry_run=False)
    assert (raw / "depth_charts.parquet").exists() and (raw / "players.parquet").exists()
