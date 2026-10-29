"""Prune the pre-migration raw cache.

Phase 0 wrote one Parquet per table (``{table}.parquet``) plus ``pbp_by_season/``.
Phase 1 migrated to per-season files under ``{table}/{season}.parquet``. Both copies
survive the migration by design, so a half-finished migration can't lose data. Once
Phase 1 is accepted the old copies are dead weight (~172 MB).

A flat ``{table}.parquet`` is removed only when **every season it contains** has its
own ``{table}/{season}.parquet``, and ``pbp_by_season/`` only when every season file in
it has a ``pbp/`` counterpart. The rule used to be "the directory is non-empty", which a
half-finished migration would satisfy while still holding seasons only the flat file had
(AUDIT.md F10). Tables with no season axis — ``players.parquet``,
``depth_charts_live.parquet`` — are never touched, and neither is
``depth_charts.parquet``, which ``load_depth_charts_live`` uses as its offline fallback
(D18).

Note what pruning gives up: the flat files are the only local snapshot of the Phase-0
pull. After a prune, rebuilding a finished season's cache means a network re-pull of
whatever nflverse serves today, which may differ (stat corrections).

Nothing outside ``data/raw/nflverse/`` is considered; the DuckDB file and derived data
are not reachable from here.
"""

from __future__ import annotations

import shutil
import sys

import polars as pl

from gridiron.paths import NFLVERSE_RAW_DIR as RAW_NFLVERSE


def _size(path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return path.stat().st_size


#: Flat files a loader still reads as a fallback.
_NEVER_PRUNE = {"depth_charts.parquet"}


def _seasons_missing_from_dir(flat, per_season_dir) -> list[int] | None:
    """Seasons present in the flat file with no per-season file; None if the flat file
    has no ``season`` column."""
    try:
        seasons = pl.scan_parquet(flat).select(pl.col("season").cast(pl.Int64, strict=False)).unique().collect()
    except pl.exceptions.ColumnNotFoundError:
        return None
    present = sorted(int(x) for x in seasons["season"].drop_nulls().to_list())
    return [x for x in present if not (per_season_dir / f"{x}.parquet").exists()]


def prune(dry_run: bool = True) -> int:
    if not RAW_NFLVERSE.exists():
        print(f"no raw cache at {RAW_NFLVERSE} — nothing to prune")
        return 0

    targets = []

    superseded = RAW_NFLVERSE / "pbp_by_season"
    current = RAW_NFLVERSE / "pbp"
    if superseded.is_dir() and current.is_dir():
        old_files = sorted(f.name for f in superseded.glob("*.parquet"))
        if old_files and all((current / name).exists() for name in old_files):
            targets.append(superseded)
        elif old_files:
            print(f"  keeping   {superseded.name}/ — pbp/ is missing some of its seasons")

    for flat in sorted(RAW_NFLVERSE.glob("*.parquet")):
        if flat.name in _NEVER_PRUNE:
            continue
        per_season = RAW_NFLVERSE / flat.stem
        if not per_season.is_dir():
            continue
        missing = _seasons_missing_from_dir(flat, per_season)
        if missing is None:
            print(f"  keeping   {flat.name} — no season column to check coverage against")
        elif missing:
            print(f"  keeping   {flat.name} — seasons {missing} exist only in the flat file")
        else:
            targets.append(flat)

    if not targets:
        print("cache is already pruned — nothing to remove")
        return 0

    freed = sum(_size(t) for t in targets)
    for t in targets:
        print(f"  {'would remove' if dry_run else 'removing'}  {t.relative_to(RAW_NFLVERSE.parent.parent)}")
        if not dry_run:
            shutil.rmtree(t) if t.is_dir() else t.unlink()

    mb = freed / 1024 / 1024
    print(f"\n{'would free' if dry_run else 'freed'} {mb:.0f} MB")
    if dry_run:
        print("re-run with --yes to actually remove")
    return freed


if __name__ == "__main__":
    prune(dry_run="--yes" not in sys.argv)
