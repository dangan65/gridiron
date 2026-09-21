"""Prune the pre-migration raw cache.

Phase 0 wrote one Parquet per table (``{table}.parquet``) plus ``pbp_by_season/``.
Phase 1 migrated to per-season files under ``{table}/{season}.parquet``. Both copies
survive the migration by design, so a half-finished migration can't lose data. Once
Phase 1 is accepted the old copies are dead weight (~172 MB).

The rule is deliberately conservative: a flat ``{table}.parquet`` is removed only when
``{table}/`` exists and is non-empty. Tables with no season axis — ``players.parquet``,
``depth_charts_live.parquet`` — have no directory counterpart and so are never touched.
Nothing outside ``data/raw/nflverse/`` is considered; the DuckDB file and the line
archive are not reachable from here.
"""

from __future__ import annotations

import shutil
import sys

from gridiron.paths import NFLVERSE_RAW_DIR as RAW_NFLVERSE


def _size(path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return path.stat().st_size


def prune(dry_run: bool = True) -> int:
    if not RAW_NFLVERSE.exists():
        print(f"no raw cache at {RAW_NFLVERSE} — nothing to prune")
        return 0

    targets = []

    superseded = RAW_NFLVERSE / "pbp_by_season"
    current = RAW_NFLVERSE / "pbp"
    if superseded.is_dir() and current.is_dir() and any(current.iterdir()):
        targets.append(superseded)

    for flat in sorted(RAW_NFLVERSE.glob("*.parquet")):
        per_season = RAW_NFLVERSE / flat.stem
        if per_season.is_dir() and any(per_season.iterdir()):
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
