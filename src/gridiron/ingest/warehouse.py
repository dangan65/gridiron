"""DuckDB warehouse — registers the Parquet cache as views.

No data is copied into the ``.duckdb`` file; it stays a small catalog and a re-pull of
the Parquet cache takes effect on the next connection without any reload step, per the
``nflverse-ingest`` skill's DuckDB pattern.

Dtype normalization (D-0009) happens here, explicitly, at the SQL layer — not at
ingest time (see ``ingest/nflverse.py``, which deliberately persists raw dtypes as
pulled). ``injuries.season``/``week`` are Float64 in the raw cache; ``ff_opportunity.
season`` is String; every other table is already Int32/Int64. A dtype mismatch on a
join key does not error in DuckDB or Polars — it silently returns zero matching rows —
so every join key this warehouse exposes is cast to INTEGER explicitly.
"""

from __future__ import annotations

import glob
import logging

import duckdb

from gridiron.paths import DUCKDB_PATH, FEATURES_DIR, SIGNALS_DIR
from gridiron.paths import NFLVERSE_RAW_DIR as RAW_DIR

logger = logging.getLogger("gridiron.ingest.warehouse")


def _glob_has_files(pattern: str) -> bool:
    return len(glob.glob(pattern)) > 0


def _season_partitioned_view_sql(table: str, cast_season: bool = False, cast_week: bool = False) -> str | None:
    pattern = str(RAW_DIR / table / "*.parquet")
    if not _glob_has_files(pattern):
        return None
    select = "*"
    replacements = []
    if cast_season:
        replacements.append("CAST(season AS INTEGER) AS season")
    if cast_week:
        replacements.append("CAST(week AS INTEGER) AS week")
    if replacements:
        select = f"* REPLACE ({', '.join(replacements)})"
    return f"SELECT {select} FROM read_parquet('{pattern}', union_by_name=true)"


def _flat_view_sql(table_filename: str) -> str | None:
    path = RAW_DIR / table_filename
    if not path.exists():
        return None
    return f"SELECT * FROM read_parquet('{path}')"


def build_view_defs() -> dict[str, str]:
    """Return {view_name: SELECT ...} for every table whose Parquet cache currently
    has at least one file on disk. Missing tables are skipped (with a warning) rather
    than raising — a warehouse rebuild before any ingest should not crash, it should
    reflect that nothing has been ingested yet."""
    defs: dict[str, str] = {}

    candidates: list[tuple[str, str | None]] = [
        ("player_stats", _season_partitioned_view_sql("player_stats")),
        ("pbp", _season_partitioned_view_sql("pbp")),
        ("snap_counts", _season_partitioned_view_sql("snap_counts")),
        ("participation", _season_partitioned_view_sql("participation")),
        # D-0009: injuries.season/week are Float64 in the raw cache — cast explicitly.
        ("injuries", _season_partitioned_view_sql("injuries", cast_season=True, cast_week=True)),
        ("schedules", _season_partitioned_view_sql("schedules")),
        ("rosters", _season_partitioned_view_sql("rosters")),
        ("rosters_weekly", _season_partitioned_view_sql("rosters_weekly")),
        # D-0004: historical only, season-tagged, ends at 2024. Excluded from the
        # model — kept as a view purely for weekly-report bookkeeping, never a join
        # target for a training feature table.
        ("depth_charts_historical", _season_partitioned_view_sql("depth_charts")),
        # F1: untagged live tracker feed. No season/week. Never blend with the above.
        ("depth_charts_live", _flat_view_sql("depth_charts_live.parquet")),
        # D-0009: ff_opportunity.season is String and week is Float64 in the raw cache.
        ("ff_opportunity", _season_partitioned_view_sql("ff_opportunity", cast_season=True, cast_week=True)),
        ("players", _flat_view_sql("players.parquet")),
    ]

    for name, sql in candidates:
        if sql is None:
            logger.warning("warehouse: no cached Parquet for '%s' yet — view not registered.", name)
            continue
        defs[name] = sql

    signals_sql = _signals_view_sql()
    if signals_sql is not None:
        defs["signals"] = signals_sql
    else:
        logger.warning("warehouse: no cached Parquet for 'signals' yet — view not registered.")

    features_sql = _features_view_sql()
    if features_sql is not None:
        defs["features"] = features_sql
    else:
        logger.warning("warehouse: no cached Parquet for 'features' yet — view not registered.")

    return defs


def _signals_view_sql() -> str | None:
    """Phase 2's output (contracts/signals.md): season-partitioned files
    (``availability``/``usage_given_active``/``beneficiary``, one signal_id per
    natural key — see ``signals/schema.py``) unioned with the single always-current
    ``role_change_live.parquet`` (live-only, ``backtestable = false``, no season
    axis). Both live under ``data/derived/signals/``."""
    season_pattern = str(SIGNALS_DIR / "[0-9]*.parquet")
    role_change_path = SIGNALS_DIR / "role_change_live.parquet"

    parts = []
    if _glob_has_files(season_pattern):
        parts.append(f"SELECT * FROM read_parquet('{season_pattern}', union_by_name=true)")
    if role_change_path.exists():
        parts.append(f"SELECT * FROM read_parquet('{role_change_path}')")
    if not parts:
        return None
    return " UNION ALL BY NAME ".join(parts)


def _features_view_sql() -> str | None:
    """Phase 3's output (contracts/features.md): season-partitioned files
    (one row per (season, week, player_id) — see ``features/schema.py``) at
    ``data/derived/features/{season}.parquet``, same layout as ``signals``."""
    pattern = str(FEATURES_DIR / "[0-9]*.parquet")
    if not _glob_has_files(pattern):
        return None
    return f"SELECT * FROM read_parquet('{pattern}', union_by_name=true)"


def register_views(con: duckdb.DuckDBPyConnection) -> list[str]:
    created: list[str] = []
    for name, sql in build_view_defs().items():
        con.execute(f"CREATE OR REPLACE VIEW {name} AS {sql}")
        created.append(name)
    return created


def open_warehouse(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """The warehouse is views over Parquet, so a reader needs no file at all:
    ``read_only=True`` registers the same views in an in-memory catalog and takes no
    lock. Readers (report, start/sit, waivers, fantasy, project) used to take the file's
    write lock and failed whenever a build or the gate was running."""
    if read_only:
        con = duckdb.connect(":memory:")
        register_views(con)
        return con
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DUCKDB_PATH))
    register_views(con)
    return con
