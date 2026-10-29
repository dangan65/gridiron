"""Idempotent, cached-to-Parquet loaders for every nflverse table this project needs.

Every function signature here was verified against a live pull under
``nflreadpy==0.1.5`` — see ``contracts/observed_schemas.md`` for what was checked and
when. Do not trust a remembered signature; re-verify if the installed version changes.

Cache layout
------------
Season-partitioned tables live at ``data/raw/nflverse/{table}/{season}.parquet`` — one
file per season, so re-running never re-downloads a season that is already cached and
adding a new season only fetches what's missing. Tables with no season axis
(``players``) live at ``data/raw/nflverse/{table}.parquet``.

Phase 0 left a *legacy* cache: flat ``data/raw/nflverse/{table}.parquet`` files
covering 2016-2025 in one shot (plus ``pbp_by_season/pbp_{season}.parquet``, already
season-partitioned). Every loader here checks that legacy cache before ever touching
the network, so Phase 1 does not re-download ten seasons of play-by-play.

Fail-loud rules
----------------
An empty result raises, via ``EmptyResultError``, *unless* the season is a documented,
known-empty case (see ``KNOWN_EMPTY`` — e.g. ``load_snap_counts(2012)``, D-0008). A
season before the documented boundary (e.g. ``load_snap_counts(2011)``) is expected to
raise ``ValueError`` from nflreadpy itself and is never caught here — swallowing that
would be a second silent-failure path.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import nflreadpy as nfl
import polars as pl

from gridiron.paths import NFLVERSE_RAW_DIR as RAW_DIR

logger = logging.getLogger("gridiron.ingest.nflverse")


class IngestError(RuntimeError):
    """Base class for ingest failures — deliberately loud, never swallowed."""


class EmptyResultError(IngestError):
    """A loader returned zero rows for a season with no documented reason."""


class CrosswalkError(IngestError):
    """An ID crosswalk join degraded below its asserted floor."""


# Seasons where a loader is *known* to return an empty-but-valid result, per a
# specific measured reason in contracts/observed_schemas.md. Anything empty outside
# this table is a bug, not a known gap, and must raise.
KNOWN_EMPTY: dict[str, set[int]] = {
    "snap_counts": {2012},  # D-0008 — library-validated boundary year, 0 rows not ValueError
    "depth_charts": {2025},  # F1 / D-0004 — season/week-tagged history ends at 2024
}

# Tables that lag the current season: nflverse publishes them later than the weekly
# stats, so mid-season a request for the live season raises a coverage ValueError from
# the library itself. Distinct from KNOWN_EMPTY (a table that answers with zero rows):
# here the table has no answer for the season at all, yet.
#
# A table may only be listed here if nothing downstream consumes it, because skipping
# it must not silently weaken a feature. ``participation`` qualifies: D-0005 ruled its
# ``route`` column play-level and therefore unusable as per-player route participation,
# so no feature reads this table. If that ever changes, this entry must go, and the
# right answer becomes "the live season cannot be projected until participation lands."
LAGGING_TABLES: dict[str, str] = {
    "participation": "not consumed by any feature (D-0005 — route is play-level)",
}

# The season/week-tagged portion of load_depth_charts ends here; later seasons return
# only the untagged live-tracker block, which has no season column at all (D-0004).
# Nothing in the model reads this table, so skipping past this boundary is safe.
DEPTH_CHARTS_HISTORY_THROUGH = 2024


def _is_season_coverage_error(exc: Exception) -> bool:
    """True for nflreadpy's own "Season must be between X and Y" guard.

    Matched narrowly on purpose: a lagging table must skip only when the library says
    the season is outside its published range, never when a pull fails for any other
    reason. A broad except here would turn a network failure into a silent data gap.
    """
    return isinstance(exc, ValueError) and "Season must be between" in str(exc)

# Minimum accepted crosswalk rate for snap_counts.pfr_player_id -> players.pfr_id.
# Measured baseline (Phase 0, 2016-2025): 99.92% (116 unmatched of 101,426 offensive-
# snap rows). D-0010 requires an asserted floor with tolerance, not a hardcoded 99.92%
# equality check. 99.5% gives real headroom for season-to-season noise while still
# catching a genuine join breakage (which shows up as a rate in the 80-90s or lower,
# not a few basis points).
SNAP_CROSSWALK_MIN_RATE = 0.995


def _cache_dir(table: str) -> Path:
    d = RAW_DIR / table
    d.mkdir(parents=True, exist_ok=True)
    return d


def _season_path(table: str, season: int) -> Path:
    return _cache_dir(table) / f"{season}.parquet"


def _legacy_flat_path(table: str) -> Path:
    """Phase 0's original cache: one flat file covering every season it pulled."""
    return RAW_DIR / f"{table}.parquet"


def _legacy_pbp_path(season: int) -> Path:
    return RAW_DIR / "pbp_by_season" / f"pbp_{season}.parquet"


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _assert_nonempty(df: pl.DataFrame, table: str, season: int) -> None:
    if df.height > 0:
        return
    if season in KNOWN_EMPTY.get(table, set()):
        logger.warning(
            "%s season %s returned 0 rows — documented gap, not a failure (see "
            "contracts/observed_schemas.md).",
            table,
            season,
        )
        return
    raise EmptyResultError(
        f"{table} season {season} returned 0 rows and this is not a documented gap "
        f"(KNOWN_EMPTY). Failing loud rather than silently caching an empty table."
    )


def _prepare_for_cache(table: str, df: pl.DataFrame) -> pl.DataFrame:
    """Attach a ``season`` column only where the source genuinely has none at all
    (``participation`` — confirmed in Phase 0, zero season column in the raw pull).

    Every other table's ``season``/``week`` columns are persisted to the raw cache
    exactly as pulled (Float64 for injuries, String for ff_opportunity, etc.) —
    dtype normalization is a warehouse-view-layer concern (D-0009), not an ingest-time
    one. This function only ever *adds* a column that doesn't exist upstream; it never
    overwrites/casts a column nflverse actually returned.
    """
    if table == "participation" and "season" not in df.columns:
        return df.with_columns(
            pl.col("nflverse_game_id").str.slice(0, 4).cast(pl.Int64).alias("season")
        )
    return df


def _season_filter_key(table: str, df: pl.DataFrame) -> pl.Expr:
    """An Int64-valued expression for filtering/partitioning by season only. Never
    written to disk in place of the original column — see ``_prepare_for_cache``."""
    if "season" not in df.columns:
        raise KeyError(f"{table}: no 'season' column and no special-case handler for it")
    return pl.col("season").cast(pl.Int64, strict=False)


def _try_legacy(table: str, season: int, legacy_pbp: bool = False) -> pl.DataFrame | None:
    """Serve a season from Phase 0's flat legacy cache if it's actually covered there.

    Returns None (meaning: not covered, go fetch) rather than an empty frame when the
    legacy cache simply doesn't contain that season — as opposed to a season that is
    genuinely, documentedly empty (KNOWN_EMPTY), which is returned as-is.
    """
    if legacy_pbp:
        p = _legacy_pbp_path(season)
        if not p.exists():
            return None
        return pl.read_parquet(p)

    flat = _legacy_flat_path(table)
    if not flat.exists():
        return None
    df = _prepare_for_cache(table, pl.read_parquet(flat))
    key = _season_filter_key(table, df)
    season_df = df.filter(key == season)
    if season_df.height == 0 and season not in KNOWN_EMPTY.get(table, set()):
        return None
    return season_df


def _is_transient(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return isinstance(exc, (ConnectionError, TimeoutError))


def _with_retry(fn: Callable[[], pl.DataFrame], max_attempts: int = 4, base_delay: float = 1.0) -> pl.DataFrame:
    """Exponential backoff on 429/5xx only. A ValueError (e.g. an out-of-range season)
    or any other non-transient error is never retried and never swallowed."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient(exc) or attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            logger.warning(
                "nflverse fetch failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


def current_nfl_season(today: datetime | None = None) -> int:
    """The season in progress: a season runs September to February, so before March the
    current season is last year's."""
    today = today or datetime.now(UTC)
    return today.year if today.month >= 3 else today.year - 1


def _load_season_partitioned(
    table: str,
    seasons: Sequence[int],
    fetch_fn: Callable[[list[int]], pl.DataFrame],
    refresh: bool = False,
    legacy_pbp: bool = False,
) -> pl.DataFrame:
    """Serve each season from the cache, pulling from the network when:

    - the season is the **current one** (``current_nfl_season``), every time — its data
      changes every week. It used to be pulled once and never again unless the user
      remembered ``--refresh``, so ``make ingest`` reported success while serving last
      week's injuries (AUDIT.md H6);
    - ``refresh`` is set — and then from the **network**, not the Phase-0 flat snapshot,
      which ``--refresh`` used to re-serve while claiming a re-pull (F2);
    - the season has no cache yet (the snapshot is a valid source for a finished one).

    If a re-pull of an already-cached season fails, the cached copy is served with an
    error logged; the board's "data as of" block shows how old it is.
    """
    live = current_nfl_season()
    missing: list[int] = []
    for s in seasons:
        path = _season_path(table, s)
        must_pull = refresh or s >= live
        if path.exists() and not must_pull:
            continue
        if not must_pull:
            legacy_df = _try_legacy(table, s, legacy_pbp=legacy_pbp)
            if legacy_df is not None:
                _assert_nonempty(legacy_df, table, s)
                legacy_df.write_parquet(path)
                continue
        missing.append(s)

    if missing:
        logger.info("nflverse.%s: pulling seasons %s from network", table, missing)
        try:
            raw = _with_retry(lambda: fetch_fn(missing))
        except Exception as exc:
            # A declared-lagging table that the library says has no data for these
            # seasons yet is skipped, loudly. Every other failure still propagates.
            if table in LAGGING_TABLES and _is_season_coverage_error(exc):
                logger.warning(
                    "nflverse.%s: seasons %s not published yet (%s) — skipping. "
                    "Reason this is safe: %s",
                    table, missing, exc, LAGGING_TABLES[table],
                )
                seasons = [s for s in seasons if s not in missing]
                if not seasons:
                    return pl.DataFrame()
                return pl.concat(
                    [pl.read_parquet(_season_path(table, s)) for s in seasons],
                    how="diagonal_relaxed",
                )
            if all(_season_path(table, s).exists() for s in missing):
                logger.error(
                    "nflverse.%s: re-pull of seasons %s failed (%s) — serving the cached copy, "
                    "which may be stale", table, missing, exc,
                )
                return pl.concat([pl.read_parquet(_season_path(table, s)) for s in seasons], how="diagonal_relaxed")
            raise
        raw = _prepare_for_cache(table, raw)
        raw = raw.with_columns(_season_filter_key(table, raw).alias("_season_key"))
        for s in missing:
            season_df = raw.filter(pl.col("_season_key") == s).drop("_season_key")
            _assert_nonempty(season_df, table, s)
            season_df.write_parquet(_season_path(table, s))

    frames = [pl.read_parquet(_season_path(table, s)) for s in seasons]
    return pl.concat(frames, how="diagonal_relaxed")


def _per_season_counts(df: pl.DataFrame, season_col: str = "season") -> dict[int, int]:
    # A genuinely empty frame summarizes to {} — this is the LAGGING_TABLES skip path
    # (a table with no data published for the requested seasons yet). A frame that has
    # rows but no season column is still an error: that would be a real schema break.
    if df.height == 0:
        return {}
    if season_col not in df.columns:
        raise KeyError(f"no '{season_col}' column present to summarize by")
    d = df.with_columns(pl.col(season_col).cast(pl.Int64, strict=False))
    counts = d.group_by(season_col).len()
    return {int(r[season_col]): int(r["len"]) for r in counts.iter_rows(named=True)}


# --- fetch functions, one per table, each a thin wrapper over a verified signature ---


def _fetch_player_stats(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_player_stats(seasons, summary_level="week")


def _fetch_pbp(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_pbp(seasons)


def _fetch_snap_counts(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_snap_counts(seasons)


def _fetch_participation(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_participation(seasons)


def _fetch_injuries(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_injuries(seasons)


def _fetch_schedules(seasons: list[int]) -> pl.DataFrame:
    # load_schedules defaults to seasons=True (ALL seasons ever, 1999-2026) unlike
    # every other loader here, which defaults to current-season-only. Always pass
    # seasons explicitly so the per-season assertions mean what they claim.
    return nfl.load_schedules(seasons)


def _fetch_rosters(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_rosters(seasons)


def _fetch_rosters_weekly(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_rosters_weekly(seasons)


def _fetch_depth_charts(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_depth_charts(seasons)


def _fetch_ff_opportunity(seasons: list[int]) -> pl.DataFrame:
    return nfl.load_ff_opportunity(seasons, stat_type="weekly")


# --- public loaders --------------------------------------------------------------


def load_player_stats(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    return _load_season_partitioned("player_stats", seasons, _fetch_player_stats, refresh=refresh)


def load_pbp(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    return _load_season_partitioned(
        "pbp", seasons, _fetch_pbp, refresh=refresh, legacy_pbp=True
    )


def load_snap_counts(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    """D-0008: season 2012 returns 0 rows with no error (KNOWN_EMPTY); seasons before
    2012 raise ``ValueError`` from nflreadpy itself and are never caught here."""
    return _load_season_partitioned("snap_counts", seasons, _fetch_snap_counts, refresh=refresh)


def load_participation(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    """Play-level, not player-level (D-0005). ``route`` here is the charted route of
    the pass play's target; do not build a route-participation feature from it as-is."""
    return _load_season_partitioned("participation", seasons, _fetch_participation, refresh=refresh)


def load_injuries(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    """Raw cache keeps season/week as pulled (Float64) — D-0009 casting happens
    explicitly at the warehouse view layer, not silently here.

    ``date_modified`` is the only real "when was this designation knowable" timestamp.
    It is fully populated 2016-2024 and absent for 2025-2026 upstream; every signal then
    falls back to kickoff-4d, which makes the ``observed_at < kickoff`` guarantee
    synthetic for those seasons. That is warned about here rather than discovered by an
    audit (AUDIT.md A7/D3)."""
    df = _load_season_partitioned("injuries", seasons, _fetch_injuries, refresh=refresh)
    if df.height:
        if "date_modified" not in df.columns:
            logger.warning("nflverse.injuries: no date_modified column at all — observed_at falls back to kickoff-4d")
        else:
            by = df.group_by(pl.col("season").cast(pl.Int64)).agg(pl.col("date_modified").is_not_null().mean().alias("f"))
            empty = sorted(int(r["season"]) for r in by.iter_rows(named=True) if r["f"] == 0)
            if empty:
                logger.warning(
                    "nflverse.injuries: date_modified is null for every row of seasons %s — "
                    "observed_at falls back to kickoff-4d there", empty,
                )
    return df


def load_schedules(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    return _load_season_partitioned("schedules", seasons, _fetch_schedules, refresh=refresh)


def load_rosters(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    return _load_season_partitioned("rosters", seasons, _fetch_rosters, refresh=refresh)


def load_rosters_weekly(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    return _load_season_partitioned("rosters_weekly", seasons, _fetch_rosters_weekly, refresh=refresh)


def load_ff_opportunity(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    """Expected-points (``*_exp``) columns only — no red-zone columns. Red-zone touches
    must come from ``load_pbp`` via ``yardline_100``, never from this table."""
    return _load_season_partitioned("ff_opportunity", seasons, _fetch_ff_opportunity, refresh=refresh)


def load_depth_charts_historical(seasons: Sequence[int], refresh: bool = False) -> pl.DataFrame:
    """The season/week-tagged historical portion only (D-0004). Season 2025 is
    KNOWN_EMPTY here by design — the tagged schema has zero 2025 rows. **Excluded from
    the model entirely**; this exists for weekly-report bookkeeping only, never as a
    training feature."""
    # The tagged history ends at 2024 (D-0004). A pull for a later season returns only
    # the untagged live-tracker block, which has no `season` column at all, so it is
    # skipped here rather than allowed to fail downstream on a missing column. Safe for
    # the same reason 2025 is KNOWN_EMPTY: nothing in the model reads this table.
    covered = [s for s in seasons if s <= DEPTH_CHARTS_HISTORY_THROUGH]
    skipped = [s for s in seasons if s not in covered]
    if skipped:
        logger.warning(
            "nflverse.depth_charts: seasons %s are past the tagged history (ends %d) — "
            "skipping. Excluded from the model regardless (D-0004).",
            skipped, DEPTH_CHARTS_HISTORY_THROUGH,
        )
    if not covered:
        return pl.DataFrame()
    df = _load_season_partitioned("depth_charts", covered, _fetch_depth_charts, refresh=refresh)
    return df.filter(pl.col("season").is_not_null())


def load_depth_charts_live(refresh: bool = False) -> pl.DataFrame:
    """The untagged, ``dt``-keyed live depth-chart tracker feed (F1). Current-state
    only — there is no season/week to join here, and it must never be blended with
    ``load_depth_charts_historical`` (D-0004)."""
    path = RAW_DIR / "depth_charts_live.parquet"
    if not refresh and path.exists():
        return pl.read_parquet(path)

    legacy = _legacy_flat_path("depth_charts")
    if not refresh and legacy.exists():
        raw = pl.read_parquet(legacy)
    else:
        raw = _with_retry(lambda: nfl.load_depth_charts(True))

    live = raw.filter(pl.col("season").is_null())
    if live.height == 0:
        raise EmptyResultError(
            "depth_charts live-tracker block returned 0 rows — expected a nonzero "
            "untagged live feed (F1); this is not a documented gap."
        )
    live = live.with_columns(pl.lit(_now_utc()).alias("fetched_at"))
    live.write_parquet(path)
    return live


def load_players(refresh: bool = False) -> pl.DataFrame:
    path = RAW_DIR / "players.parquet"
    if not refresh and path.exists():
        df = pl.read_parquet(path)
    else:
        df = _with_retry(lambda: nfl.load_players())
        df.write_parquet(path)
    if df.height == 0:
        raise EmptyResultError("players: 0 rows — the crosswalk table should never be empty")
    return df


def assert_snap_crosswalk(
    snap_counts: pl.DataFrame,
    players: pl.DataFrame,
    min_rate: float = SNAP_CROSSWALK_MIN_RATE,
) -> float:
    """D-0010: ``snap_counts`` keys on ``pfr_player_id``, not ``gsis_id``. It resolves
    through ``players.pfr_id``. Measured baseline (2016-2025): 99.92% (116 unmatched of
    101,426 offensive-snap rows). Snap share is a Tier-1 feature; a silent join drop
    here would hollow out the model while every aggregate metric still looked healthy —
    so this asserts the rate and fails loudly on degradation rather than assuming it."""
    offense = snap_counts.filter(pl.col("offense_snaps") > 0)
    total = offense.height
    if total == 0:
        raise EmptyResultError("assert_snap_crosswalk: no offensive-snap rows to check")

    matched = offense.join(
        players.select("pfr_id").drop_nulls().unique(),
        left_on="pfr_player_id",
        right_on="pfr_id",
        how="inner",
    ).height
    rate = matched / total
    if rate < min_rate:
        raise CrosswalkError(
            f"snap_counts -> players.pfr_id crosswalk degraded to {rate:.4%} "
            f"(floor {min_rate:.4%}, measured baseline 99.92%, D-0010). Refusing to "
            f"proceed silently — snap share is a Tier-1 feature."
        )
    return rate


def ingest_all(seasons: Sequence[int], refresh: bool = False) -> dict:
    """Pull (or serve from cache) every nflverse table this project needs, for every
    requested season, asserting non-empty per season and the snap-count crosswalk rate.
    Returns a summary dict of per-table, per-season row counts for reporting."""
    seasons = sorted({int(s) for s in seasons})
    tables: dict[str, object] = {}

    player_stats = load_player_stats(seasons, refresh=refresh)
    tables["player_stats"] = _per_season_counts(player_stats)

    pbp = load_pbp(seasons, refresh=refresh)
    tables["pbp"] = _per_season_counts(pbp)

    snap_counts = load_snap_counts(seasons, refresh=refresh)
    tables["snap_counts"] = _per_season_counts(snap_counts)

    participation = load_participation(seasons, refresh=refresh)
    tables["participation"] = _per_season_counts(participation)

    injuries = load_injuries(seasons, refresh=refresh)
    tables["injuries"] = _per_season_counts(injuries)

    schedules = load_schedules(seasons, refresh=refresh)
    tables["schedules"] = _per_season_counts(schedules)

    rosters = load_rosters(seasons, refresh=refresh)
    tables["rosters"] = _per_season_counts(rosters)

    rosters_weekly = load_rosters_weekly(seasons, refresh=refresh)
    tables["rosters_weekly"] = _per_season_counts(rosters_weekly)

    depth_charts_hist = load_depth_charts_historical(seasons, refresh=refresh)
    tables["depth_charts_historical"] = _per_season_counts(depth_charts_hist)

    depth_charts_live = load_depth_charts_live(refresh=refresh)
    tables["depth_charts_live"] = {"rows": depth_charts_live.height}

    ff_opportunity = load_ff_opportunity(seasons, refresh=refresh)
    tables["ff_opportunity"] = _per_season_counts(ff_opportunity)

    players = load_players(refresh=refresh)
    tables["players"] = {"rows": players.height}

    crosswalk_rate = assert_snap_crosswalk(snap_counts, players)

    return {
        "seasons": seasons,
        "tables": tables,
        "snap_crosswalk_rate": crosswalk_rate,
    }
