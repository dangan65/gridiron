"""Orchestrates Family 1-4 into one ``features`` archive, keyed
``(season, week, player_id)`` per ``contracts/features.md``.

Mirrors ``signals/build.py``'s shape: every family is fit/joined over the **full**
warehouse history (``[lo, hi]``, the full range present in ``rosters_weekly``) so a
trailing window near the start of a *requested* season still sees real prior-season
data when it exists — the same walk-forward precedent ``signals/*.py`` already
established — and only the requested ``seasons`` are written out, one Parquet file
per season at ``data/derived/features/{season}.parquet``, matching Phase 2's
partitioning convention exactly.
"""

from __future__ import annotations

import logging

import duckdb
import polars as pl

from gridiron.features import availability as feat_availability
from gridiron.features import environment as feat_environment
from gridiron.features import opportunity as feat_opportunity
from gridiron.features.schema import finalize
from gridiron.ingest import warehouse as warehouse_mod
from gridiron.paths import FEATURES_DIR

logger = logging.getLogger("gridiron.features.build")


def _full_history_range(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    lo, hi = con.execute("SELECT MIN(season), MAX(season) FROM rosters_weekly").fetchone()
    return int(lo), int(hi)


def build_features_table(con: duckdb.DuckDBPyConnection, lo: int, hi: int) -> pl.DataFrame:
    """The full join, every requested season's worth. Returns the finalized,
    schema-conformant frame — callers slice by season before writing."""
    opp_eff = feat_opportunity.build_opportunity_efficiency(con, lo, hi)
    env_team = feat_environment.build_environment_team(con, lo, hi).drop("opponent_team")
    opp_rank = feat_environment.build_opp_pos_rank(con, lo, hi).rename(
        {"defteam": "opponent_team", "opp_pos_rank_L4": "_opp_pos_rank_L4"}
    )
    avail = feat_availability.build_availability(con, lo, hi)

    out = opp_eff.join(env_team, on=["season", "week", "team"], how="left")
    out = out.join(
        opp_rank, on=["season", "week", "opponent_team", "position"], how="left"
    ).rename({"_opp_pos_rank_L4": "opp_pos_rank_L4"})
    out = out.join(avail, on=["season", "week", "player_id"], how="left")

    out = finalize(out)

    dupes = out.group_by(["season", "week", "player_id"]).len().filter(pl.col("len") > 1)
    if dupes.height > 0:
        raise ValueError(
            f"features table grain violated: {dupes.height} (season, week, player_id) "
            f"keys have more than one row. This is a join fan-out bug, not real data."
        )

    return out


def build_features(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> dict:
    lo, hi = _full_history_range(con)
    full = build_features_table(con, lo, hi)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    per_season_counts: dict[int, int] = {}
    per_season_null_rates: dict[int, dict[str, float]] = {}

    for s in seasons:
        season_df = full.filter(pl.col("season") == s)
        if season_df.height == 0:
            # No KNOWN_EMPTY table for this warehouse (2016-2025 has snap_counts,
            # rosters_weekly, and schedules coverage throughout — Phase 0/1's own
            # documented gaps are all pre-2016 or depth-chart-only, neither of which
            # this table depends on). An empty season here is therefore always a bug
            # (a coverage regression or a join that silently emptied), never a
            # documented gap — fail loud rather than cache a silently empty file.
            raise ValueError(
                f"features build for season {s} returned 0 rows and this is not a "
                f"documented gap. Refusing to write an empty features file."
            )
        path = FEATURES_DIR / f"{s}.parquet"
        season_df.write_parquet(path)
        per_season_counts[s] = season_df.height
        if season_df.height > 0:
            nc = season_df.null_count()
            per_season_null_rates[s] = {
                c: round(nc[c][0] / season_df.height, 4) for c in season_df.columns
            }
        else:
            per_season_null_rates[s] = {}

    warehouse_mod.register_views(con)

    return {
        "seasons": seasons,
        "per_season_row_counts": per_season_counts,
        "per_season_null_rates": per_season_null_rates,
        "n_columns": full.width,
    }
