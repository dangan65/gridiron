"""Bring a mapped fantasy roster together with this project's projections."""

from __future__ import annotations

import duckdb
import polars as pl

from gridiron.fantasy import cbs, espn
from gridiron.fantasy.credentials import CredentialsUnavailable, load
from gridiron.fantasy.roster import MappedRoster, map_players

_ADAPTERS = {"espn": espn, "cbs": cbs}


def roster_reference(con: duckdb.DuckDBPyConnection, season: int) -> pl.DataFrame:
    """Name/team/gsis_id for the latest week's rostered skill players."""
    return con.execute(
        """
        SELECT DISTINCT p.gsis_id, p.display_name, r.team
        FROM rosters_weekly r JOIN players p ON p.gsis_id = r.gsis_id
        WHERE r.season = ?
          AND r.week = (SELECT MAX(week) FROM rosters_weekly WHERE season = ?)
          AND r.position IN ('QB','RB','WR','TE') AND r.status IN ('ACT','INA')
        """,
        [season, season],
    ).pl()


def load_roster(
    platform: str, con: duckdb.DuckDBPyConnection, season: int, team_name: str | None = None
) -> tuple[MappedRoster | None, str | None]:
    """``(roster, None)`` on success, ``(None, reason)`` when the platform is unavailable.

    Returning a reason rather than raising lets the board print *why* a section is empty.
    An empty roster with no explanation reads as "you have no players", which is the
    silent-empty failure this project keeps producing.
    """
    adapter = _ADAPTERS.get(platform)
    if adapter is None:
        return None, f"unknown platform {platform!r}"
    try:
        creds = load(platform)
    except CredentialsUnavailable as exc:
        return None, str(exc)
    if creds.season and creds.season != season:
        return None, (
            f"{platform}: .secrets/{platform}.json is for season {creds.season}, "
            f"but the board is for {season}."
        )
    try:
        team = adapter.fetch_my_roster(creds, team_name)
    except Exception as exc:  # adapters raise their own typed, message-safe errors
        return None, f"{type(exc).__name__}: {exc}"
    mapped = map_players(platform, team["team_name"], team["players"], roster_reference(con, season))
    return mapped, None


def project_roster(
    mapped: MappedRoster, features: pl.DataFrame, predictor, targets=("receiving_yards", "rushing_yards", "receptions")
) -> pl.DataFrame:
    """Projections for the mapped players, one row per player.

    Uses the **conditional** projection (A0) — "what he does if he plays" — because that
    is the question a lineup decision asks. ``P(active)`` rides alongside rather than
    being folded in.
    """
    ids = mapped.gsis_ids
    if not ids:
        return pl.DataFrame()
    sub = features.filter(pl.col("player_id").is_in(ids))
    if sub.height == 0:
        return pl.DataFrame()
    slots = {m["gsis_id"]: m.get("slot") for m in mapped.matched}
    cols = {t: predictor.predict_conditional_mean(sub, t) for t in targets}
    out = sub.select(["player_id", "position", "team", "opponent_team", "p_active",
                      "p_used_given_active", "report_status"])
    for t, v in cols.items():
        out = out.with_columns(pl.Series(t, v))
    return out.with_columns(
        pl.col("player_id").replace_strict(slots, default=None).alias("slot")
    )
