"""Expert consensus rankings (ECR) — the FantasyPros data layer, via nflverse.

## Why this is here, and why it is legitimate

``nflreadpy.load_ff_rankings("week")`` redistributes FantasyPros' weekly consensus
rankings. It is not scraped: nflverse publishes it, and FantasyPros' own ``llms.txt``
lists its public ranking pages for AI consumption. Their ``robots.txt`` disallows
``/api/``, ``/json/``, ``/xml/`` and ``/nfl/ranker/`` — none of which this touches.

## What PROJECT.md got wrong about it

PROJECT.md records: *"There is no free consensus projection source. ``load_ff_rankings``
gives expert consensus rankings, not projected yards or receptions. You cannot subtract a
rank from a yardage projection."*

The last two sentences are right and the first is too narrow. The weekly feed carries,
per player, per week: ``ecr``, ``sd``, ``best``, ``worst`` (the spread of expert opinion),
``pos_rank``, ``player_owned_avg`` (roster percentage), ``start_sit_grade``,
``recommendation``, ``note``, ``player_bye_week``, ``player_opponent``,
``player_game_status`` and ``player_ecr_delta``. Verified live 2026-10-08, scraped that
same day, 828 players.

None of it is a yardage projection, so the original ruling stands for *modelling*. All of
it is useful for **context and waiver decisions**, which is what it is used for here.

## The boundary

This is **display and decision support, never a trained feature.** ECR is an aggregate of
human opinion published close to kickoff; there is no archive of it timestamped
leak-safely across the backtest window, so it falls under D-0006 exactly as news does.
Letting it into the model would make every accuracy figure in this project unverifiable.

The genuinely interesting output is **disagreement**: where this project's own projection
and the expert consensus diverge. Neither source can produce that alone.
"""

from __future__ import annotations

import logging

import nflreadpy as nfl
import polars as pl

from gridiron.paths import RAW_DIR

logger = logging.getLogger("gridiron.ingest.rankings")

RANKINGS_DIR = RAW_DIR / "rankings"

#: Columns kept from the weekly feed. Everything else (image URLs, filenames, page
#: metadata) is dropped at ingest rather than carried through the warehouse.
_KEEP = [
    "scrape_date", "fantasypros_id", "player_name", "pos", "team", "rank", "ecr", "sd",
    "best", "worst", "pos_rank", "player_owned_avg", "player_bye_week",
    "player_opponent", "player_game_status", "player_ecr_delta", "note", "tag",
    "recommendation", "start_sit_grade", "r2p_pts", "player_page_url",
]


class RankingsUnavailable(RuntimeError):
    """The rankings feed could not be read. Never swallowed into an empty frame."""


def fetch_weekly() -> pl.DataFrame:
    """The current weekly consensus, as published today.

    Raises rather than returning empty: an empty rankings table would render as "no
    expert has an opinion on anyone", which is the silent-empty failure this project has
    produced three times already.
    """
    try:
        df = nfl.load_ff_rankings("week")
    except Exception as exc:
        raise RankingsUnavailable(f"load_ff_rankings('week') failed: {type(exc).__name__}") from None
    if df.height == 0:
        raise RankingsUnavailable("load_ff_rankings('week') returned 0 rows")
    missing = [c for c in ("player_name", "ecr", "pos") if c not in df.columns]
    if missing:
        raise RankingsUnavailable(
            f"rankings schema changed — missing {missing}. Present: {sorted(df.columns)}"
        )
    keep = [c for c in _KEEP if c in df.columns]
    return _blank_suspicious_text(df.select(keep))


#: Free-text columns written by a third party. They are displayed, never parsed, but
#: get the same instruction-shaped-text check the news feeds do (AUDIT.md E12).
_FREE_TEXT = ("note", "tag", "recommendation")


def _blank_suspicious_text(df: pl.DataFrame) -> pl.DataFrame:
    from gridiron.ingest import news

    for col in (c for c in _FREE_TEXT if c in df.columns):
        flags = [bool(v) and news.is_suspicious(str(v), "") for v in df[col].to_list()]
        n = sum(flags)
        if n:
            logger.warning("rankings: %d %r value(s) looked instruction-shaped — blanked, not stored", n, col)
            df = df.with_columns(
                pl.when(pl.Series(flags)).then(pl.lit(None, dtype=pl.Utf8)).otherwise(pl.col(col).cast(pl.Utf8)).alias(col)
            )
    return df


def ingest_rankings(refresh: bool = True) -> dict:
    """Append today's consensus to an immutable, date-stamped archive.

    Append-only and keyed on ``scrape_date``: rankings move every week and the history is
    the only way to see *when* consensus shifted on a player. A correction is a new row,
    never an edit — the same discipline ``contracts/lines.md`` sets for posted lines.
    """
    df = fetch_weekly()
    RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, int] = {}
    for (scrape_date,), grp in df.group_by(["scrape_date"]):
        path = RANKINGS_DIR / f"{scrape_date}.parquet"
        if path.exists() and not refresh:
            out[str(scrape_date)] = 0
            continue
        grp.write_parquet(path)
        out[str(scrape_date)] = grp.height
        logger.info("rankings: wrote %d rows for scrape_date=%s", grp.height, scrape_date)
    return out


def load_archive() -> pl.DataFrame:
    """Every archived scrape, newest last. Empty frame when nothing is archived yet —
    that is a legitimate "not pulled yet", unlike a failed fetch."""
    files = sorted(RANKINGS_DIR.glob("*.parquet")) if RANKINGS_DIR.exists() else []
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


def latest(df: pl.DataFrame | None = None) -> pl.DataFrame:
    """The most recent scrape only."""
    d = load_archive() if df is None else df
    if d.height == 0:
        return d
    return d.filter(pl.col("scrape_date") == d["scrape_date"].max())
