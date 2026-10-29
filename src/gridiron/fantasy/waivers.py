"""Waiver Central — who is available, and whether this model disagrees with consensus.

## What makes this worth building rather than reading FantasyPros

FantasyPros tells you what ~100 experts think. This project tells you what the
play-by-play says, with a measured track record attached. **Neither can produce the
interesting column on its own: disagreement.**

A player the model likes and consensus does not is the only kind of waiver claim that can
beat the room, because everything consensus already likes is already rostered. That is
what ``edge_vs_consensus`` is for.

## The honesty constraints this inherits

- ECR is **display and decision support, never a trained feature** (see
  ``ingest/rankings.py``). It is human opinion published near kickoff with no leak-safe
  archive, so D-0006 applies exactly as it does to news.
- The projection used is the **conditional** one — "what he does if he plays" (A0) — with
  ``P(active)`` shown separately, because that is the question a waiver claim asks.
- **TE receptions below t=2.5 is excluded from pricing by ruling (D-0036)** and is not
  used to rank a tight end here.
- Availability is roster percentage from the consensus feed, not a read of the user's
  actual league. A player at 40% rostered is *probably* free in a 12-team league and
  might not be; the real league roster is the authority when it is connected.
"""

from __future__ import annotations

from datetime import date

import duckdb
import polars as pl

from gridiron.fantasy.roster import match_key, normalize_team
from gridiron.ingest import rankings as rk

#: Roster percentage at or below which a player is treated as plausibly available.
DEFAULT_AVAILABLE_BELOW = 60.0

#: Fantasy points per unit, half-PPR. Used only to put three targets on one scale for
#: ranking — it is not a scoring projection and is not presented as one.
_PTS = {"receiving_yards": 0.1, "rushing_yards": 0.1, "receptions": 0.5}


def _consensus(season: int) -> pl.DataFrame:
    df = rk.latest()
    if df.height == 0:
        return df
    return df.with_columns([
        pl.col("player_name").map_elements(match_key, return_dtype=pl.Utf8).alias("_nkey"),
        pl.col("team").map_elements(normalize_team, return_dtype=pl.Utf8).alias("_tkey"),
    ])


def build(
    con: duckdb.DuckDBPyConnection,
    season: int,
    week: int,
    predictor,
    rostered_gsis: set[str] | None = None,
    available_below: float = DEFAULT_AVAILABLE_BELOW,
    top_n: int = 50,
    rules=None,
    td_coefs: dict | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Rank plausibly-available players by this model's projection.

    ``rostered_gsis`` is the set already on *your* roster (from the connected league), so
    your own players are excluded from a waiver list. Returns ``(table, notes)`` where
    notes explain anything the caller should show the reader rather than swallow.
    """
    notes: list[str] = []
    feats = con.execute(
        "SELECT * FROM features WHERE season = ? AND week = ?", [season, week]
    ).pl()
    if feats.height == 0:
        return pl.DataFrame(), [f"no feature rows for {season} week {week}"]

    names = con.execute("SELECT gsis_id AS player_id, display_name FROM players").pl()
    feats = feats.join(names, on="player_id", how="left")

    cons = _consensus(season)
    if cons.height == 0:
        notes.append(
            "no expert consensus archived — run `gridiron rankings` to pull it. "
            "Ranking proceeds on model projection alone, with no consensus comparison."
        )
    else:
        # The newest scrape is used whatever its age; say how old it is (AUDIT.md E15).
        scraped = str(cons["scrape_date"].max())
        notes.append(f"expert consensus as scraped {scraped}")
        try:
            age = (date.today() - date.fromisoformat(scraped[:10])).days
            if age > 6:
                notes.append(f"consensus is {age} days old — run `gridiron rankings` for this week's")
        except ValueError:
            notes.append("consensus scrape date unreadable — its age is unknown")

    # Model projections: E[X | he plays], three targets on one half-PPR scale purely so
    # a WR and an RB can be compared in one list.
    proj = feats.with_columns([
        pl.Series(t, predictor.predict_active_mean(feats, t)) for t in _PTS
    ])
    # Scored with the league's own rules when given (scoring.py), else the fixed
    # half-PPR yards/receptions scale above. TDs only when an estimate is supplied, and
    # that estimate is unvalidated (td_estimate.py).
    if rules is not None:
        p = rules.points
        weights = {"receiving_yards": p["rec_yd"], "rushing_yards": p["rush_yd"], "receptions": p["reception"]}
        notes.append(f"scoring: {rules.label()}")
    else:
        weights = dict(_PTS)
        notes.append("scoring: fixed half-PPR scale for yards and receptions only (no league connected)")
    pts = sum(pl.col(t) * w for t, w in weights.items())
    if td_coefs and rules is not None:
        from gridiron.fantasy import td_estimate

        proj = proj.with_columns(pl.Series("td_est", td_estimate.estimate(td_coefs, proj)))
        pts = pts + pl.col("td_est") * (0.5 * (rules.points["rush_td"] + rules.points["rec_td"]))
        notes.append(f"includes {td_estimate.LABEL}")
    proj = proj.with_columns(pts.alias("model_pts"))

    if cons.height:
        proj = proj.with_columns([
            pl.col("display_name").map_elements(match_key, return_dtype=pl.Utf8).alias("_nkey"),
            pl.col("team").map_elements(normalize_team, return_dtype=pl.Utf8).alias("_tkey"),
        ]).join(
            cons.select(["_nkey", "_tkey", "ecr", "pos_rank", "sd", "best", "worst",
                         "player_owned_avg", "start_sit_grade", "note", "player_ecr_delta"]),
            on=["_nkey", "_tkey"], how="left",
        )
    else:
        for c in ("ecr", "pos_rank", "player_owned_avg", "start_sit_grade", "note"):
            proj = proj.with_columns(pl.lit(None).alias(c))

    if rostered_gsis:
        proj = proj.filter(~pl.col("player_id").is_in(list(rostered_gsis)))

    # Availability requires a KNOWN roster percentage at or below the threshold.
    # Treating unknown as available was a real defect: a failed name join left Ja'Marr
    # Chase with a null ownership and he was offered as a waiver pickup. An unmatched
    # player is unknown, not free, and the honest default for unknown is to exclude and
    # say how many were excluded.
    unknown = proj.filter(pl.col("player_owned_avg").is_null()).height
    if unknown:
        notes.append(
            f"{unknown} players had no consensus match and were excluded — unknown "
            f"ownership is not evidence of availability."
        )
    avail = proj.filter(
        pl.col("player_owned_avg").is_not_null() & (pl.col("player_owned_avg") <= available_below)
    )
    if avail.height == 0:
        return pl.DataFrame(), notes + ["no players under the availability threshold"]

    # Disagreement: model rank within this pool vs expert rank within the same pool.
    # Comparing ranks rather than raw values keeps it scale-free; ECR is an ordinal.
    ranked = avail.with_columns(pl.col("model_pts").rank(descending=True).alias("model_rank"))
    has_ecr = ranked.filter(pl.col("ecr").is_not_null())
    if has_ecr.height:
        ranked = ranked.with_columns(
            pl.when(pl.col("ecr").is_not_null())
            .then(pl.col("ecr").rank())
            .otherwise(None)
            .alias("consensus_rank")
        ).with_columns(
            (pl.col("consensus_rank") - pl.col("model_rank")).alias("edge_vs_consensus")
        )
    else:
        ranked = ranked.with_columns([
            pl.lit(None).alias("consensus_rank"), pl.lit(None).alias("edge_vs_consensus")
        ])
        notes.append("no ECR matched these players — disagreement column unavailable")

    out = ranked.sort("model_pts", descending=True).head(top_n).select([
        "player_id", "display_name", "position", "team", "opponent_team",
        "model_pts", "receiving_yards", "rushing_yards", "receptions",
        "p_active", "p_used_given_active", "report_status",
        "ecr", "pos_rank", "player_owned_avg", "start_sit_grade",
        "edge_vs_consensus", "note",
    ])
    return out, notes
