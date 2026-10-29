"""Start/sit: the best lineup from your own roster, by this model's projections.

**What is compared.** RB, WR and TE slots (and flex slots that take them), using each
player's expected fantasy points under *your league's* scoring rules (``scoring.py``):

    expected = P(active) x [ yards/receptions if he plays (calibrated model)
                             + TDs if he plays (UNVALIDATED estimate, td_estimate.py) ]

**What is not compared, and is labelled as such:** QB (the model has no passing
projection — a QB's rushing alone would rank him absurdly), K and D/ST (not modelled),
and any slot type this code does not recognise. Those slots keep whoever you have there.

**Slot counts** are read from your current lineup: a starting slot you have left empty is
not seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from gridiron.fantasy import td_estimate
from gridiron.fantasy.roster import MappedRoster
from gridiron.fantasy.scoring import ScoringRules

BENCH = {"BE", "IR"}
#: Compared slots -> eligible positions, filled in this order (narrow before flex).
COMPARED = {
    "RB": {"RB"}, "WR": {"WR"}, "TE": {"TE"},
    "RB/WR": {"RB", "WR"}, "WR/TE": {"WR", "TE"}, "FLEX": {"RB", "WR", "TE"},
}
_NOT_COMPARED_REASON = {
    "QB": "not compared — passing is not modelled",
    "OP": "not compared — superflex can hold a QB, and passing is not modelled",
    "K": "not compared — kickers are not modelled",
    "D/ST": "not compared — defenses are not modelled",
}


@dataclass
class StartSit:
    rows: list[dict]
    bench: list[dict]
    notes: list[str] = field(default_factory=list)


def score_players(mapped: MappedRoster, features: pl.DataFrame, predictor, rules: ScoringRules,
                  td_coefs: dict) -> pl.DataFrame:
    """One row per matched player with ``pts_if_plays`` and ``expected_pts``."""
    sub = features.filter(pl.col("player_id").is_in(mapped.gsis_ids))
    if sub.height == 0:
        return pl.DataFrame()
    p = rules.points
    rec = predictor.predict_active_mean(sub, "receptions")
    rec_yd = predictor.predict_active_mean(sub, "receiving_yards")
    rush_yd = predictor.predict_active_mean(sub, "rushing_yards")
    tds = td_estimate.estimate(td_coefs, sub)
    td_pts = 0.5 * (p["rush_td"] + p["rec_td"])  # the estimate does not split rush/rec
    yard_pts = rec * p["reception"] + rec_yd * p["rec_yd"] + rush_yd * p["rush_yd"]
    pts = yard_pts + tds * td_pts
    pa = sub["p_active"].fill_null(0.0).to_numpy()
    return sub.select(["player_id", "position", "team", "opponent_team", "p_active", "report_status"]).with_columns(
        pl.Series("receptions", rec), pl.Series("receiving_yards", rec_yd), pl.Series("rushing_yards", rush_yd),
        pl.Series("td_est", tds), pl.Series("yard_pts", yard_pts), pl.Series("pts_if_plays", pts),
        pl.Series("expected_pts", np.where(np.isnan(pa), 0.0, pa) * pts),
    )


def recommend(mapped: MappedRoster, scored: pl.DataFrame) -> StartSit:
    players = [{**m, "matched": True} for m in mapped.matched] + [{**u, "matched": False} for u in mapped.unmatched]
    by_id = {r["player_id"]: r for r in scored.iter_rows(named=True)} if scored.height else {}
    for pl_ in players:
        pl_["proj"] = by_id.get(pl_.get("gsis_id"))

    starters = [pl_ for pl_ in players if pl_.get("slot") not in BENCH]
    slots = [pl_.get("slot") or "?" for pl_ in starters]
    notes = ["slot counts read from your current lineup; an empty starting slot is not seen"]

    pool = [pl_ for pl_ in players if pl_.get("slot") != "IR" and pl_["proj"] is not None]
    pool.sort(key=lambda r: -r["proj"]["expected_pts"])
    used: set[str] = set()
    rows: list[dict] = []
    order = sorted(range(len(slots)), key=lambda i: list(COMPARED).index(slots[i]) if slots[i] in COMPARED else -1)
    assigned: dict[int, dict] = {}
    for i in order:
        slot = slots[i]
        current = starters[i]
        if slot not in COMPARED:
            assigned[i] = {"slot": slot, "pick": current, "current": current,
                           "note": _NOT_COMPARED_REASON.get(slot, f"not compared — slot type {slot!r} not recognised")}
            continue
        pick = next((c for c in pool if c["gsis_id"] not in used and (c.get("position") in COMPARED[slot])), None)
        note = ""
        if pick is not None:
            used.add(pick["gsis_id"])
            status = (pick.get("proj") or {}).get("report_status")
            if status in ("Out", "Doubtful"):
                note = f"listed {status} — no healthier eligible player on your roster; check waivers"
        else:
            note = "no eligible player on your roster"
        assigned[i] = {"slot": slot, "pick": pick, "current": current, "note": note}
    # A change is a player who starts and currently sits — not two starters trading
    # slots (RB <-> FLEX), which used to show as two "START instead of" arrows.
    current_starters = {st.get("name") for st in starters}
    for i in range(len(slots)):
        a = assigned[i]
        a["change"] = a["pick"] is not None and a["pick"].get("name") not in current_starters
        a["replaces"] = None
        rows.append(a)
    benched = [n for n in current_starters
               if n not in {(r["pick"] or {}).get("name") for r in rows}
               and any(r["slot"] in COMPARED and (r["current"] or {}).get("name") == n for r in rows)]
    for r, out in zip([r for r in rows if r["change"]], benched):
        r["replaces"] = out
    picked = {r["pick"].get("name") for r in rows if r["pick"] is not None}
    bench = [pl_ for pl_ in players if pl_.get("name") not in picked]
    unmodelled = [u.get("name") for u in mapped.unmatched if u.get("position") not in ("K", "D/ST")]
    if unmodelled:
        notes.append("no projection (name not matched to the warehouse): " + ", ".join(map(str, unmodelled)))
    no_game = [m.get("name") for m in mapped.matched if by_id.get(m["gsis_id"]) is None]
    if no_game:
        notes.append("not projected this week (bye, or no active roster row): " + ", ".join(map(str, no_game)))
    return StartSit(rows=rows, bench=bench, notes=notes)
