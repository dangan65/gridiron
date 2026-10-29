"""Start/sit and league scoring (new 2026-10-15)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gridiron.fantasy import scoring
from gridiron.fantasy import startsit as ss
from gridiron.fantasy.roster import MappedRoster


class _Pred:
    """E[X | plays] proportional to a per-player 'talent' number."""

    def __init__(self, talent):
        self.talent = talent

    def predict_active_mean(self, df, target):
        scale = {"receptions": 0.1, "receiving_yards": 1.0, "rushing_yards": 0.5}[target]
        return np.array([self.talent[p] * scale for p in df["player_id"]], dtype=float)


def _features(rows):
    return pl.DataFrame([{"player_id": pid, "position": pos, "team": "DET", "opponent_team": "GB",
                          "p_active": pa, "report_status": st, "rz20_touches_L3": 1.0, "rz10_touches_L3": 0.5}
                         for pid, pos, pa, st in rows])


def _roster():
    m = MappedRoster(platform="espn", team_name="Mine")
    m.matched = [
        {"name": "QB One", "position": "QB", "slot": "QB", "gsis_id": "q1"},
        {"name": "RB Star", "position": "RB", "slot": "RB", "gsis_id": "r1"},
        {"name": "RB Hurt", "position": "RB", "slot": "RB", "gsis_id": "r2"},
        {"name": "WR Good", "position": "WR", "slot": "WR", "gsis_id": "w1"},
        {"name": "WR Bench", "position": "WR", "slot": "BE", "gsis_id": "w2"},
        {"name": "TE One", "position": "TE", "slot": "FLEX", "gsis_id": "t1"},
        {"name": "RB IR", "position": "RB", "slot": "IR", "gsis_id": "r3"},
    ]
    m.unmatched = [{"name": "Kicker", "position": "K", "slot": "K"}]
    return m


def test_lineup_benches_the_likely_inactive_and_never_touches_qb_or_k():
    feats = _features([("q1", "QB", 0.95, None), ("r1", "RB", 0.95, None), ("r2", "RB", 0.05, "Out"),
                       ("w1", "WR", 0.9, None), ("w2", "WR", 0.9, None), ("t1", "TE", 0.9, None),
                       ("r3", "RB", 0.9, None)])
    pred = _Pred({"q1": 99.0, "r1": 80.0, "r2": 90.0, "w1": 70.0, "w2": 60.0, "t1": 20.0, "r3": 200.0})
    scored = ss.score_players(_roster(), feats, pred, scoring.default_rules("test"), {})
    res = ss.recommend(_roster(), scored)
    by_slot = [(r["slot"], (r["pick"] or {}).get("name")) for r in res.rows]
    assert ("QB", "QB One") in by_slot and ("K", "Kicker") in by_slot  # kept, not compared
    starters = {name for _, name in by_slot}
    assert "RB IR" not in starters, "an IR player was started"
    # Only two non-IR RBs for two RB slots: the Out one is forced, and must be flagged.
    hurt = next(r for r in res.rows if (r["pick"] or {}).get("name") == "RB Hurt")
    assert "listed Out" in hurt["note"]
    assert "WR Bench" in starters  # beats the TE in FLEX on expected points
    assert any("passing is not modelled" in r["note"] for r in res.rows if r["slot"] == "QB")


def test_espn_scoring_is_read_from_league_settings_and_missing_items_are_named():
    payload = {"settings": {"scoringSettings": {"scoringItems": [
        {"statId": 53, "points": 1.0}, {"statId": 42, "points": 0.1}, {"statId": 24, "points": 0.1},
        {"statId": 25, "points": 6.0},
    ]}}}
    rules = scoring.parse_espn_scoring(payload)
    assert rules.from_league and rules.points["reception"] == 1.0
    assert rules.points["rec_td"] == 0.0 and any("rec_td" in n for n in rules.notes)


def test_unreadable_rules_fall_back_to_a_labelled_default():
    assert scoring.parse_espn_scoring({"settings": {}}) is None
    rules = scoring.default_rules("ESPN settings carried no recognised scoring items")
    assert not rules.from_league and rules.label().startswith("DEFAULT half-PPR")


def test_missing_credentials_mean_default_rules_not_a_crash(monkeypatch):
    from gridiron.fantasy import credentials

    def nope(platform):
        raise credentials.CredentialsUnavailable(f"{platform}: no credentials found")

    monkeypatch.setattr(scoring, "load", nope)
    for plat in ("espn", "cbs"):
        r = scoring.league_rules(plat)
        assert not r.from_league and "no credentials" in r.source


def test_cbs_rules_failure_names_the_deprecation(monkeypatch):
    from gridiron.fantasy import credentials

    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("gone")

    monkeypatch.setattr(scoring.httpx, "get", boom)
    creds = credentials.Credentials(platform="cbs", league_id="1", season=2026, secrets={"access_token": "x"})
    r = scoring.cbs_rules(creds)
    assert not r.from_league and "deprecated" in r.source.lower()


def test_td_estimate_is_non_negative_and_labelled(con=None):
    from gridiron.fantasy import td_estimate

    df = _features([("a", "RB", 0.9, None)])
    assert td_estimate.estimate({"RB": (-5.0, 0.0, 0.0)}, df)[0] == 0.0
    assert "unvalidated" in td_estimate.LABEL.lower()


def test_out_player_is_benched_when_a_healthy_alternative_exists():
    m = _roster()
    m.matched.append({"name": "RB Healthy", "position": "RB", "slot": "BE", "gsis_id": "r4"})
    feats = _features([("q1", "QB", 0.95, None), ("r1", "RB", 0.95, None), ("r2", "RB", 0.05, "Out"),
                       ("w1", "WR", 0.9, None), ("w2", "WR", 0.9, None), ("t1", "TE", 0.9, None),
                       ("r3", "RB", 0.9, None), ("r4", "RB", 0.9, None)])
    pred = _Pred({"q1": 99.0, "r1": 80.0, "r2": 90.0, "w1": 70.0, "w2": 60.0, "t1": 20.0, "r3": 200.0, "r4": 30.0})
    res = ss.recommend(m, ss.score_players(m, feats, pred, scoring.default_rules("test"), {}))
    starters = {(r["pick"] or {}).get("name") for r in res.rows}
    assert "RB Hurt" not in starters and "RB Healthy" in starters
