"""League scoring rules — read from each league's own settings, never guessed.

Start/sit and waivers score the model's projections with the rules of the league being
managed. When a league's rules cannot be read, the fallback is an explicitly labelled
half-PPR default and the caller is told why — the reader must never see a number scored
under rules they did not choose without being told.

Only the stats this project projects (or roughly estimates) matter here: rushing yards,
receiving yards, receptions, and rushing/receiving touchdowns. Passing, kicking and
defense are not modelled, so their rules are not read.

**Unverified mappings, stated plainly.** No league credentials were on this machine when
this was written, so neither mapping below was checked against a live response:

- ESPN ``scoringSettings.scoringItems[].statId`` → stat: 24 rushing yards, 25 rushing TD,
  42 receiving yards, 43 receiving TD, 53 receptions (the widely used community mapping).
  A league whose response carries none of these IDs falls back to the default.
- CBS: the deprecated v3 API's league rules endpoint (``league/scoring/rules``) may not
  exist any more; any failure falls back with CBS's deprecation named.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import httpx

from gridiron.fantasy import cbs, espn
from gridiron.fantasy.credentials import Credentials, CredentialsUnavailable, load

logger = logging.getLogger("gridiron.fantasy.scoring")

STATS = ("rush_yd", "rec_yd", "reception", "rush_td", "rec_td")

DEFAULT_HALF_PPR = {"rush_yd": 0.1, "rec_yd": 0.1, "reception": 0.5, "rush_td": 6.0, "rec_td": 6.0}

_ESPN_STAT_IDS = {24: "rush_yd", 25: "rush_td", 42: "rec_yd", 43: "rec_td", 53: "reception"}


@dataclass
class ScoringRules:
    points: dict[str, float]
    source: str
    from_league: bool
    notes: list[str] = field(default_factory=list)

    def label(self) -> str:
        p = self.points
        return (
            f"{self.source}: {p['reception']:g}/reception, {p['rec_yd'] * 10:g} per 10 rec yd, "
            f"{p['rush_yd'] * 10:g} per 10 rush yd, {p['rush_td']:g}/rush TD, {p['rec_td']:g}/rec TD"
        )


def default_rules(reason: str) -> ScoringRules:
    return ScoringRules(
        dict(DEFAULT_HALF_PPR),
        f"DEFAULT half-PPR — league rules not used ({reason})",
        from_league=False,
    )


def parse_espn_scoring(payload: dict) -> ScoringRules | None:
    items = (payload.get("settings") or {}).get("scoringSettings", {}).get("scoringItems") or []
    found: dict[str, float] = {}
    for it in items:
        stat = _ESPN_STAT_IDS.get(it.get("statId"))
        if stat is not None and "points" in it:
            found[stat] = float(it["points"])
    if not found:
        return None
    points = {s: found.get(s, 0.0) for s in STATS}
    missing = [s for s in STATS if s not in found]
    notes = [f"not in the league's rules, scored as 0: {', '.join(missing)}"] if missing else []
    return ScoringRules(points, "ESPN league settings (statId mapping unverified live)", True, notes)


def espn_rules(creds: Credentials, timeout: float = 25.0) -> ScoringRules:
    secrets = creds.require("espn_s2", "swid")
    url = f"{espn.BASE}/{creds.season}/segments/0/leagues/{creds.league_id}"
    try:
        r = httpx.get(
            url, params=[("view", "mSettings")],
            cookies={"espn_s2": secrets["espn_s2"], "SWID": secrets["swid"]},
            headers={"User-Agent": "gridiron/0.1 (+local research tool)"},
            timeout=timeout, follow_redirects=True,
        )
        r.raise_for_status()
        rules = parse_espn_scoring(r.json())
    except (httpx.HTTPError, ValueError) as exc:
        return default_rules(f"ESPN settings unreadable: {type(exc).__name__}")
    return rules or default_rules("ESPN settings carried no recognised scoring items")


def cbs_rules(creds: Credentials, timeout: float = 25.0) -> ScoringRules:
    secrets = creds.require("access_token")
    try:
        r = httpx.get(
            f"{cbs.BASE}/league/scoring/rules",
            params={"version": cbs.VERSION, "response_format": "json",
                    "league_id": creds.league_id, "access_token": secrets["access_token"]},
            headers={"User-Agent": "gridiron/0.1 (+local research tool)"},
            timeout=timeout, follow_redirects=True,
        )
        r.raise_for_status()
        r.json()
    except (httpx.HTTPError, ValueError) as exc:
        return default_rules(f"CBS rules unreadable ({type(exc).__name__}); {cbs._DEPRECATION}")
    # The response schema of this endpoint is unknown (deprecated API, never seen live).
    # Rather than guess at field names, say so and use the labelled default.
    return default_rules("CBS rules endpoint answered, but its format is unverified — not parsed")


def league_rules(platform: str) -> ScoringRules:
    try:
        creds = load(platform)
    except CredentialsUnavailable as exc:
        return default_rules(str(exc))
    if platform == "espn":
        return espn_rules(creds)
    if platform == "cbs":
        return cbs_rules(creds)
    return default_rules(f"unknown platform {platform!r}")
