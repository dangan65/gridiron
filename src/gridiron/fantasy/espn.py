"""ESPN private-league adapter. Read-only.

Private leagues need two session cookies, ``espn_s2`` and ``SWID`` (D-0051: the user's own
login, not a purchased key). They authorise the user's **entire ESPN account**, so they
are loaded through ``credentials.py`` and never logged, cached or rendered.

``espn_s2`` rotates on logout and password change, so a 401 here is the expected failure
rather than an exceptional one, and it is reported as "your cookies have expired, refresh
them" instead of a stack trace a reader would mistake for a bug.
"""

from __future__ import annotations

import logging

import httpx

from gridiron.fantasy.credentials import Credentials

logger = logging.getLogger("gridiron.fantasy.espn")

BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons"

#: ESPN lineupSlotId -> readable slot. 20 = bench, 21 = IR.
_SLOTS = {
    0: "QB", 2: "RB", 3: "RB/WR", 4: "WR", 5: "WR/TE", 6: "TE", 7: "OP", 16: "D/ST", 17: "K",
    20: "BE", 21: "IR", 23: "FLEX",
}  # 3/5/7 (RB/WR, WR/TE, OP superflex) from the community mapping — unverified live
_POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "D/ST"}


class ESPNUnavailable(RuntimeError):
    """ESPN could not be read. Message is safe to display; carries no secrets."""


def _team_abbrev(pro_team_id: int, lookup: dict[int, str]) -> str:
    return lookup.get(pro_team_id, "")


def fetch_rosters(creds: Credentials, timeout: float = 25.0) -> list[dict]:
    """Every team's roster in the league, as ``{team_name, owner, players[]}``.

    One call with ``view=mRoster&view=mTeam``; ESPN returns the whole league, so the
    caller picks the user's team rather than this making a second request.
    """
    secrets = creds.require("espn_s2", "swid")
    url = f"{BASE}/{creds.season}/segments/0/leagues/{creds.league_id}"
    try:
        r = httpx.get(
            url,
            params=[("view", "mRoster"), ("view", "mTeam")],
            cookies={"espn_s2": secrets["espn_s2"], "SWID": secrets["swid"]},
            headers={"User-Agent": "gridiron/0.1 (+local research tool)"},
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise ESPNUnavailable(f"ESPN request failed: {type(exc).__name__}") from None

    if r.status_code in (401, 403):
        raise ESPNUnavailable(
            "ESPN rejected the session cookies (HTTP "
            f"{r.status_code}). espn_s2 rotates on logout and password change — refresh "
            "both values in .secrets/espn.json. This is expected periodically, not a bug."
        )
    if r.status_code == 404:
        raise ESPNUnavailable(
            f"ESPN has no league {creds.league_id} for season {creds.season} — check "
            "league_id (it is the leagueId= value in your league URL) and season."
        )
    if r.status_code != 200:
        raise ESPNUnavailable(f"ESPN returned HTTP {r.status_code}.")

    try:
        payload = r.json()
    except ValueError:
        raise ESPNUnavailable("ESPN returned a non-JSON body (often an auth redirect).") from None

    teams = payload.get("teams") or []
    if not teams:
        # Loud, not empty: an authenticated call that returns no teams is a real anomaly,
        # and an empty roster list would render as "you have no players".
        raise ESPNUnavailable(
            "ESPN returned no teams for this league. The call authenticated but the "
            "response carried no roster data — check the season is one this league played."
        )

    pro_teams = {
        int(t["id"]): t.get("abbrev", "")
        for t in (payload.get("settings", {}).get("proTeams") or [])
        if "id" in t
    }

    out: list[dict] = []
    for t in teams:
        name = (
            t.get("name")
            or f"{t.get('location','')} {t.get('nickname','')}".strip()
            or f"Team {t.get('id')}"
        )
        players = []
        for entry in (t.get("roster", {}) or {}).get("entries", []) or []:
            pool = (entry.get("playerPoolEntry") or {}).get("player") or {}
            players.append({
                "name": pool.get("fullName"),
                "team": _team_abbrev(int(pool.get("proTeamId") or 0), pro_teams),
                "position": _POS.get(pool.get("defaultPositionId")),
                "slot": _SLOTS.get(entry.get("lineupSlotId"), str(entry.get("lineupSlotId"))),
                "injury_status": pool.get("injuryStatus"),
            })
        out.append({"team_id": t.get("id"), "team_name": name, "players": players})

    # A schema change (a renamed `roster` key) used to yield every team with 0 players
    # and no error — "you have no players", the silent empty PROJECT.md forbids
    # (AUDIT.md E10). A real league in season never has every roster empty.
    if out and all(not t["players"] for t in out):
        raise ESPNUnavailable(
            "every team came back with an empty roster — ESPN's response format has "
            "probably changed (no 'roster.entries' found)."
        )
    logger.info("espn: read %d teams, %d players", len(out), sum(len(t["players"]) for t in out))
    return out


def fetch_my_roster(creds: Credentials, team_name: str | None = None) -> dict:
    """One team's roster. With no ``team_name``, returns the only team if the league has
    one, otherwise raises listing the available names — guessing would silently analyse
    somebody else's squad.
    """
    teams = fetch_rosters(creds)
    # A team can be named by its ESPN id (the teamId= in the league URL), from --team or
    # from "team_id" in .secrets/espn.json — names change, ids do not.
    team_id = team_name if (team_name and team_name.strip().isdigit()) else creds.secrets.get("team_id")
    if team_id is not None and str(team_id).strip().isdigit():
        for t in teams:
            if str(t.get("team_id")) == str(team_id).strip():
                return t
        raise ESPNUnavailable(
            f"No team with id {team_id} in this league. Teams: "
            + ", ".join(sorted(f"{t['team_name']} (id {t['team_id']})" for t in teams))
        )
    if team_name:
        want = team_name.strip().lower()
        for t in teams:
            if t["team_name"].strip().lower() == want:
                return t
        raise ESPNUnavailable(
            f"No team named {team_name!r}. Teams in this league: "
            + ", ".join(sorted(t["team_name"] for t in teams))
        )
    if len(teams) == 1:
        return teams[0]
    raise ESPNUnavailable(
        "Which team is yours? Pass --team. Teams in this league: "
        + ", ".join(sorted(t["team_name"] for t in teams))
    )
