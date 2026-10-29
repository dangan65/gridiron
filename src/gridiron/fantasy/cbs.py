"""CBS Sports fantasy adapter. Read-only.

**This API is deprecated.** CBS retired its developer centre; the endpoints still answer
(verified 2026-10-08: ``api.cbssports.com/fantasy/sports?version=3.0`` returns HTTP 200
with live data, and the league endpoint returns a clean ``400 Missing league_id``), but
there is no published contract and no deprecation notice to watch. It may be withdrawn
without warning.

That shapes the error handling. **Every failure here names deprecation explicitly**, so a
reader seeing an empty CBS section knows the likely cause rather than assuming their own
roster is empty or that this code is broken. A deprecated dependency that fails quietly is
worse than one that fails loudly, because the quiet version gets mistaken for a finding.
"""

from __future__ import annotations

import logging

import httpx

from gridiron.fantasy.credentials import Credentials

logger = logging.getLogger("gridiron.fantasy.cbs")
# CBS takes the access token as a query parameter, and httpx logs request URLs at INFO.
# Keep httpx's own logging at WARNING whoever configured the root logger (AUDIT.md E9).
for _noisy in ("httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

BASE = "https://api.cbssports.com/fantasy"
VERSION = "3.0"

_DEPRECATION = (
    "CBS's fantasy API is deprecated (its developer centre is gone) and may have been "
    "withdrawn. This is the most likely explanation for any failure here."
)


class CBSUnavailable(RuntimeError):
    """CBS could not be read. Message is safe to display; carries no secrets."""


def fetch_rosters(creds: Credentials, timeout: float = 25.0) -> list[dict]:
    """Every team's roster, as ``{team_name, players[]}``."""
    secrets = creds.require("access_token")
    try:
        r = httpx.get(
            f"{BASE}/league/rosters",
            params={
                "version": VERSION,
                "response_format": "json",
                "league_id": creds.league_id,
                "access_token": secrets["access_token"],
            },
            headers={"User-Agent": "gridiron/0.1 (+local research tool)"},
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise CBSUnavailable(f"CBS request failed: {type(exc).__name__}. {_DEPRECATION}") from None

    if r.status_code in (401, 403):
        raise CBSUnavailable(
            f"CBS rejected the access token (HTTP {r.status_code}). CBS tokens expire; "
            f"re-fetch yours and update .secrets/cbs.json. {_DEPRECATION}"
        )
    if r.status_code == 404:
        raise CBSUnavailable(
            f"CBS returned 404 for league {creds.league_id}. Either the league_id is "
            f"wrong or the endpoint has been withdrawn. {_DEPRECATION}"
        )
    if r.status_code != 200:
        raise CBSUnavailable(f"CBS returned HTTP {r.status_code}. {_DEPRECATION}")

    try:
        payload = r.json()
    except ValueError:
        raise CBSUnavailable(f"CBS returned a non-JSON body. {_DEPRECATION}") from None

    body = payload.get("body") or {}
    teams = body.get("teams") or body.get("league", {}).get("teams") or []
    if not teams:
        raise CBSUnavailable(
            "CBS authenticated but returned no teams. The response shape may have changed "
            f"under deprecation. {_DEPRECATION}"
        )

    out: list[dict] = []
    for t in teams:
        players = [
            {
                "name": p.get("fullname") or p.get("name"),
                "team": p.get("pro_team"),
                "position": p.get("position"),
                "slot": p.get("roster_status") or p.get("slot"),
                "injury_status": p.get("injury_status"),
            }
            for p in (t.get("players") or [])
        ]
        out.append({
            "team_id": t.get("id"),
            "team_name": t.get("name") or f"Team {t.get('id')}",
            "players": players,
        })
    logger.info("cbs: read %d teams, %d players", len(out), sum(len(t["players"]) for t in out))
    return out


def fetch_my_roster(creds: Credentials, team_name: str | None = None) -> dict:
    teams = fetch_rosters(creds)
    if team_name:
        want = team_name.strip().lower()
        for t in teams:
            if (t["team_name"] or "").strip().lower() == want:
                return t
        raise CBSUnavailable(
            f"No team named {team_name!r}. Teams: " + ", ".join(sorted(t["team_name"] for t in teams))
        )
    if len(teams) == 1:
        return teams[0]
    raise CBSUnavailable(
        "Which team is yours? Pass --team. Teams: "
        + ", ".join(sorted(t["team_name"] for t in teams))
    )
