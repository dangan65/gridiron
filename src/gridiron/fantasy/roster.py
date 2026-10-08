"""Mapping a fantasy platform's players onto this project's ``gsis_id``.

Sleeper taught the lesson that drove this design: its ``gsis_id`` field is populated for
only **19.3%** of rostered skill players — Rachaad White's is null — so a vendor ID join
cannot be relied on. Matching on normalised name plus team instead reached **439/469
(93.6%)** of the players on this project's own board, with the misses being fullbacks and
blocking tight ends rather than anyone's fantasy starter.

**Unmatched players are reported by name, never dropped.** Same reasoning as
``contracts/lines.md``: a mapper that silently discards what it cannot resolve hides
exactly the row you most need to see — and on a fantasy board, a quietly missing starter
reads as "the model has no opinion on him".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import polars as pl

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

#: Platform team abbreviations that differ from nflverse's.
_TEAM_FIXUPS = {"JAC": "JAX", "WSH": "WAS", "LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def normalize_name(name: str | None) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(p for p in s.split() if p not in _SUFFIXES)


def match_key(name: str | None) -> str:
    """A punctuation-free, space-free key for joining a player across data sources.

    ``normalize_name`` replaces punctuation with a space, which is right for finding a
    name inside prose but wrong for joining two catalogues that disagree about
    punctuation. The expert-rankings feed strips it entirely in its own source data —
    ``JaMarr Chase``, ``DAndre Swift``, ``TJ Hockenson``, ``Amon-Ra St Brown`` — so
    ``"Ja'Marr Chase"`` normalised to ``"ja marr chase"`` and never matched ``"jamarr
    chase"``.

    The cost of that miss was not cosmetic: unmatched players carried a null roster
    percentage, which Waiver Central read as "available", and Ja'Marr Chase appeared as
    a waiver pickup.

    Collapsing to alphanumerics only makes both sides agree regardless of how either
    spells the punctuation.
    """
    return re.sub(r"[^a-z0-9]", "", normalize_name(name))


def normalize_team(team: str | None) -> str:
    t = (team or "").upper().strip()
    return _TEAM_FIXUPS.get(t, t)


@dataclass
class MappedRoster:
    platform: str
    team_name: str
    matched: list[dict] = field(default_factory=list)
    unmatched: list[dict] = field(default_factory=list)

    @property
    def gsis_ids(self) -> list[str]:
        return [m["gsis_id"] for m in self.matched]

    @property
    def match_rate(self) -> float:
        total = len(self.matched) + len(self.unmatched)
        return len(self.matched) / total if total else 0.0


def map_players(
    platform: str, team_name: str, players: list[dict], roster_ref: pl.DataFrame
) -> MappedRoster:
    """Resolve ``players`` (each ``{name, team, position, slot}``) to ``gsis_id``.

    ``roster_ref`` needs ``gsis_id``, ``display_name``, ``team``. Two tiers: name+team,
    then name alone when it is unambiguous league-wide — a player traded mid-week may
    carry a stale team on one side or the other, and a unique full-name match is safer
    than dropping him.
    """
    by_name_team: dict[tuple[str, str], str] = {}
    by_name: dict[str, list[str]] = {}
    for r in roster_ref.iter_rows(named=True):
        n = normalize_name(r["display_name"])
        by_name_team.setdefault((n, normalize_team(r["team"])), r["gsis_id"])
        by_name.setdefault(n, []).append(r["gsis_id"])

    out = MappedRoster(platform=platform, team_name=team_name)
    for p in players:
        n = normalize_name(p.get("name"))
        hit = by_name_team.get((n, normalize_team(p.get("team"))))
        method = "name_team"
        if hit is None:
            cands = by_name.get(n, [])
            if len(cands) == 1:
                hit, method = cands[0], "name_only"
        if hit is None:
            out.unmatched.append({**p, "reason": "no gsis_id for this name/team"})
        else:
            out.matched.append({**p, "gsis_id": hit, "match_method": method})
    return out
