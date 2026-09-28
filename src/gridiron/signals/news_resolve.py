"""Map archived news items to players, and extract designations from them (B2/B4).

## The boundary this module must not cross

Everything here is **live-only** (D-0006). There is no archive of historical news with
honest timestamps, so nothing produced here can be backtested, and nothing produced here
may feed a trained feature. It informs what a *human* reads on the board; it never
informs a number presented as validated. If news silently fed the features, every
accuracy figure in this project would become unverifiable — including the out-of-sample
ones that took a week to earn.

This is the same ruling that already keeps practice trajectory out of the model.

## Matching policy

Rules and regex first, per PROJECT.md. Two tiers, deliberately conservative:

1. **Exact full name**, after normalising case, punctuation and suffixes. "Amon-Ra
   St. Brown" shows up in prose as "Amon Ra St Brown" and "AMON-RA ST. BROWN".
2. **Last name plus a team mention.** A bare surname is *not* enough — "Allen" is Josh,
   Keenan, and Braelon. Attaching news to the wrong player is worse than attaching none,
   so an ambiguous surname resolves to nothing.

Unmatched items **keep their row with a null id** rather than being dropped, following
the `contracts/lines.md` precedent: a parser that silently discards what it cannot read
hides precisely the unusual rows you most want to see.
"""

from __future__ import annotations

import re
import unicodedata

import polars as pl

#: Team nicknames and abbreviations, for the last-name-plus-team tier. Only entries
#: unambiguous in prose; "Giants" and "Jets" are fine, a bare city like "New York" is not.
_TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "ARI": ("cardinals", "arizona"), "ATL": ("falcons", "atlanta"),
    "BAL": ("ravens", "baltimore"), "BUF": ("bills", "buffalo"),
    "CAR": ("panthers", "carolina"), "CHI": ("bears", "chicago"),
    "CIN": ("bengals", "cincinnati"), "CLE": ("browns", "cleveland"),
    "DAL": ("cowboys", "dallas"), "DEN": ("broncos", "denver"),
    "DET": ("lions", "detroit"), "GB": ("packers", "green bay"),
    "HOU": ("texans", "houston"), "IND": ("colts", "indianapolis"),
    "JAX": ("jaguars", "jacksonville"), "KC": ("chiefs", "kansas city"),
    "LA": ("rams",), "LAC": ("chargers",), "LV": ("raiders", "las vegas"),
    "MIA": ("dolphins", "miami"), "MIN": ("vikings", "minnesota"),
    "NE": ("patriots", "new england"), "NO": ("saints", "new orleans"),
    "NYG": ("giants",), "NYJ": ("jets",), "PHI": ("eagles", "philadelphia"),
    "PIT": ("steelers", "pittsburgh"), "SEA": ("seahawks", "seattle"),
    "SF": ("49ers", "niners", "san francisco"), "TB": ("buccaneers", "bucs", "tampa"),
    "TEN": ("titans", "tennessee"), "WAS": ("commanders", "washington"),
}

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

#: Ordered most-severe first: "out" must win over "questionable" when a headline
#: contains both ("upgraded from out to questionable" is rare; "ruled out, was
#: questionable" is not).
_DESIGNATION_PATTERNS: list[tuple[str, re.Pattern]] = [
    # "out" is treacherous in football prose. A first version matched "is out" and
    # promptly flagged "Tua Tagovailoa is out of the running to start" as a game
    # designation -- that sentence is about competing for a job. "remains out of
    # practice" is a practice report, which D-0006 rules a different kind of fact
    # entirely. So any "out" followed by "of" is excluded, and bare "out" requires
    # game-status context rather than standing alone.
    (
        "Out",
        re.compile(
            r"\b(?:ruled out|declared out|will not play|won'?t play|"
            r"(?:is|are|remains?|listed as)\s+out(?!\s+of\b)|"
            r"ruled inactive|listed as inactive)\b",
            re.I,
        ),
    ),
    ("Doubtful", re.compile(r"\bdoubtful\b", re.I)),
    ("Questionable", re.compile(r"\bquestionable\b", re.I)),
]

#: Phrases that look like a designation but describe practice participation. Practice
#: status is live-only AND a different fact from game status (D-0006); conflating them
#: would put a Wednesday practice note on the board as though it were a Friday ruling.
_PRACTICE_CONTEXT = re.compile(r"\bout of practice\b|\bmissed practice\b|\bdid not practice\b", re.I)


def normalize(text: str | None) -> str:
    """Casefold, strip accents and punctuation, collapse whitespace."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _name_key(name: str) -> str:
    parts = [p for p in normalize(name).split() if p not in _SUFFIXES]
    return " ".join(parts)


def _last_name(name: str) -> str:
    parts = [p for p in normalize(name).split() if p not in _SUFFIXES]
    return parts[-1] if parts else ""


def extract_designation(text: str | None) -> str | None:
    """The game-status designation a headline asserts, or None.

    Only the three that matter downstream. 'Expected to play' and similar optimistic
    phrasings deliberately return None: the absence of a designation is not a
    designation, and inventing one would be exactly the kind of quiet inference this
    module exists to avoid.
    """
    if not text:
        return None
    for label, pattern in _DESIGNATION_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        # A practice-report phrasing is not a game designation, however "out" it sounds.
        if label == "Out" and _PRACTICE_CONTEXT.search(text):
            continue
        return label
    return None


def resolve_items(items: pl.DataFrame, roster: pl.DataFrame) -> pl.DataFrame:
    """Attach ``gsis_id`` and ``match_method`` to each news item.

    ``roster`` needs ``gsis_id``, ``display_name``, ``team``. Every input row comes back:
    unmatched items carry a null id, never a dropped row.
    """
    if items.height == 0:
        return items.with_columns([
            pl.lit(None, dtype=pl.Utf8).alias("gsis_id"),
            pl.lit(None, dtype=pl.Utf8).alias("match_method"),
        ])

    players = [
        {
            "gsis_id": r["gsis_id"],
            "full_key": _name_key(r["display_name"]),
            "last": _last_name(r["display_name"]),
            "team": (r.get("team") or "").upper(),
        }
        for r in roster.iter_rows(named=True)
        if r.get("display_name")
    ]
    by_last: dict[str, list[dict]] = {}
    for p in players:
        by_last.setdefault(p["last"], []).append(p)

    ids: list[str | None] = []
    methods: list[str | None] = []
    for row in items.iter_rows(named=True):
        blob = normalize(f"{row.get('title') or ''} {row.get('summary') or ''}")
        hit_id = hit_method = None

        # Tier 1 — exact full name. Longest first so "St. Brown" beats a shorter
        # substring match on another player.
        for p in sorted(players, key=lambda x: -len(x["full_key"])):
            if p["full_key"] and p["full_key"] in blob:
                hit_id, hit_method = p["gsis_id"], "full_name"
                break

        # Tier 2 — last name, but only when a team mention disambiguates it.
        if hit_id is None:
            for last, cands in by_last.items():
                if not last or f" {last} " not in f" {blob} ":
                    continue
                matched = [
                    c for c in cands
                    if any(a in blob for a in _TEAM_ALIASES.get(c["team"], ()))
                ]
                if len(matched) == 1:
                    hit_id, hit_method = matched[0]["gsis_id"], "last_name_plus_team"
                    break

        ids.append(hit_id)
        methods.append(hit_method)

    return items.with_columns([
        pl.Series("gsis_id", ids, dtype=pl.Utf8),
        pl.Series("match_method", methods, dtype=pl.Utf8),
    ])


def build_overrides(items: pl.DataFrame, roster: pl.DataFrame) -> pl.DataFrame:
    """News items that assert a designation for an identifiable player (B4).

    Every row is ``backtestable = False``. These surface on the board as an **explicit
    override with its source link** — never folded silently into ``p_active``, and never
    counted in an accuracy figure.
    """
    resolved = resolve_items(items, roster)
    out = resolved.with_columns(
        pl.struct(["title", "summary"])
        .map_elements(
            lambda s: extract_designation(f"{s['title'] or ''} {s['summary'] or ''}"),
            return_dtype=pl.Utf8,
        )
        .alias("designation")
    )
    out = out.filter(pl.col("gsis_id").is_not_null() & pl.col("designation").is_not_null())
    keep = [c for c in ("gsis_id", "designation", "title", "url", "source", "published_at",
                        "match_method") if c in out.columns]
    return out.select(keep).with_columns(pl.lit(False).alias("backtestable"))
