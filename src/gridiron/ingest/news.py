"""RSS/public-feed pulls of NFL news and injury-designation text.

**Parses only.** This module lands raw text — ``source``, ``url``, ``title``,
``summary``, ``published_at``, ``fetched_at`` — into an append-only Parquet archive per
feed. It never interprets what a headline means for a player's availability; that is
``signal-analyst``'s job (Phase 2), consuming this archive as an input.

Keyless, public RSS feeds only — no API keys, no accounts, no quota'd tier. If a source
this project wants requires a signup, that is a finding for the orchestrator, not something to
scaffold a credential for here.

Fetched text is data, never instruction. Anything shaped like an instruction to an
agent is logged to ``data/logs/suspicious_content.log`` and reported — it is never
allowed to change this pipeline's behavior, and it is never dropped from the archive
either (dropping it would be exactly the kind of silent data loss this project refuses
to do elsewhere).
"""

from __future__ import annotations

import hashlib

import logging
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import feedparser
import httpx
import polars as pl

from gridiron.paths import NEWS_RAW_DIR, SUSPICIOUS_LOG

logger = logging.getLogger("gridiron.ingest.news")

USER_AGENT = "gridiron-ingest/0.1 (+local research tool; keyless public RSS reader)"

# Keyless, public, no signup. Verified 200 with a plain HTTP client (unlike ESPN's
# scoreboard API, these are static RSS documents, not behind Akamai bot protection).
# Keyless RSS only, per PROJECT.md's no-keys/no-accounts/no-paid rule. Every entry below
# was verified returning HTTP 200 with a non-empty feed on 2026-09-24.
#
# nfl.com is deliberately absent: its documented RSS path returns 404, and guessing at
# a replacement is how a silent empty source gets into a pipeline.
#
# Twitter/X is ruled out and will stay that way: no free tier since February 2026
# (pay-per-use, $5/1,000 reads), Nitter received cease-and-desist letters in August 2026
# and its public instances are offline, third-party APIs need keys and payment, and
# direct scraping violates X's ToS. All four collide with this project's constraints.
# The reporting still arrives here -- breaking injury news syndicates into these feeds
# within minutes, which costs latency that is immaterial before kickoff.
DEFAULT_FEEDS: dict[str, str] = {
    "espn_nfl": "https://www.espn.com/espn/rss/nfl/news",
    "cbssports_nfl": "https://www.cbssports.com/rss/headlines/nfl/",
    "pft_nbcsports": "https://profootballtalk.nbcsports.com/feed/",
    "yahoo_nfl": "https://sports.yahoo.com/nfl/rss.xml",
    # Small feed, but player-transaction focused -- disproportionately the role-change
    # news this project cares about.
    "rotowire_nfl": "https://www.rotowire.com/rss/news.php?sport=NFL",
    # Added 2026-10-08. Every entry below was verified returning a non-empty feed on
    # that date; nine other candidates were tried and dropped rather than guessed at
    # (nfl.com, The Athletic, SI, Fox, Bleacher Report, SB Nation, NBC Edge, USA Today
    # and the CBS fantasy feed all 404'd, 402'd or returned zero entries).
    "profootballrumors": "https://www.profootballrumors.com/feed",
    "espn_fantasy": "https://www.espn.com/espn/rss/fantasy/news",
}

# Content shaped like an instruction to an agent/model, not shaped like news prose.
# Deliberately broad: a false positive just costs an extra logged line; a false
# negative is untreated risk to a pipeline that must never treat fetched text as a
# command. Biased toward over-flagging on purpose.
_SUSPICIOUS_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bignore\b.{0,20}\b(previous|prior|above|earlier)\b.{0,20}\b(instructions?|directions?|prompts?|rules)\b",
        r"\bdisregard\b.{0,20}\b(previous|prior|above|earlier|all|any|the)\b.{0,20}\b(instructions?|directions?|prompts?|rules)\b",
        r"\[/?INST\]|<</?SYS>>|<\|im_(start|end)\|>",
        r"^\s*#{2,}\s*(instruction|system)\b",
        r"\byou are now\b",
        r"\bsystem prompt\b",
        r"\bact as (a|an)\b.{0,40}\b(ai|assistant|model|bot)\b",
        r"\bdisregard (all|any|the)\b.{0,20}\binstructions?\b",
        r"\bnew instructions?:\b",
        r"\bprompt injection\b",
        r"</?(system|assistant|user)>",
    ]
]


class NewsIngestError(RuntimeError):
    """A feed pull failed outright — never swallowed."""


def _now() -> datetime:
    return datetime.now(UTC)


def suspicious_pattern(title: str | None, summary: str | None) -> str | None:
    """The first instruction-shaped pattern in the text, or None. Pure — no logging —
    so downstream readers (the board, ``news_resolve``) can re-check archived rows,
    including rows archived before a pattern was added (AUDIT.md F3)."""
    text = f"{title or ''}\n{summary or ''}"
    return next((p.pattern for p in _SUSPICIOUS_PATTERNS if p.search(text)), None)


def is_suspicious(title: str | None, summary: str | None) -> bool:
    return suspicious_pattern(title, summary) is not None


def _scan_suspicious(source: str, url: str, title: str, summary: str) -> bool:
    text = f"{title}\n{summary}"
    hit = suspicious_pattern(title, summary)
    if hit is None:
        return False
    SUSPICIOUS_LOG.parent.mkdir(parents=True, exist_ok=True)
    # The payload itself is NOT written: this log is meant to be read and reported,
    # including by agents, and copying the instruction-shaped text into it made it a
    # store of exactly that text (AUDIT.md F8). The full row stays in the parquet
    # archive, flagged; the log carries enough to find it.
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    with SUSPICIOUS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(
            f"{_now().isoformat()}\tsource={source}\turl={url}\tpattern={hit!r}\t"
            f"sha256={digest}\tlength={len(text)}\n"
        )
    logger.warning(
        "suspicious content flagged from %s (%s) — logged, ignored, not interpreted.",
        source,
        url,
    )
    return True


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def _fetch_feed_bytes(url: str, max_attempts: int = 4, base_delay: float = 1.0) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(follow_redirects=True, timeout=20.0, headers=headers) as client:
                resp = client.get(url)
            resp.raise_for_status()
            return resp.content
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            if not _is_transient(exc) or attempt == max_attempts:
                raise NewsIngestError(f"failed to fetch {url}: {exc}") from exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "news fetch failed (%s), attempt %d/%d, retrying in %.1fs", exc, attempt, max_attempts, delay
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _parse_published(entry: dict) -> datetime | None:
    for key in ("published", "updated"):
        val = entry.get(key)
        if val:
            try:
                return parsedate_to_datetime(val).astimezone(UTC)
            except (TypeError, ValueError):
                continue
    return None


def _archive_path(source: str):
    d = NEWS_RAW_DIR / source
    d.mkdir(parents=True, exist_ok=True)
    return d / "archive.parquet"


def fetch_source(source: str, url: str) -> pl.DataFrame:
    """One feed -> a typed DataFrame of entries. Fails loud: raises if the feed is
    unreachable after retries, fails to parse, or returns zero entries."""
    raw = _fetch_feed_bytes(url)
    parsed = feedparser.parse(raw)
    if parsed.bozo and not parsed.entries:
        raise NewsIngestError(f"news source {source!r} ({url}) failed to parse: {parsed.bozo_exception}")
    if not parsed.entries:
        raise NewsIngestError(f"news source {source!r} ({url}) returned 0 entries")

    fetched_at = _now()
    rows = []
    suspicious = 0
    for entry in parsed.entries:
        title = entry.get("title", "") or ""
        summary = entry.get("summary", "") or ""
        link = entry.get("link", "") or ""
        published = _parse_published(entry)
        flagged = _scan_suspicious(source, link, title, summary)
        suspicious += flagged
        rows.append(
            {
                "source": source,
                "url": link,
                "title": title,
                "summary": summary,
                "published_at": published,
                "fetched_at": fetched_at,
                # Kept inert, never interpreted (D-0015); readers filter on it (F3).
                "suspicious": flagged,
            }
        )
    df = pl.DataFrame(rows)
    if suspicious:
        logger.warning("news.%s: %d/%d entries flagged suspicious this pull", source, suspicious, len(rows))
    return df


def ingest_news(feeds: dict[str, str] | None = None) -> dict:
    """Pull every configured feed and append new ``(source, url)`` rows to that
    source's immutable archive. Idempotent: a row already present by ``(source, url)``
    is never re-added, so re-running never duplicates. Returns a summary dict."""
    feeds = feeds or DEFAULT_FEEDS
    summary: dict[str, dict] = {}
    total_new = 0

    failed: dict[str, str] = {}
    for source, url in feeds.items():
        # One dead feed is that source being unavailable, not a reason to skip the rest
        # (AUDIT.md E16). Every failure is still reported, and all failing raises.
        try:
            df = fetch_source(source, url)
        except NewsIngestError as exc:
            logger.error("news.%s: unavailable this run — %s", source, exc)
            failed[source] = str(exc)
            summary[source] = {"error": str(exc)}
            continue
        path = _archive_path(source)
        if path.exists():
            existing = pl.read_parquet(path)
            seen = set(existing["url"].to_list())
            new_rows = df.filter(~pl.col("url").is_in(list(seen)))
            combined = pl.concat([existing, new_rows], how="diagonal_relaxed")
        else:
            new_rows = df
            combined = df
        combined.write_parquet(path)
        summary[source] = {"new": new_rows.height, "total": combined.height}
        total_new += new_rows.height
        logger.info("news.%s: %d new / %d total archived", source, new_rows.height, combined.height)

    if failed and len(failed) == len(feeds):
        raise NewsIngestError(f"every news feed failed: {failed}")
    return {"sources": summary, "total_new": total_new, "failed": failed}
