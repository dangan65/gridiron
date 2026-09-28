"""The weekly projections board — `reports/week.html`.

Replaces the EV board the original Phase 7 specified: the project's scope changed on
2026-09-22 to projections only, with no posted lines and no expected value anywhere.

Two rules govern what this page is allowed to say.

**It shows the model's calibration record next to its current claims.** PROJECT.md is
explicit that a tool asking you to depart from a number should show how often that has
worked. Every probability here is emitted by a model whose interval coverage is 74-78%
against an 80% target and whose TE receptions below t=2.5 is excluded from pricing
outright — so those facts appear on the page, not in a file someone might not open.

**It never claims to beat a market.** There is no line archive, no prop-price history,
and no forward test. This page reports what the model thinks, and how honest that has
been historically. Nothing more.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl

import glob

from gridiron.models.distribution import Predictor
from gridiron.paths import OOS_PREDICTIONS_PATH
from gridiron.report import player_panel as pp
from gridiron.signals import news_resolve as nr
from gridiron.paths import PROJECT_ROOT

# Thresholds shown per target. Chosen to bracket a typical starter's range so the
# columns stay informative rather than saturating at 0.99 or 0.01.
_THRESHOLDS = {
    "receiving_yards": [19.5, 39.5, 59.5, 79.5],
    "rushing_yards": [19.5, 39.5, 59.5, 79.5],
    "receptions": [1.5, 2.5, 4.5, 6.5],
}
_TARGET_LABELS = {
    "receiving_yards": "Receiving yards",
    "rushing_yards": "Rushing yards",
    "receptions": "Receptions",
}
_POSITIONS_FOR = {
    "receiving_yards": ("WR", "TE", "RB"),
    "rushing_yards": ("RB", "QB"),
    "receptions": ("WR", "TE", "RB"),
}
_TOP_N = 25

_CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem auto; max-width: 1180px; color: #1a1a1a; line-height: 1.45; padding: 0 1rem; }
h1 { border-bottom: 3px solid #222; padding-bottom: .3rem; margin-bottom: .2rem; }
h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccc; padding-bottom: .2rem; }
.sub { color: #666; margin-top: 0; }
table { border-collapse: collapse; width: 100%; margin: .8rem 0 1.5rem 0; font-size: .88rem; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
th { background: #222; color: #fff; text-align: center; }
td.left { text-align: left; }
tr:nth-child(even) { background: #f7f7f7; }
.p-hi { background: #d6ead6; font-weight: 600; }
.p-mid { background: #f3f3e0; }
.p-lo { color: #888; }
.callout { background: #fff6e5; border-left: 4px solid #d99400; padding: .8rem 1rem; margin: 1rem 0; }
.callout.stop { background: #fff0f0; border-left-color: #b30000; }
.callout.ok { background: #f2fff2; border-left-color: #1a7a1a; }
code { background: #eee; padding: 1px 5px; border-radius: 3px; }
.flag { font-size: .78rem; padding: 1px 6px; border-radius: 9px; background: #b30000; color: #fff; }
.flag.q { background: #d99400; }
.muted { color: #777; font-size: .85rem; }
.newsflag { font-size: .72rem; color: #0645ad; text-decoration: underline; white-space: nowrap; }
.newsflag:hover { color: #b30000; }
details.newsitem:target { background: #fffbe6; outline: 2px solid #d99400; }
details.newsitem { margin: .35rem 0; }
details.newsitem summary { cursor: pointer; font-weight: 600; font-size: .9rem; }
.newslist { margin: .3rem 0 .6rem 1.2rem; font-size: .85rem; }
.newslist li { margin: .18rem 0; }
.newslist .src { color: #777; font-size: .78rem; }
.override { background: #fff0f0; border-left: 4px solid #b30000; padding: .6rem .9rem; margin: .5rem 0; }
footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #ccc; color: #666; font-size: .85rem; }
"""


def _esc(x: object) -> str:
    return html.escape(str(x))


def _p_class(p: float) -> str:
    if p >= 0.65:
        return "p-hi"
    if p >= 0.35:
        return "p-mid"
    return "p-lo"


def load_week(con: duckdb.DuckDBPyConnection, season: int, week: int) -> pl.DataFrame:
    df = con.execute(
        "SELECT * FROM features WHERE season = ? AND week = ?", [season, week]
    ).pl()
    names = con.execute("SELECT gsis_id AS player_id, display_name FROM players").pl()
    return df.join(names, on="player_id", how="left")


def _injury_state(con: duckdb.DuckDBPyConnection, season: int, week: int) -> dict:
    """Whether this week's injury report has published at all.

    Availability is the highest-value signal in this project, and it arrives on Friday.
    A board built before then is the everyone-healthy case and has to say so — the
    difference is not cosmetic.
    """
    row = con.execute(
        "SELECT COUNT(*) FROM injuries WHERE season = ? AND week = ?", [season, week]
    ).fetchone()
    return {"n_report_rows": int(row[0]) if row else 0}


def _beneficiary_rows(con: duckdb.DuckDBPyConnection, season: int, week: int) -> pl.DataFrame:
    return con.execute(
        """
            SELECT s.player_id, s.absent_player_id, s.work_type, s.expected_uplift,
                   s.confidence, pb.display_name AS beneficiary_name,
                   pa.display_name AS absent_name
            FROM signals s
            LEFT JOIN players pb ON pb.gsis_id = s.player_id
            LEFT JOIN players pa ON pa.gsis_id = s.absent_player_id
            WHERE s.signal_type = 'beneficiary' AND s.season = ? AND s.week = ?
            ORDER BY s.expected_uplift DESC
        """,
        [season, week],
    ).pl()


def load_player_news(con: duckdb.DuckDBPyConnection, season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Archived news resolved to players, plus any designation overrides (B2/B4).

    Returns ``(resolved_items, overrides)``. Both are **live-only** — see
    ``news_resolve``: they inform what a human reads here and never a trained feature.
    Missing or empty archive is not an error; the board simply says so.
    """
    files = glob.glob("data/raw/news/**/*.parquet", recursive=True)
    empty = pl.DataFrame()
    if not files:
        return empty, empty
    items = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed").unique(
        subset=["source", "url"]
    )
    roster = con.execute(
        """
        SELECT DISTINCT p.gsis_id, p.display_name, r.team, r.position
        FROM rosters_weekly r JOIN players p ON p.gsis_id = r.gsis_id
        WHERE r.season = ? AND r.position IN ('QB','RB','WR','TE')
          AND r.status IN ('ACT','INA')
        """,
        [season],
    ).pl()
    if roster.height == 0:
        return empty, empty
    resolved = nr.resolve_items(items, roster).filter(pl.col("gsis_id").is_not_null())
    overrides = nr.build_overrides(items, roster)
    return resolved, overrides


def _news_block(player_id: str, news: pl.DataFrame) -> str:
    """Collapsed per-player news, expandable in place. Native <details>, no JavaScript."""
    if news.height == 0:
        return ""
    rows = news.filter(pl.col("gsis_id") == player_id)
    if rows.height == 0:
        return ""
    lis = []
    for r in rows.sort("published_at", descending=True, nulls_last=True).head(6).iter_rows(named=True):
        when = str(r.get("published_at") or "")[:10]
        lis.append(
            f"<li><a href='{_esc(r.get('url'))}' target='_blank' rel='noopener'>"
            f"{_esc(str(r.get('title'))[:120])}</a>"
            f" <span class='src'>{_esc(r.get('source'))}{' · ' + when if when else ''}</span></li>"
        )
    return f"<ul class='newslist'>{''.join(lis)}</ul>"


def _target_table(df: pl.DataFrame, predictor: Predictor, target: str, news: pl.DataFrame | None = None) -> str:
    sub = df.filter(pl.col("position").is_in(_POSITIONS_FOR[target]))
    if sub.height == 0:
        return "<p class='muted'>No rows for this target.</p>"
    # A0: the headline is E[X | he plays], not the unconditional expectation. The
    # unconditional number folds P(active) into the yardage, which reads as a forecast
    # of Sunday but is an average over worlds where he is inactive — measured at +8.40
    # yards low on receiving among players who went on to play. P(active) is shown in
    # its own column instead, so the two questions stay separate.
    sub = sub.with_columns([
        pl.Series("proj", predictor.predict_conditional_mean(sub, target)),
        pl.Series("proj_uncond", predictor.predict_mean(sub, target)),
    ])
    sub = sub.sort("proj", descending=True).head(_TOP_N)

    thresholds = _THRESHOLDS[target]
    probs = {t: predictor.predict_over(sub, target, float(t)) for t in thresholds}

    head = "".join(f"<th>P(&gt;{t})</th>" for t in thresholds)
    rows: list[str] = []
    for i, r in enumerate(sub.iter_rows(named=True)):
        has_news = (
            news is not None and news.height
            and news.filter(pl.col("gsis_id") == r["player_id"]).height > 0
        )
        # A real anchor, not a styled span. The first version of this was a <span>
        # coloured link-blue: it looked clickable and was not, which is worse than
        # leaving it unstyled.
        news_mark = (
            f" <a class='newsflag' href='#news-{_esc(r['player_id'])}'>&#9432; news</a>"
            if has_news else ""
        )
        status = r.get("report_status") or ""
        flag = ""
        if status in ("Out", "Doubtful"):
            flag = f" <span class='flag'>{_esc(status)}</span>"
        elif status == "Questionable":
            flag = " <span class='flag q'>Q</span>"
        cells = "".join(
            f"<td class='{_p_class(float(probs[t][i]))}'>{float(probs[t][i]):.2f}</td>"
            for t in thresholds
        )
        rows.append(
            f"<tr><td class='left'>"
            f"<a href='#p-{_esc(r['player_id'])}'>{_esc(r['display_name'])}</a>"
            f"{flag}{news_mark}</td>"
            f"<td class='left'>{_esc(r['position'])}</td>"
            f"<td class='left'>{_esc(r['team'])} vs {_esc(r['opponent_team'])}</td>"
            f"<td><b>{r['proj']:.1f}</b></td>"
            f"<td class='muted'>{r['proj_uncond']:.1f}</td>{cells}"
            f"<td>{float(r['p_active']):.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Player</th><th>Pos</th><th>Matchup</th>"
        f"<th>If he plays</th><th>Expected</th>{head}<th>P(active)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def build_report(season: int, week: int, con: duckdb.DuckDBPyConnection, out_path: Path) -> Path:
    df = load_week(con, season, week)
    if df.height == 0:
        raise ValueError(
            f"no feature rows for {season} week {week} — run `gridiron features` first"
        )
    predictor = Predictor.load()
    injury = _injury_state(con, season, week)
    bene = _beneficiary_rows(con, season, week)
    news, overrides = load_player_news(con, season)

    parts: list[str] = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Gridiron — {season} Week {week} projections</title>",
        f"<style>{_CSS}</style></head><body>",
        f"<h1>Gridiron — {season} Week {week}</h1>",
        f"<p class='sub'>Model projections and threshold probabilities. "
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}.</p>",
    ]

    # --- the honesty block, first, before any number the reader might act on ---
    if injury["n_report_rows"] == 0:
        parts.append(
            "<div class='callout stop'><b>No injury report has published for this week.</b> "
            "Every player below reads <code>NoReport</code>, so this board is the "
            "<b>everyone-healthy case</b>. Availability is the highest-value signal in this "
            "system — designations land on Friday, and beneficiary signals (who absorbs a "
            "starter's work) cannot fire at all until they do. Re-run after the report "
            "publishes; these numbers will move.</div>"
        )
    else:
        parts.append(
            f"<div class='callout ok'><b>Injury report loaded</b> — "
            f"{injury['n_report_rows']} designations for this week are reflected below.</div>"
        )

    parts.append(
        "<div class='callout'><b>Two projection columns, answering two questions.</b> "
        "<b>If he plays</b> is <code>E[X | he suits up]</code> — the number you want when "
        "you are asking what this player does on Sunday. <b>Expected</b> is that figure "
        "multiplied by his chance of playing, which is the right quantity for scoring the "
        "model but reads low as a forecast: measured over 2022-2026, among players who "
        "went on to play, it ran <b>8.4 receiving yards and 7.8 rushing yards low</b>. "
        "The threshold probabilities stay unconditional — \"will he exceed 39.5 yards\" "
        "includes the world where he is inactive, and a scratch loses that question.</div>"
    )

    parts.append(
        "<div class='callout'><b>What these numbers are, and what they are not.</b> "
        "Each row is this model's own projection and its probability of exceeding a "
        "threshold. There is no market comparison anywhere on this page: no posted lines, "
        "no expected value, no claim of edge. Those would require a forward test against "
        "real prices, which does not exist.<br><br>"
        "<b>Known weaknesses, measured:</b> two-sided interval coverage is "
        "<b>74.4% / 75.4% / 77.5%</b> (rushing / receiving / receptions) against an 80% "
        "target, so the model is somewhat overconfident about ranges. "
        "<b>TE receptions below 2.5 is excluded from pricing by ruling</b> — it is "
        "under-predicted by 12–14pp and is the least trustworthy figure here. "
        "Full detail in <code>reports/calibration.html</code>.</div>"
    )

    for target in ("receiving_yards", "rushing_yards", "receptions"):
        parts.append(f"<h2>{_TARGET_LABELS[target]}</h2>")
        parts.append(_target_table(df, predictor, target, news))

    if overrides.height:
        rows = "".join(
            f"<div class='override'><b>{_esc(o['designation'])}</b> — "
            f"<a href='{_esc(o.get('url'))}' target='_blank' rel='noopener'>"
            f"{_esc(str(o.get('title'))[:110])}</a> "
            f"<span class='muted'>({_esc(o.get('source'))})</span></div>"
            for o in overrides.head(15).iter_rows(named=True)
        )
        parts.append(
            "<h2>News-reported designations</h2>"
            "<div class='callout stop'><b>These are reported by a news feed and are NOT "
            "priced by the model.</b> They are shown so you can see them, and flagged "
            "live-only: there is no archive of historical news with honest timestamps, so "
            "nothing here can be validated and nothing here feeds a trained feature. "
            "Treat them as a reason to look, not as a number.</div>" + rows
        )

    # --- per-player panels ---------------------------------------------------------
    oos = pp.load_oos(OOS_PREDICTIONS_PATH)
    live_actuals = pp.load_live_actuals(con, season)
    # Played-ness is per TEAM-week, not per week. On a Sunday, the Thursday game is
    # complete while thirty teams have not kicked off; treating the whole week as played
    # puts "actual 0.0" against players whose game has not happened. schedules.result is
    # null until a game is final, which is the per-game signal we need.
    played_team_weeks = {
        (int(r[0]), str(r[1]))
        for r in con.execute(
            """
            SELECT week, home_team FROM schedules
            WHERE season = ? AND game_type = 'REG' AND result IS NOT NULL
            UNION ALL
            SELECT week, away_team FROM schedules
            WHERE season = ? AND game_type = 'REG' AND result IS NOT NULL
            """,
            [season, season],
        ).fetchall()
    }
    parts.append("<h2>Players</h2>")
    parts.append(
        "<div class='callout'><b>Track record is out-of-sample only.</b> Each row is what "
        "the model said <i>before</i> that game, from a fit that never saw the season. "
        "Weeks the current model trained on are excluded — grading itself on those would "
        "flatter it while reading exactly like a record. The table is short early in a "
        "season and grows a row each week.<br><br>"
        "<b>The summary is generated from the numbers beside it</b>, not written by a "
        "language model: every clause is traceable to a displayed value, so it cannot "
        "invent a detail.</div>"
    )
    shown = df.sort("p_active", descending=True)
    panels = []
    for r in shown.iter_rows(named=True):
        pid = r["player_id"]
        player_played = {w for (w, tm) in played_team_weeks if tm == r["team"]}
        rec = pp.track_record(oos, pid, season, player_played, live_actuals)
        has_news = news.height and news.filter(pl.col("gsis_id") == pid).height > 0
        if rec.height == 0 and not has_news and float(r.get("p_active") or 0) < 0.5:
            continue  # nothing to say about him yet
        drivers = None
        try:
            drivers = predictor.explain_row(df.filter(pl.col("player_id") == pid), "receiving_yards")
        except Exception:
            drivers = None
        news_html = _news_block(pid, news) if has_news else ""
        panels.append(
            f"<details class='newsitem' id='p-{_esc(pid)}'>"
            f"<summary>{_esc(r['display_name'])} <span class='src'>"
            f"{_esc(r['position'])} · {_esc(r['team'])} vs {_esc(r['opponent_team'])}</span></summary>"
            f"<p>{pp.generate_summary(r, rec)}</p>"
            f"<p class='muted'>{pp.usage_summary(r)}</p>"
            f"<b>Track record (out-of-sample)</b>{pp.render_track_record(rec)}"
            f"{pp.render_drivers(drivers)}"
            f"{('<b>News</b>' + news_html) if news_html else ''}"
            f"</details>"
        )
    parts.append(f"<p class='muted'>{len(panels)} players with something to show.</p>")
    parts.append("".join(panels))

    parts.append("<h2>Player news</h2>")
    if news.height == 0:
        parts.append(
            "<p class='muted'>No archived news resolved to a rostered skill player. Run "
            "<code>gridiron ingest --seasons &lt;year&gt; --sources news</code> to pull the "
            "feeds.</p>"
        )
    else:
        named = news.join(
            con.execute("SELECT gsis_id, display_name FROM players").pl(),
            on="gsis_id", how="left",
        )
        blocks = []
        for pid, grp in named.group_by("gsis_id"):
            pid = pid[0] if isinstance(pid, tuple) else pid
            nm = grp["display_name"][0] or pid
            # `open` by default: a fragment jump into a collapsed <details> lands on a
            # summary with nothing under it in several browsers, which reads as a broken
            # link. Visible content beats tidy.
            blocks.append(
                f"<details class='newsitem' id='news-{_esc(pid)}' open><summary>{_esc(nm)} "
                f"<span class='src'>({grp.height})</span></summary>"
                f"{_news_block(pid, named)}</details>"
            )
        parts.append(
            f"<p class='muted'>{news.height} archived items resolved to "
            f"{named['gsis_id'].n_unique()} players. Matching is rules-and-regex first; "
            f"roughly half of NFL headlines are team or league news with no individual "
            f"player, so they resolve to nobody by design rather than being dropped.</p>"
            + "".join(sorted(blocks))
        )

    parts.append("<h2>Beneficiary signals</h2>")
    if bene.height == 0:
        parts.append(
            "<p class='muted'>None for this week. Beneficiary signals fire when a player "
            "with a real trailing role is ruled <code>Out</code> or <code>Doubtful</code>, "
            "and route his carries, targets and red-zone work separately — they go to "
            "different teammates more often than not. With no injury report published, "
            "there is nothing to route.</p>"
        )
    else:
        rows = "".join(
            f"<tr><td class='left'>{_esc(r['beneficiary_name'])}</td>"
            f"<td class='left'>{_esc(r['absent_name'])}</td>"
            f"<td class='left'>{_esc(r['work_type'])}</td>"
            f"<td>{float(r['expected_uplift']):.3f}</td>"
            f"<td>{float(r['confidence']):.2f}</td></tr>"
            for r in bene.head(30).iter_rows(named=True)
        )
        parts.append(
            "<table><thead><tr><th>Beneficiary</th><th>Absent</th><th>Work type</th>"
            "<th>Expected uplift</th><th>Confidence</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    parts.append(
        "<footer>Generated by <code>gridiron report</code>. Static HTML — no server "
        "required, by design. Research and analysis only: this produces projections, not "
        "stake sizing, and does not connect to any sportsbook."
        "</footer></body></html>"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")
    return out_path


def default_out_path() -> Path:
    return PROJECT_ROOT / "reports" / "week.html"
