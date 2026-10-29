"""The weekly projections board — `reports/week.html`.

Replaces the EV board the original Phase 7 specified: the project's scope changed on
2026-09-22 to projections only, with no posted lines and no expected value anywhere.

Three rules govern what this page is allowed to say.

**It shows the model's calibration record next to its current claims**, read from the
last gate run (``reports/calibration_summary.json``), never typed into this file.

**It says how fresh its inputs are and whether the week is still ahead.** A board built
on last week's injuries, or for a week already played, looks exactly like a good board
unless it says so (AUDIT.md H5/H6).

**It never claims to beat a market.** There is no line archive, no prop-price history,
and no forward test against prices. This page reports what the model thinks, and how
honest that has been. Nothing more.
"""

from __future__ import annotations

import html
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import duckdb
import polars as pl

from gridiron.ingest import news as news_mod
from gridiron.models.distribution import Predictor
from gridiron.paths import (
    FEATURES_DIR,
    NEWS_RAW_DIR,
    NFLVERSE_RAW_DIR,
    OOS_PREDICTIONS_PATH,
    PROJECT_ROOT,
    SIGNALS_DIR,
)
from gridiron.report import forward_log as fl
from gridiron.report import player_panel as pp
from gridiron.report import ui
from gridiron.signals import news_resolve as nr
from gridiron.signals.availability import load_kickoffs

logger = logging.getLogger("gridiron.report.week")

#: Written by `gridiron calibrate`; the board quotes its measured numbers from here.
CALIBRATION_SUMMARY_PATH = PROJECT_ROOT / "reports" / "calibration_summary.json"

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
_TOP_N = 40

def _esc(x: object) -> str:
    return html.escape(str(x))


def load_week(con: duckdb.DuckDBPyConnection, season: int, week: int) -> pl.DataFrame:
    df = con.execute(
        "SELECT * FROM features WHERE season = ? AND week = ?", [season, week]
    ).pl()
    names = con.execute("SELECT gsis_id AS player_id, display_name FROM players").pl()
    return df.join(names, on="player_id", how="left")


def _safe_href(url: object) -> str:
    """Only http(s) links are rendered as links; anything else from a feed (e.g.
    ``javascript:``) is dropped to ``#`` (AUDIT.md F9)."""
    u = str(url or "")
    return html.escape(u) if urlparse(u).scheme in ("http", "https") else "#"


def week_state(con: duckdb.DuckDBPyConnection, season: int, week: int) -> dict:
    """Games scheduled, games final, and which teams have already kicked off."""
    rows = con.execute(
        """
        SELECT home_team, away_team, result IS NOT NULL AS final
        FROM schedules WHERE season = ? AND week = ? AND game_type = 'REG'
        """,
        [season, week],
    ).fetchall()
    final_teams = {t for h, a, f in rows if f for t in (h, a)}
    return {"n_games": len(rows), "n_final": sum(1 for r in rows if r[2]), "final_teams": final_teams,
            "teams": {t for h, a, _ in rows for t in (h, a)}}


def next_unplayed_week(con: duckdb.DuckDBPyConnection, season: int) -> int | None:
    """The earliest regular-season week with a game not yet final — the week a board is
    for, absent an explicit choice. Replaces the Makefile's hard-coded ``WEEK ?= 3``."""
    row = con.execute(
        "SELECT MIN(week) FROM schedules WHERE season = ? AND game_type = 'REG' AND result IS NULL",
        [season],
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def _injury_state(con: duckdb.DuckDBPyConnection, season: int, week: int, teams: set[str]) -> dict:
    """Which teams playing this week have any designation on file.

    Counting injury *rows* was wrong: the feed carries practice-only rows with a null
    ``report_status`` from Wednesday on, so a Thursday pull read "257 designations
    loaded" while not one player was designated (AUDIT.md H5). The game designation
    (Out/Doubtful/Questionable) is what the model uses, and it publishes per team —
    usually Friday, Thursday for a Thursday game."""
    rows = con.execute(
        """
        SELECT team, COUNT(*) FILTER (WHERE report_status IS NOT NULL) AS n_designated
        FROM injuries WHERE season = ? AND week = ?
        GROUP BY team
        """,
        [season, week],
    ).fetchall()
    designated = {t: int(n) for t, n in rows if n}
    with_report = sorted(t for t in teams if t in designated)
    without = sorted(t for t in teams if t not in designated)
    return {"teams_with": with_report, "teams_without": without, "n_designations": sum(designated.values())}


def _mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%d %H:%M UTC")
    except FileNotFoundError:
        return None


def data_freshness(season: int, predictor: Predictor) -> list[tuple[str, str | None]]:
    """When each input was last written. File times stand in for fetch times on the
    raw cache: a season file is rewritten exactly when it is pulled."""
    items = [
        (f"Injuries ({season})", _mtime(NFLVERSE_RAW_DIR / "injuries" / f"{season}.parquet")),
        (f"Rosters ({season})", _mtime(NFLVERSE_RAW_DIR / "rosters_weekly" / f"{season}.parquet")),
        (f"Schedules/results ({season})", _mtime(NFLVERSE_RAW_DIR / "schedules" / f"{season}.parquet")),
        (f"Box scores ({season})", _mtime(NFLVERSE_RAW_DIR / "player_stats" / f"{season}.parquet")),
        ("Signals", _mtime(SIGNALS_DIR / f"{season}.parquet")),
        ("Features", _mtime(FEATURES_DIR / f"{season}.parquet")),
        ("Model trained", (predictor.manifest.get("provenance") or {}).get("created_at")),
    ]
    news_files = sorted(NEWS_RAW_DIR.glob("*/archive.parquet"))
    items.append(("News archive", max((m for m in map(_mtime, news_files) if m), default=None)))
    return items


def _coverage_line() -> str:
    try:
        summary = json.loads(CALIBRATION_SUMMARY_PATH.read_text())
        cov = summary["coverage_two_sided_calibrated"]
        figs = " / ".join(f"{cov[t]['coverage'] * 100:.1f}%" for t in ("rushing_yards", "receiving_yards", "receptions"))
        line = (
            f"Two-sided interval coverage is <b>{figs}</b> (rushing / receiving / receptions) against "
            f"an 80% target, measured by the gate run of {summary.get('generated_at', 'unknown date')}"
        )
        # Say when a point projection is no better than a trailing-3 average (D-0056).
        weak = []
        for t, m in (summary.get("mae_vs_baseline") or {}).items():
            if m.get("mae_model") and m.get("mae_baseline") and m["mae_model"] >= m["mae_baseline"] * 0.99:
                weak.append(f"{_TARGET_LABELS.get(t, t).lower()} ({(1 - m['mae_model'] / m['mae_baseline']) * 100:+.1f}%)")
        if weak:
            line += (
                "; the point projection for <b>" + ", ".join(weak) + "</b> is no more accurate than a "
                "trailing 3-game average, so treat those 'If he plays' numbers as a baseline, not an edge"
            )
        return line
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return (
            "interval coverage: <b>no gate summary on disk</b> — run <code>gridiron calibrate</code>; "
            "until then no coverage figure is quoted here"
        )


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
    # Resolved from NEWS_RAW_DIR, not the working directory: run from anywhere else the
    # old relative glob found nothing and the board said "no news" (AUDIT.md F4).
    files = sorted(NEWS_RAW_DIR.glob("*/archive.parquet"))
    empty = pl.DataFrame()
    if not files:
        return empty, empty
    items = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed").unique(
        subset=["source", "url"]
    )
    # Instruction-shaped items are archived inert and never shown or acted on (D-0015).
    # Re-checked here so rows archived before a pattern existed are caught too (F3).
    flagged = [news_mod.is_suspicious(t, sm) for t, sm in zip(items["title"], items["summary"], strict=True)]
    items = items.filter(~pl.Series(flagged))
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
            f"<li><a href='{_safe_href(r.get('url'))}' target='_blank' rel='noopener noreferrer'>"
            f"{_esc(str(r.get('title'))[:120])}</a>"
            f" <span class='src'>{_esc(r.get('source'))}{' · ' + when if when else ''}</span></li>"
        )
    return f"<ul class='newslist'>{''.join(lis)}</ul>"


_SHAP_TARGET = {"QB": "rushing_yards", "RB": "rushing_yards", "WR": "receiving_yards", "TE": "receiving_yards"}


def _kickoffs_utc(con: duckdb.DuckDBPyConnection, season: int, week: int) -> pl.DataFrame:
    k = load_kickoffs(con, season, season).filter(pl.col("week") == week)
    return k.with_columns(
        pl.col("kickoff").dt.replace_time_zone("America/New_York", ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone("UTC").alias("kickoff_utc")
    ).select(["team", "kickoff_utc"])


def _log_forward(df: pl.DataFrame, predictor: Predictor, con: duckdb.DuckDBPyConnection,
                 season: int, week: int, generated_at: datetime) -> int:
    """Append this board's pre-kickoff projections to the forward log (M1). Rows whose
    game has kicked off are refused by ``forward_log.append``."""
    targets = ("receiving_yards", "rushing_yards", "receptions")
    preds = df.select(["season", "week", "player_id", "team"]).with_columns(
        [pl.Series(f"_p_{t}", predictor.predict_active_mean(df, t)) for t in targets]
    )
    base = preds.join(_kickoffs_utc(con, season, week), on="team", how="inner")
    if base.height == 0:
        return 0
    model = str((predictor.manifest.get("provenance") or {}).get("created_at"))
    out = pl.concat([
        base.select(
            "season", "week", "player_id", "team", "kickoff_utc",
            pl.lit(t).alias("target"), pl.col(f"_p_{t}").alias("active_pred"),
        )
        for t in targets
    ]).with_columns(pl.lit(generated_at).alias("generated_at"), pl.lit(model).alias("model_created_at"))
    return fl.append(out)


def _fantasy(con, season: int, week: int, df: pl.DataFrame, predictor: Predictor, td_coefs: dict) -> dict:
    """Your leagues: lineup + waivers per platform, or the reason a platform is
    unavailable. Read-only; failures are shown on the page, never swallowed."""
    from gridiron.fantasy import board as fb
    from gridiron.fantasy import scoring
    from gridiron.fantasy import startsit as ss
    from gridiron.fantasy import waivers as wv

    out: dict = {}
    for plat in ("espn", "cbs"):
        mapped, reason = fb.load_roster(plat, con, season, None)
        if mapped is None:
            out[plat] = {"error": reason}
            continue
        rules = scoring.league_rules(plat)
        res = ss.recommend(mapped, ss.score_players(mapped, df, predictor, rules, td_coefs))
        taken, why = fb.league_rostered(plat, con, season)
        exclude = (taken or set()) | set(mapped.gsis_ids)
        wtable, wnotes = wv.build(con, season, week, predictor, rostered_gsis=exclude or None,
                                  top_n=40, rules=rules, td_coefs=td_coefs)
        if taken is None:
            wnotes = [f"league rosters unavailable ({why}) — only your own players are excluded", *wnotes]
        out[plat] = {"team": mapped.team_name, "rules": rules, "lineup": res, "waivers": wtable, "wnotes": wnotes}
    return out


def _player_templates(df, predictor, con, season, news, forward, oos, live_actuals, played_team_weeks) -> str:
    parts = []
    for r in df.iter_rows(named=True):
        pid = r["player_id"]
        player_played = {w for (w, tm) in played_team_weeks if tm == r["team"]}
        rec = pp.track_record(forward, pid, season, player_played, live_actuals) if forward.height else pl.DataFrame()
        source = "forward"
        if rec.height == 0:
            rec = pp.track_record(oos, pid, season, player_played, live_actuals)
            source = "backtest"
        has_news = bool(news.height) and news.filter(pl.col("gsis_id") == pid).height > 0
        shap_target = _SHAP_TARGET.get(r.get("position"), "receiving_yards")
        drivers = None
        if float(r.get("p_active") or 0) >= 0.5:
            try:
                drivers = predictor.explain_row(df.filter(pl.col("player_id") == pid), shap_target)
            except Exception as exc:  # noqa: BLE001 — a panel without drivers is fine; silence is not
                logger.warning("SHAP drivers unavailable for %s (%s): %s", pid, shap_target, exc)
        label = f"Track record ({source})" if rec.height else "Track record"
        parts.append(
            f"<template id='tpl-{_esc(pid)}'>"
            f"<div class='player' style='margin-bottom:6px'>{ui.pos_pill(r.get('position'))}"
            f"<h2 style='margin:0;font-size:20px'>{_esc(r.get('display_name'))}</h2></div>"
            f"<p class='muted'>{_esc(r['team'])} vs {_esc(r['opponent_team'])}</p>"
            f"<p>{pp.generate_summary(r, rec)}</p>"
            f"<p class='muted small'>{pp.usage_summary(r)}</p>"
            f"<h3>{label}</h3>{pp.render_track_record(rec)}"
            f"{pp.render_drivers(drivers)}"
            f"<p class='muted small'>Drivers shown for {_esc(_TARGET_LABELS[shap_target].lower())}.</p>"
            f"{('<h3>News</h3>' + _news_block(pid, news)) if has_news else ''}"
            f"</template>"
        )
    return "".join(parts)


def build_report(season: int, week: int, con: duckdb.DuckDBPyConnection, out_path: Path,
                 log_forward: bool = True, fantasy: bool = True) -> Path:
    from gridiron.fantasy import scoring, td_estimate

    df = load_week(con, season, week)
    if df.height == 0:
        raise ValueError(f"no feature rows for {season} week {week} — run `gridiron features` first")
    df = df.filter(pl.col("position").is_in(["QB", "RB", "WR", "TE"]))
    predictor = Predictor.load()
    generated_at = datetime.now(UTC)
    state = week_state(con, season, week)
    injury = _injury_state(con, season, week, state["teams"])
    bene = _beneficiary_rows(con, season, week)
    news, overrides = load_player_news(con, season)
    upcoming = next_unplayed_week(con, season)
    td_coefs = td_estimate.fit(con, season)
    leagues = _fantasy(con, season, week, df, predictor, td_coefs) if fantasy else {}
    league_rules = next((v["rules"] for v in leagues.values() if "rules" in v), None)
    rules = league_rules or scoring.default_rules("no league connected")

    # ---- projections for every skill player ------------------------------------------
    T = ("receiving_yards", "rushing_yards", "receptions")
    proj = df.with_columns(
        [pl.Series(f"a_{t}", predictor.predict_active_mean(df, t)) for t in T]
        + [pl.Series("td_est", td_estimate.estimate(td_coefs, df))]
    )
    p = rules.points
    proj = proj.with_columns(
        (pl.col("a_receptions") * p["reception"] + pl.col("a_receiving_yards") * p["rec_yd"]
         + pl.col("a_rushing_yards") * p["rush_yd"] + pl.col("td_est") * 0.5 * (p["rush_td"] + p["rec_td"])).alias("pts_if_plays")
    ).with_columns((pl.col("pts_if_plays") * pl.col("p_active").fill_null(0.0)).alias("exp_pts"))
    proj = proj.sort("exp_pts", descending=True)
    probs = {t: {th: predictor.predict_over(proj, t, float(th)) for th in _THRESHOLDS[t]} for t in T}

    has_news = set(news["gsis_id"].to_list()) if news.height else set()

    def news_mark(pid: str) -> str:
        return f" <a class='newsflag' href='#news-{_esc(pid)}'>news</a>" if pid in has_news else ""

    # ---- views ------------------------------------------------------------------------
    views: list[str] = []
    final_all = state["n_games"] and state["n_final"] == state["n_games"]
    week_chip = (
        "<span class='chip bad'><span class='dot'></span>Week played</span>" if final_all else
        f"<span class='chip warn'><span class='dot'></span>{state['n_final']}/{state['n_games']} games final</span>" if state["n_final"] else
        "<span class='chip good'><span class='dot'></span>Upcoming</span>"
    )
    inj_tone = "bad" if not injury["teams_with"] else "warn" if injury["teams_without"] else "good"
    inj_chip = f"<span class='chip {inj_tone}'><span class='dot'></span>Injury reports {len(injury['teams_with'])}/{len(state['teams'])}</span>"

    # Dashboard
    dash = [f"<section class='view' id='v-dashboard' data-title='Dashboard'><h2>{season} Week {week}</h2>"
            "<p class='lede'>This model's own projections and calibrated probabilities — no posted lines, no "
            "expected value, no picks. Every number here comes with its measured track record.</p>"]
    if final_all:
        dash.append(ui.callout("bad", f"<b>Week {week} has been played</b> — every game is final in the data on disk. "
                    + (f"The next unplayed week is <b>{upcoming}</b>; run <code>make weekly</code>." if upcoming else "")))
    elif upcoming is not None and week != upcoming:
        dash.append(ui.callout("warn", f"<b>Not the next week.</b> The next unplayed week is {upcoming}; this board is for week {week}."))
    if not injury["teams_with"]:
        dash.append(ui.callout("bad", "<b>No injury designations yet.</b> Every player reads <code>NoReport</code> — this is the "
                    "everyone-healthy case. Re-run after Friday's report."))
    elif injury["teams_without"]:
        dash.append(ui.callout("warn", f"<b>Injury report partial:</b> designations on file for {len(injury['teams_with'])} of "
                    f"{len(state['teams'])} teams. Still waiting on: {_esc(', '.join(injury['teams_without']))}."))
    try:
        cs = json.loads(CALIBRATION_SUMMARY_PATH.read_text())
        cov = cs["coverage_two_sided_calibrated"]
        cov_v = " / ".join(f"{cov[t]['coverage'] * 100:.0f}" for t in ("rushing_yards", "receiving_yards", "receptions"))
        agree = (cs.get("calibrator_agreement") or {}).get("agree")
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        cov_v, agree = "—", None
    fresh = dict(data_freshness(season, predictor))
    dash.append("<div class='grid g4' style='margin-bottom:16px'>"
                + ui.kpi("Week status", f"{state['n_final']}/{state['n_games']}", "games final", "bad" if final_all else "good")
                + ui.kpi("Injury reports", f"{len(injury['teams_with'])}/{len(state['teams'])}", "teams with designations", inj_tone)
                + ui.kpi("Interval coverage", f"{cov_v}%", "rush / rec / receptions vs 80% target", "warn")
                + ui.kpi("Calibration gate", "Agrees" if agree else "Check", "served = validated calibrators", "good" if agree else "bad")
                + "</div>")
    # my-team teaser
    teaser = []
    for plat, v in leagues.items():
        if "error" in v:
            teaser.append(f"<p class='muted'><b>{plat.upper()}</b>: unavailable — {_esc(v['error'])}</p>")
            continue
        changes = [r for r in v["lineup"].rows if r["change"]]
        line = (", ".join(f"start <b>{_esc(r['pick']['name'])}</b>" + (f" over {_esc(r['replaces'])}" if r.get("replaces") else "")
                          for r in changes) or "your current lineup is already the best by the model")
        teaser.append(f"<p><b>{_esc(v['team'])}</b> ({plat.upper()}): {line}. <a href='#team'>Open →</a></p>")
    dash.append(ui.card(f"{ui.icon('team')} My team", "".join(teaser) or "<p class='muted'>No league connected. Run <code>gridiron espn-login</code>.</p>"))
    tops = []
    for pos in ("QB", "RB", "WR", "TE"):
        sub = proj.filter(pl.col("position") == pos).head(6)
        rows = "".join(
            f"<tr><td class='rank'>{i + 1}</td>{ui.player_cell(r['player_id'], r['display_name'], pos, r['team'], r['opponent_team'], ui.status_tag(r['report_status']))}"
            f"{ui.num(r['exp_pts'])}</tr>" for i, r in enumerate(sub.iter_rows(named=True)))
        tops.append(ui.card(f"Top {pos}", f"<div class='tablewrap'><table class='t'><thead><tr><th class='l'>#</th><th class='l'>Player</th><th>Exp pts</th></tr></thead><tbody>{rows}</tbody></table></div>"))
    dash.append("<div class='grid g2'>" + "".join(tops) + "</div>")
    dash.append(ui.card("Data as of", "<ul class='small'>" + "".join(f"<li>{_esc(k)}: <b>{_esc(v or 'missing')}</b></li>" for k, v in fresh.items()) + "</ul>"))
    dash.append("</section>")
    views.append("".join(dash))

    # My team
    team = ["<section class='view' id='v-team' data-title='My Team — Start/Sit'><h2>Start / Sit</h2>"
            "<p class='lede'>Best RB/WR/TE/flex lineup from your roster by expected points under your league's scoring. "
            "Expected = P(active) × points if he plays. QB, K and D/ST are not compared — not modelled.</p>"]
    if not leagues:
        team.append(ui.callout("info", "Fantasy leagues were not read for this build."))
    for plat, v in leagues.items():
        if "error" in v:
            team.append(ui.card(f"{plat.upper()}", ui.callout("warn", f"Source unavailable — {_esc(v['error'])}")))
            continue
        res = v["lineup"]
        rows = []
        slot_order = {k: i for i, k in enumerate(("QB", "RB", "WR", "TE", "RB/WR", "WR/TE", "FLEX", "OP", "D/ST", "K"))}
        for r in sorted(res.rows, key=lambda r: slot_order.get(r["slot"], 99)):
            pk = r["pick"] or {}
            pr = pk.get("proj") or {}
            cls = " class='change'" if r["change"] else ""
            tag = "<span class='tag new'>START</span>" if r["change"] else ""
            if pk.get("gsis_id") and pr:
                pc = ui.player_cell(pk["gsis_id"], pk.get("name"), pk.get("position"), pr.get("team"), pr.get("opponent_team"), ui.status_tag(pr.get("report_status")) + tag)
            else:
                pc = f"<td class='l'><div class='player'>{ui.pos_pill(pk.get('position'))}<b>{_esc(pk.get('name') or '—')}</b></div></td>"
            note = _esc(r["note"]) + (f" Bench {_esc(r['replaces'])}." if r.get("replaces") else "")
            rows.append(f"<tr{cls}><td class='l'><span class='pos flex'>{_esc(r['slot'])}</span></td>{pc}"
                        f"{ui.num(pr.get('expected_pts'))}{ui.num(pr.get('p_active'), '{:.0%}')}"
                        f"{ui.num(pr.get('td_est'), '{:.2f}')}<td class='l muted small'>{note}</td></tr>")
        bench = [b for b in res.bench if b.get("proj")]
        brow = "".join(
            f"<tr>{ui.player_cell(b['gsis_id'], b['name'], b.get('position'), b['proj'].get('team'), b['proj'].get('opponent_team'), ui.status_tag(b['proj'].get('report_status')))}"
            f"{ui.num(b['proj']['expected_pts'])}{ui.num(b['proj']['p_active'], '{:.0%}')}</tr>"
            for b in sorted(bench, key=lambda b: -b["proj"]["expected_pts"]))
        body = (f"<p class='muted small'>Scoring: {_esc(v['rules'].label())}</p>"
                + ui.table(f"lineup-{plat}", [("Slot", "l"), ("Player", "l"), ("Exp pts", ""), ("P(active)", ""), ("TD est", ""), ("Note", "l")], rows)
                + "<h3 style='margin-top:16px'>Bench</h3>"
                + ui.table(f"bench-{plat}", [("Player", "l"), ("Exp pts", ""), ("P(active)", "")], [brow])
                + "".join(f"<p class='muted small'>{_esc(n)}</p>" for n in res.notes + v["rules"].notes))
        team.append(ui.card(f"{_esc(v['team'])} <span class='muted'>· {plat.upper()}</span>", body))
    team.append(ui.callout("info", f"<b>{_esc(td_estimate.LABEL)}.</b> Yards and receptions come from the calibrated model; the TD term does not."))
    team.append("</section>")
    views.append("".join(team))

    # Waivers
    wv_ = ["<section class='view' id='v-waivers' data-title='Waiver Wire'><h2>Waiver wire</h2>"
           "<p class='lede'>Players nobody in your league rosters, ranked by this model's expected points, next to expert consensus. "
           "<b>Edge</b> = consensus rank minus model rank within this pool; positive means the model likes him more.</p>"]
    any_w = False
    for plat, v in leagues.items():
        if "error" in v:
            continue
        any_w = True
        w = v["waivers"]
        if w.height == 0:
            wv_.append(ui.card(plat.upper(), "<p class='muted'>Nothing under the availability threshold.</p>"))
            continue
        rows = []
        for i, r in enumerate(w.iter_rows(named=True)):
            edge = r.get("edge_vs_consensus")
            rows.append(
                f"<tr data-pos='{_esc(r['position'])}'><td class='rank'>{i + 1}</td>"
                f"{ui.player_cell(r['player_id'], r['display_name'], r['position'], r['team'], r['opponent_team'], ui.status_tag(r.get('report_status')))}"
                f"{ui.num(r['model_pts'])}{ui.num(r.get('p_active'), '{:.0%}')}{ui.num(r.get('player_owned_avg'), '{:.0f}%')}"
                f"<td>{_esc(r.get('pos_rank') or '—')}</td><td>{_esc(r.get('start_sit_grade') or '—')}</td>"
                f"{ui.num(edge, '{:+.0f}')}</tr>")
        wv_.append(ui.card(f"{_esc(v['team'])} <span class='muted'>· {plat.upper()}</span>",
                           ui.toolbar(f"waivers-{plat}") + ui.table(f"waivers-{plat}", [("#", "l"), ("Player", "l"), ("Exp pts", ""), ("P(active)", ""), ("Rostered", ""), ("ECR", ""), ("Grade", ""), ("Edge", "")], rows)
                           + "".join(f"<p class='muted small'>{_esc(n)}</p>" for n in v["wnotes"])))
    if not any_w:
        wv_.append(ui.callout("info", "Connect a league (<code>gridiron espn-login</code>) to see players available in your league."))
    wv_.append("</section>")
    views.append("".join(wv_))

    # Projections
    rows = []
    for i, r in enumerate(proj.iter_rows(named=True)):
        rows.append(
            f"<tr data-pos='{_esc(r['position'])}'><td class='rank'>{i + 1}</td>"
            f"{ui.player_cell(r['player_id'], r['display_name'], r['position'], r['team'], r['opponent_team'], ui.status_tag(r['report_status']) + news_mark(r['player_id']))}"
            f"{ui.num(r['exp_pts'])}{ui.num(r['p_active'], '{:.0%}')}"
            f"{ui.num(r['a_receptions'])}{ui.num(r['a_receiving_yards'])}{ui.num(r['a_rushing_yards'])}{ui.num(r['td_est'], '{:.2f}')}</tr>")
    views.append(
        "<section class='view' id='v-projections' data-title='Projections'><h2>Projections</h2>"
        f"<p class='lede'>Every rostered skill player. <b>Exp pts</b> folds in his chance of playing. "
        f"Scoring: {_esc(rules.label())}. QB passing is not modelled, so QB points are rushing-only.</p>"
        + ui.toolbar("proj") + ui.table("proj", [("#", "l"), ("Player", "l"), ("Exp pts", ""), ("P(active)", ""), ("Rec", ""), ("Rec yds", ""), ("Rush yds", ""), ("TD est", "")], rows)
        + "</section>")

    # Probabilities
    prob_cards = []
    for t in T:
        allowed = _POSITIONS_FOR[t]
        sub_idx = [i for i, ppos in enumerate(proj["position"].to_list()) if ppos in allowed]
        order = sorted(sub_idx, key=lambda i: -proj[f"a_{t}"][i])[:_TOP_N]
        prow = []
        for i in order:
            r = proj.row(i, named=True)
            cells = "".join(ui.prob_cell(float(probs[t][th][i])) for th in _THRESHOLDS[t])
            prow.append(f"<tr data-pos='{_esc(r['position'])}'>"
                        f"{ui.player_cell(r['player_id'], r['display_name'], r['position'], r['team'], r['opponent_team'], ui.status_tag(r['report_status']))}"
                        f"{cells}</tr>")
        heads = [("Player", "l")] + [(f"P(>{th})", "") for th in _THRESHOLDS[t]]
        segs = ("ALL", *allowed)
        prob_cards.append(ui.card(_TARGET_LABELS[t], ui.toolbar(f"prob-{t}", segs, search=False) + ui.table(f"prob-{t}", heads, prow)))
    views.append(
        "<section class='view' id='v-probabilities' data-title='Probabilities'><h2>Threshold probabilities</h2>"
        f"<p class='lede'>Calibrated P(X &gt; t), unconditional (a scratch loses the question). {_coverage_line()}. "
        "<i>excl.</i> = not served (TE receptions below 2.5, D-0036).</p>" + "".join(prob_cards) + "</section>")

    # News & injuries
    nv = ["<section class='view' id='v-news' data-title='Injuries & News'><h2>Injuries &amp; news</h2>"
          "<p class='lede'>Injury designations feed the model. News is shown for reading only — live, unvalidated, never a feature.</p>"]
    nv.append(ui.card("Injury report by team",
              f"<p><b>Designations on file:</b> {_esc(', '.join(injury['teams_with']) or 'none yet')}</p>"
              f"<p class='muted'><b>Waiting on:</b> {_esc(', '.join(injury['teams_without']) or '—')}</p>"))
    if overrides.height:
        nv.append(ui.card("News-reported designations <span class='muted'>· not priced by the model</span>", "".join(
            f"<p><span class='tag out'>{_esc(o['designation'])}</span> <a href='{_safe_href(o.get('url'))}' target='_blank' rel='noopener noreferrer'>"
            f"{_esc(str(o.get('title'))[:120])}</a> <span class='muted small'>{_esc(o.get('source'))}</span></p>"
            for o in overrides.head(20).iter_rows(named=True))))
    if news.height:
        named = news.join(con.execute("SELECT gsis_id, display_name FROM players").pl(), on="gsis_id", how="left")
        blocks = []
        for pid, grp in named.group_by("gsis_id"):
            pid = pid[0] if isinstance(pid, tuple) else pid
            blocks.append(f"<details class='newsitem' id='news-{_esc(pid)}'><summary>{_esc(grp['display_name'][0] or pid)} "
                          f"<span class='muted small'>({grp.height})</span></summary>{_news_block(pid, named)}</details>")
        nv.append(ui.card(f"Player news <span class='muted'>· {news.height} items, {named['gsis_id'].n_unique()} players</span>", "".join(sorted(blocks))))
    else:
        nv.append(ui.card("Player news", "<p class='muted'>No archived news resolved to a rostered skill player.</p>"))
    nv.append("</section>")
    views.append("".join(nv))

    # Beneficiaries
    brows = [f"<tr><td class='l'>{_esc(r['beneficiary_name'])}</td><td class='l'>{_esc(r['absent_name'])}</td>"
             f"<td class='l'>{_esc(r['work_type'])}</td>{ui.num(float(r['expected_uplift']) * 100, '{:+.1f} pts')}{ui.num(float(r['confidence']), '{:.2f}')}</tr>"
             for r in bene.head(60).iter_rows(named=True)]
    views.append(
        "<section class='view' id='v-beneficiaries' data-title='Beneficiaries'><h2>Who absorbs the work</h2>"
        "<p class='lede'>When a player with a real role is listed Out or Doubtful, his carries, targets and red-zone work are routed "
        "to teammates who historically absorbed them — learned only from earlier weeks.</p>"
        + (ui.table("bene", [("Beneficiary", "l"), ("Absent", "l"), ("Work", "l"), ("Share uplift", ""), ("Confidence", "")], brows)
           if brows else ui.callout("info", "None this week — no Out/Doubtful player with a learned pair yet."))
        + "</section>")

    # Model
    views.append(
        "<section class='view' id='v-model' data-title='Model & Methodology'><h2>Model &amp; methodology</h2>"
        "<p class='lede'>How honest these numbers have been, measured walk-forward over 10 seasons.</p>"
        + ui.card("Measured weaknesses", f"<p>{_coverage_line()}.</p><p>TE receptions below 2.5 is not served (D-0036). "
                  "QB rushing at 19.5 is a named weak slice. Touchdowns use an unvalidated red-zone estimate.</p>"
                  "<p>Full detail: <a href='calibration.html'>calibration report</a> · <code>AUDIT.md</code> · <code>DECISIONS.md</code>.</p>")
        + ui.card("What this is not", "<p>No posted lines, no expected value, no claim of edge, no stake sizing. "
                  "Research and analysis only; nothing connects to a sportsbook.</p>")
        + "</section>")

    # ---- player drawer content ----------------------------------------------------------
    forward = fl.load_latest()
    oos = pp.load_oos(OOS_PREDICTIONS_PATH)
    live_actuals = pp.load_live_actuals(con, season)
    played_team_weeks = {
        (int(r[0]), str(r[1]))
        for r in con.execute(
            """SELECT week, home_team FROM schedules WHERE season = ? AND game_type = 'REG' AND result IS NOT NULL
               UNION ALL SELECT week, away_team FROM schedules WHERE season = ? AND game_type = 'REG' AND result IS NOT NULL""",
            [season, season]).fetchall()
    }
    templates = _player_templates(proj, predictor, con, season, news, forward, oos, live_actuals, played_team_weeks)

    nav = [("dashboard", "Dashboard", "dashboard", ""),
           ("#group", "Fantasy", "", ""),
           ("team", "My Team", "team", ""), ("waivers", "Waiver Wire", "waivers", ""),
           ("#group", "Projections", "", ""),
           ("projections", "Projections", "projections", str(proj.height)),
           ("probabilities", "Probabilities", "probabilities", ""),
           ("#group", "Context", "", ""),
           ("news", "Injuries & News", "news", str(news.height) if news.height else ""),
           ("beneficiaries", "Beneficiaries", "beneficiaries", str(bene.height) if bene.height else ""),
           ("model", "Model & Method", "model", "")]
    page = ui.shell(
        f"Gridiron — {season} Week {week}",
        f"{season} · Week {week} · generated {generated_at.strftime('%a %b %d, %H:%M UTC')}",
        nav, views, week_chip + inj_chip, templates,
        "Static page · no server · research only.<br>Re-run <code>make weekly</code> after Friday's injury report.",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    if log_forward:
        n = _log_forward(df, predictor, con, season, week, generated_at)
        logger.info("forward log: %d pre-kickoff rows appended", n)
    return out_path


def default_out_path() -> Path:
    return PROJECT_ROOT / "reports" / "week.html"
