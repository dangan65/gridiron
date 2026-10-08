"""gridiron — typer CLI entry point.

Phase 1 implements ``ingest`` end to end (nflverse + news -> Parquet cache -> DuckDB
views). Phase 2 (``signals``), Phase 3 (``features``), and Phase 4 (``train`` /
``project``) are implemented. Every command past Phase 4 is a stub that fails loud
with a clear "not built yet" message and a nonzero exit code, so `make <target>` fails
clearly rather than with an ImportError or, worse, silently doing nothing.
"""

from __future__ import annotations

from pathlib import Path

import logging

import typer

from gridiron.backtest import calibration as calib_mod
from gridiron.backtest import findings as findings_mod
from gridiron.backtest import report as calib_report
from gridiron.features import build as features_build
from gridiron.ingest import news as news_ingest
from gridiron.ingest import nflverse as nflverse_ingest
from gridiron.ingest import warehouse as warehouse_mod
from gridiron.models import distribution as dist_mod
from gridiron.models import train as train_mod
from gridiron.paths import DUCKDB_PATH, PROJECT_ROOT
from gridiron.signals import build as signals_build

app = typer.Typer(add_completion=False, help="Gridiron — local NFL player-prop projection engine.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("gridiron.cli")

_KNOWN_SOURCES = {"nflverse", "news", "lines", "weather"}
_NOT_YET_BUILT = {
    "lines": (
        "posted prop lines are hand-pasted into data/lines/inbox/ and parsed by "
        "'gridiron lines parse' — this lands in Phase 6, blocked on the Phase 5 "
        "calibration gate. See contracts/lines.md."
    ),
    "weather": (
        "forecast weather (Open-Meteo) is keyless but only needed for upcoming games "
        "and is not built in Phase 1 — history comes entirely from load_pbp/"
        "load_schedules, already covered by the 'nflverse' source."
    ),
}


def _parse_seasons(season: int | None, seasons: str | None) -> list[int]:
    if seasons:
        parsed = sorted({int(s.strip()) for s in seasons.split(",") if s.strip()})
        if not parsed:
            raise typer.BadParameter("--seasons was given but parsed to an empty list")
        return parsed
    if season is not None:
        return [season]
    raise typer.BadParameter("pass --season <year> or --seasons <comma,separated,years>")


@app.command()
def ingest(
    season: int | None = typer.Option(None, help="Single season to ingest, e.g. 2025."),
    seasons: str | None = typer.Option(None, help="Comma-separated seasons, e.g. 2016,2017,2018."),
    week: int | None = typer.Option(
        None, help="Informational only in Phase 1 — nflverse tables are ingested at season grain."
    ),
    sources: str = typer.Option(
        "nflverse", help="Comma-separated: nflverse, news. 'lines'/'weather' are not built yet."
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Force re-pull even if the Parquet cache already covers the season."
    ),
) -> None:
    """Pull nflverse tables (and optionally news RSS) into the Parquet cache, then
    (re)register the DuckDB warehouse views over that cache."""
    years = _parse_seasons(season, seasons)
    wanted = {s.strip() for s in sources.split(",") if s.strip()}

    unknown = wanted - _KNOWN_SOURCES
    if unknown:
        raise typer.BadParameter(f"unknown source(s): {sorted(unknown)} — known: {sorted(_KNOWN_SOURCES)}")

    for not_yet, why in _NOT_YET_BUILT.items():
        if not_yet in wanted:
            typer.echo(f"gridiron: '{not_yet}' source requested but not built yet — {why}", err=True)
            wanted.discard(not_yet)

    if "nflverse" in wanted:
        typer.echo(f"ingesting nflverse tables for seasons {years} (refresh={refresh})")
        summary = nflverse_ingest.ingest_all(years, refresh=refresh)
        for table, counts in summary["tables"].items():
            typer.echo(f"  {table}: {counts}")
        typer.echo(
            f"  snap_counts -> players.pfr_id crosswalk rate: "
            f"{summary['snap_crosswalk_rate']:.4%} (floor "
            f"{nflverse_ingest.SNAP_CROSSWALK_MIN_RATE:.4%})"
        )

        typer.echo("registering DuckDB warehouse views")
        con = warehouse_mod.open_warehouse()
        views = warehouse_mod.register_views(con)
        con.close()
        typer.echo(f"  warehouse: {DUCKDB_PATH} ({len(views)} views: {sorted(views)})")

    if "news" in wanted:
        typer.echo("pulling news/injury RSS feeds")
        news_summary = news_ingest.ingest_news()
        for source, counts in news_summary["sources"].items():
            typer.echo(f"  {source}: {counts}")
        if news_summary["total_new"] == 0:
            typer.echo("  (0 new items — idempotent re-run or feeds unchanged since last pull)")

    typer.echo("done.")


@app.command()
def warehouse() -> None:
    """(Re)register DuckDB views over whatever Parquet cache currently exists, without
    pulling anything new. Useful after a manual cache edit or a partial ingest."""
    con = warehouse_mod.open_warehouse()
    views = warehouse_mod.register_views(con)
    con.close()
    typer.echo(f"warehouse: {DUCKDB_PATH} ({len(views)} views: {sorted(views)})")


@app.command()
def signals(
    season: int | None = typer.Option(None, help="Single season to build signals for, e.g. 2025."),
    seasons: str | None = typer.Option(None, help="Comma-separated seasons, e.g. 2016,2017,2018."),
) -> None:
    """Build Phase 2's availability model: P(active), P(used | active), beneficiary
    mapping, and (live-only) role-change signals, into the `signals` table per
    contracts/signals.md. Trains walk-forward over every season already in the
    warehouse regardless of which seasons are requested here; --season/--seasons only
    controls which seasons' rows are written out."""
    years = _parse_seasons(season, seasons)
    typer.echo(f"building signals for seasons {years} (walk-forward over full warehouse history)")
    summary = signals_build.build_signals(years)

    typer.echo(f"  availability: {summary['availability']['n_rows']} rows")
    typer.echo(f"  usage_given_active: {summary['usage_given_active']['n_rows']} rows")
    typer.echo(f"  beneficiary: {summary['beneficiary']['n_rows']} rows")
    role = summary["role_change"]
    typer.echo(
        f"  role_change (live-only): {role['n_rows']} rows"
        + ("" if role.get("ollama_available") else " — Ollama unavailable, rule-based fallback used")
    )
    typer.echo(f"  per-season row counts: {summary['per_season_row_counts']}")
    typer.echo("done.")


# --- stubs for later phases -------------------------------------------------------
# Each fails loud with a clear message rather than silently doing nothing or raising
# an ImportError, so `make <target>` on an unstarted phase is unambiguous.


def _stub(command: str, phase: str) -> None:
    typer.echo(f"gridiron: '{command}' is not implemented yet — lands in {phase}.", err=True)
    raise typer.Exit(code=1)


@app.command()
def features(
    season: int | None = typer.Option(None, help="Single season to build features for, e.g. 2025."),
    seasons: str | None = typer.Option(None, help="Comma-separated seasons, e.g. 2016,2017,2018."),
) -> None:
    """Build Phase 3's feature table: Opportunity, Efficiency, Environment, and
    Availability (from Phase 2's `signals`), keyed (season, week, player_id), into
    the `features` table per contracts/features.md. Every trailing window is fit
    walk-forward over the full warehouse history regardless of which seasons are
    requested here; --season/--seasons only controls which seasons' rows are written
    out."""
    years = _parse_seasons(season, seasons)
    typer.echo(f"building features for seasons {years} (walk-forward over full warehouse history)")
    con = warehouse_mod.open_warehouse()
    try:
        summary = features_build.build_features(con, years)
    finally:
        con.close()

    typer.echo(f"  columns: {summary['n_columns']}")
    typer.echo(f"  per-season row counts: {summary['per_season_row_counts']}")
    for s in years:
        rates = summary["per_season_null_rates"].get(s, {})
        thin = {c: r for c, r in rates.items() if r > 0.5}
        if thin:
            typer.echo(f"  season {s} — columns >50% null: {thin}")
    typer.echo("done.")


@app.command()
def train(
    season: int | None = typer.Option(None, help="Informational — Phase 4 always trains walk-forward over full history."),
    seasons: str | None = typer.Option(None, help="Comma-separated seasons, e.g. 2016,2017,2018."),
) -> None:
    """Phase 4: fit the two-stage distributional models (LightGBM quantile grid for
    rushing/receiving yards, negative binomial for receptions) walk-forward over the
    full warehouse history, then a final production fit saved to models/. Stage one
    (P(active), P(used | active)) is consumed from Phase 2's signals table via the
    features table, never rebuilt here."""
    years = _parse_seasons(season, seasons) if (season is not None or seasons) else None
    con = warehouse_mod.open_warehouse()
    try:
        summary = train_mod.run_training(con, years or [])
    finally:
        con.close()

    lo, hi = summary["seasons_trained_on"]
    typer.echo(f"trained on seasons {lo}-{hi} ({len(summary['feature_names'])} stage-two features)")
    typer.echo(
        f"receptions NB dispersion: fitted alpha={summary['receptions_fitted_alpha']:.4f} "
        f"(measured var/mean on 'used' pop: {summary['receptions_measured_dispersion_used_pop']['ratio']:.3f}, "
        f"on targets>=3 pop: {summary['receptions_measured_dispersion_targets3']['ratio']:.3f})"
    )
    for target, seasons_metrics in _pooled_metrics(summary["walk_forward"]["per_season_metrics"]).items():
        typer.echo(
            f"  {target}: pooled MAE model={seasons_metrics['mae_model']:.2f} "
            f"baseline={seasons_metrics['mae_baseline']:.2f} (n={seasons_metrics['n']})"
        )
    typer.echo("production calibrator selected per (target, position_group) — see calibrate.py:")
    for target, groups in summary["production_calibrator_diagnostics"].items():
        for group, diag in groups.items():
            typer.echo(f"  {target}/{group}: {diag.get('selected')} (n_pool={diag.get('n_pool')})")
    typer.echo(f"artifacts written to models/ ({dist_mod.MANIFEST_PATH})")
    typer.echo("done.")


def _pooled_metrics(per_season_metrics: dict) -> dict:
    """Pools per-season MAE/RMSE into one number per target, weighted by n."""
    import gridiron.models.distribution as _d

    pooled = {t: {"n": 0, "abs_err_model": 0.0, "abs_err_baseline": 0.0} for t in _d.ALL_TARGETS}
    for _season, per_target in per_season_metrics.items():
        for target, m in per_target.items():
            pooled[target]["n"] += m["n"]
            pooled[target]["abs_err_model"] += m["mae_model"] * m["n"]
            pooled[target]["abs_err_baseline"] += m["mae_baseline"] * m["n"]
    out = {}
    for target, acc in pooled.items():
        if acc["n"] == 0:
            continue
        out[target] = {
            "n": acc["n"],
            "mae_model": acc["abs_err_model"] / acc["n"],
            "mae_baseline": acc["abs_err_baseline"] / acc["n"],
        }
    return out


@app.command()
def project(
    season: int = typer.Option(..., help="Season, e.g. 2025."),
    week: int = typer.Option(..., help="Week."),
    player_id: str = typer.Option(..., help="gsis_id."),
    target: str = typer.Option(..., help="rushing_yards / receiving_yards / receptions"),
    threshold: float = typer.Option(..., help="e.g. 45.5"),
    explain: bool = typer.Option(False, "--explain", help="Print per-feature SHAP attribution too."),
) -> None:
    """P(X > threshold) for one player-week, from the trained Phase 4 artifacts.
    P(X > t) = P(active and used) x P(X > t | used) — the composed contract, queryable
    at any real threshold, not interpolated from stored quantiles."""
    con = warehouse_mod.open_warehouse()
    try:
        row = con.sql(
            f"SELECT * FROM features WHERE season = {season} AND week = {week} "
            f"AND player_id = '{player_id}'"
        ).pl()
    finally:
        con.close()

    if row.height == 0:
        typer.echo(f"no features row for season={season} week={week} player_id={player_id}", err=True)
        raise typer.Exit(code=1)

    predictor = dist_mod.Predictor.load()
    p_over = predictor.predict_over(row, target, threshold)[0]
    typer.echo(f"P({target} > {threshold}) = {p_over:.4f}")

    if explain:
        contributions = predictor.explain_row(row, target)
        typer.echo("top feature attributions (stage-two conditional model):")
        for c in contributions[:10]:
            typer.echo(f"  {c['feature']:<24} shap={c['shap_value']:+.3f}  value={c['feature_value']:.3f}")


@app.command()
def calibrate(
    seasons: str | None = typer.Option(None, help="Informational — Phase 5 always walks forward over full warehouse history."),
    report: str | None = typer.Option("reports/calibration.html", help="Output path for the HTML report."),
) -> None:
    """Phase 5, the calibration gate. Independent season-granular walk-forward over
    the composed probability P(active) x P(used|active) x P(X>t|used), dense threshold
    calibration, interval coverage, P(active) calibrated separately, MAE/RMSE vs the
    naive baseline, segment breakouts, a fresh leakage audit, and a static
    'where this is weakest' / 'open findings' section. Writes reports/calibration.html
    (or --report). Nothing downstream (Phase 6) is permitted to run until this passes."""
    con = warehouse_mod.open_warehouse()
    try:
        result = calib_mod.run_full_report(con)
    finally:
        con.close()

    verdict_html, findings_html, open_findings_html = findings_mod.build_narrative_sections(result)

    out_path = (PROJECT_ROOT / report) if report and not report.startswith("/") else __import__("pathlib").Path(report or "reports/calibration.html")
    calib_report.render_html(result, findings_html, open_findings_html, verdict_html, out_path)

    lo, hi = result["seasons_scored"][0], result["seasons_scored"][-1]
    typer.echo(f"Phase 5 calibration: walk-forward {lo}-{hi} ({len(result['seasons_scored'])} seasons), n={result['n_rows_scored']:,}")
    for target, t in result["targets"].items():
        cov = t["interval_coverage_pooled"]
        typer.echo(f"  {target}: p10-p90 coverage {cov['coverage']:.1%} [{cov['ci_lo_95']:.1%}, {cov['ci_hi_95']:.1%}] (target 80%)")
    typer.echo(f"report written to {out_path}")
    typer.echo("done.")


@app.command()
def backtest(seasons: str | None = typer.Option(None), report: str | None = typer.Option(None)) -> None:
    _stub("backtest", "Phase 5 (the calibration gate)")


@app.command()
def ev(season: int | None = typer.Option(None), report: str | None = typer.Option(None)) -> None:
    _stub("ev", "Phase 6 (lines + de-vig + EV)")


@app.command()
def report(
    season: int = typer.Option(..., help="Season to project, e.g. 2026"),
    week: int = typer.Option(..., help="Week to project"),
    out: str | None = typer.Option(None, help="Output path; defaults to reports/week.html"),
) -> None:
    """Generate the weekly projections board as static HTML (no server, by design)."""
    from gridiron.ingest import warehouse as wh
    from gridiron.report import week as week_report

    out_path = Path(out) if out else week_report.default_out_path()
    con = wh.open_warehouse()
    try:
        written = week_report.build_report(season, week, con, out_path)
    finally:
        con.close()
    typer.echo(f"wrote {written}")
    typer.echo(f"open {written}")


@app.command()
def rankings(refresh: bool = typer.Option(True, help="Re-pull even if today is archived")) -> None:
    """Pull expert consensus rankings (ECR) into the date-stamped archive.

    Display and decision support only -- never a trained feature (D-0006 applies as it
    does to news). See ingest/rankings.py.
    """
    from gridiron.ingest import rankings as rk

    try:
        wrote = rk.ingest_rankings(refresh=refresh)
    except rk.RankingsUnavailable as exc:
        typer.echo(f"rankings unavailable: {exc}")
        raise typer.Exit(code=1) from None
    for date, n in sorted(wrote.items()):
        typer.echo(f"  {date}: {n} players")
    typer.echo("done.")


@app.command()
def waivers(
    season: int = typer.Option(..., help="Season, e.g. 2026"),
    week: int = typer.Option(..., help="Week to project"),
    platform: str | None = typer.Option(None, help="espn/cbs — excludes your own roster"),
    team: str | None = typer.Option(None, help="Your team name, if the league has several"),
    owned_below: float = typer.Option(60.0, help="Roster %% at or below which to treat as available"),
    top: int = typer.Option(25, help="How many to show"),
) -> None:
    """Waiver Central: available players ranked by this model, versus expert consensus."""
    from gridiron.fantasy import board as fantasy_board
    from gridiron.fantasy import waivers as wv
    from gridiron.ingest import warehouse as wh
    from gridiron.models.distribution import Predictor

    con = wh.open_warehouse()
    try:
        mine: set[str] = set()
        if platform:
            mapped, reason = fantasy_board.load_roster(platform, con, season, team)
            if mapped is None:
                typer.echo(f"note: {platform} unavailable — {reason}")
                typer.echo("      showing all available players, including any you already roster.\n")
            else:
                mine = set(mapped.gsis_ids)
                typer.echo(f"excluding {len(mine)} players already on {mapped.team_name}\n")
        table, notes = wv.build(con, season, week, Predictor.load(),
                                rostered_gsis=mine or None,
                                available_below=owned_below, top_n=top)
    finally:
        con.close()

    for n in notes:
        typer.echo(f"note: {n}")
    if table.height == 0:
        raise typer.Exit(code=1)

    typer.echo(f"\n  {'player':22}{'pos':4}{'matchup':12}{'proj':>6}{'own%':>7}{'ECR':>8}{'grade':>7}{'edge':>7}")
    for r in table.iter_rows(named=True):
        edge = r["edge_vs_consensus"]
        own = r["player_owned_avg"]
        typer.echo(
            f"  {str(r['display_name'])[:22]:22}{str(r['position'] or ''):4}"
            f"{str(r['team'])+' v '+str(r['opponent_team'] or ''):12}"
            f"{r['model_pts']:>6.1f}"
            f"{(f'{own:.0f}' if own is not None else '-'):>7}"
            f"{(str(r['pos_rank']) if r['pos_rank'] else '-'):>8}"
            f"{(str(r['start_sit_grade']) if r['start_sit_grade'] else '-'):>7}"
            f"{(f'{edge:+.0f}' if edge is not None else '-'):>7}"
        )
    typer.echo("\n  edge = expert rank minus model rank among these players. Positive means")
    typer.echo("  this model likes him more than consensus does — the only kind of claim")
    typer.echo("  that can beat the room, since consensus favourites are already rostered.")


@app.command()
def fantasy(
    platform: str = typer.Option(..., help="espn or cbs"),
    season: int = typer.Option(..., help="Season, e.g. 2026"),
    week: int = typer.Option(..., help="Week to project"),
    team: str | None = typer.Option(None, help="Your team name; omit if the league has one team"),
) -> None:
    """Read your own fantasy roster and project it. READ-ONLY — never writes to the league.

    Credentials come from .secrets/<platform>.json (gitignored) or GRIDIRON_<PLATFORM>_*
    environment variables, and are never printed. See .secrets/README.md.
    """
    from gridiron.fantasy import board as fantasy_board
    from gridiron.ingest import warehouse as wh
    from gridiron.models.distribution import Predictor

    con = wh.open_warehouse()
    try:
        mapped, reason = fantasy_board.load_roster(platform, con, season, team)
        if mapped is None:
            typer.echo(f"{platform}: unavailable — {reason}")
            raise typer.Exit(code=1)
        features = con.execute(
            "SELECT * FROM features WHERE season = ? AND week = ?", [season, week]
        ).pl()
        if features.height == 0:
            typer.echo(f"no feature rows for {season} week {week} — run `gridiron features` first")
            raise typer.Exit(code=1)
        proj = fantasy_board.project_roster(mapped, features, Predictor.load())
    finally:
        con.close()

    typer.echo(f"\n{mapped.team_name} ({platform})  —  {season} week {week}")
    typer.echo(f"matched {len(mapped.matched)}/{len(mapped.matched) + len(mapped.unmatched)} "
               f"roster players ({mapped.match_rate:.0%})\n")
    if proj.height:
        hdr = f"  {'player':22}{'pos':4}{'slot':6}{'matchup':12}{'rec yd':>7}{'rush yd':>8}{'rec':>6}{'P(act)':>8}"
        typer.echo(hdr)
        names = con_names = None
        for r in proj.sort("receiving_yards", descending=True).iter_rows(named=True):
            pid = r["player_id"]
            nm = next((m["name"] for m in mapped.matched if m["gsis_id"] == pid), pid)
            typer.echo(
                f"  {str(nm)[:22]:22}{str(r['position'] or ''):4}{str(r['slot'] or ''):6}"
                f"{str(r['team'])+' v '+str(r['opponent_team']):12}"
                f"{r['receiving_yards']:>7.1f}{r['rushing_yards']:>8.1f}"
                f"{r['receptions']:>6.1f}{float(r['p_active']):>8.2f}"
            )
    # Unmatched players are named, never silently dropped -- a quietly missing starter
    # reads as "the model has no opinion on him".
    if mapped.unmatched:
        typer.echo(f"\n  unmatched ({len(mapped.unmatched)}) — no projection available:")
        for u in mapped.unmatched:
            typer.echo(f"    {u.get('name')} ({u.get('team') or '?'} {u.get('position') or '?'})")


@app.command()
def weekly(season: int | None = typer.Option(None)) -> None:
    _stub("weekly", "Phase 7 (report + weekly loop)")


lines_app = typer.Typer(help="Posted-line archive (Phase 6).")
app.add_typer(lines_app, name="lines")


@lines_app.command("parse")
def lines_parse(week_dir: str = typer.Option("data/lines/inbox")) -> None:
    _stub("lines parse", "Phase 6 (lines + de-vig + EV)")


if __name__ == "__main__":
    app()
