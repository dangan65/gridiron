"""gridiron — typer CLI entry point.

Pipeline: ``ingest`` (nflverse + news -> Parquet cache -> DuckDB views) -> ``signals``
-> ``features`` -> ``train`` -> ``calibrate`` (the gate) -> ``report`` (the weekly
board). ``weekly`` chains the live part. Read-only fantasy views: ``fantasy``,
``waivers``, ``rankings``.

The posted-lines / EV scope was cancelled (D-0048); its stub commands were removed.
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
# httpx logs every request URL at INFO, query string included. The CBS fantasy API
# takes its access token as a query parameter, so at INFO the token was written to
# stderr — and under cron, to a log file (AUDIT.md E9). Never lower these.
for _noisy in ("httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger("gridiron.cli")

_KNOWN_SOURCES = {"nflverse", "news"}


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
    sources: str = typer.Option("nflverse", help="Comma-separated: nflverse, news."),
    refresh: bool = typer.Option(
        False, "--refresh",
        help="Re-pull finished seasons from the network too. The current season is always re-pulled.",
    ),
) -> None:
    """Pull nflverse tables (and optionally news RSS) into the Parquet cache, then
    (re)register the DuckDB warehouse views over that cache."""
    years = _parse_seasons(season, seasons)
    wanted = {s.strip() for s in sources.split(",") if s.strip()}

    unknown = wanted - _KNOWN_SOURCES
    if unknown:
        raise typer.BadParameter(f"unknown source(s): {sorted(unknown)} — known: {sorted(_KNOWN_SOURCES)}")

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
        if news_summary.get("failed"):
            typer.echo(f"  unavailable this run: {sorted(news_summary['failed'])}", err=True)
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
def train() -> None:
    """Phase 4: fit the composed distributional models (LightGBM quantile grid for
    rushing/receiving yards, negative binomial for receptions, the per-position
    not-used term) walk-forward over every completed game in the warehouse, then a
    final production fit saved to models/ with provenance. Stage one (P(active),
    P(used | active)) is consumed from the signals table via the features table."""
    # No season argument: it used to accept --seasons and ignore it (AUDIT.md B11).
    con = warehouse_mod.open_warehouse()
    try:
        summary = train_mod.run_training(con)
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
    """Calibrated P(X > threshold) for one player-week, from the trained artifacts
    (composition in models/compose.py). Yards survival is interpolated on the 9-point
    quantile grid with exponential tails; receptions are negative binomial."""
    con = warehouse_mod.open_warehouse(read_only=True)
    try:
        row = con.execute(
            "SELECT * FROM features WHERE season = ? AND week = ? AND player_id = ?",
            [season, week, player_id],
        ).pl()
    finally:
        con.close()

    if row.height == 0:
        typer.echo(f"no features row for season={season} week={week} player_id={player_id}", err=True)
        raise typer.Exit(code=1)

    predictor = dist_mod.Predictor.load()
    p_over = predictor.predict_over(row, target, threshold)[0]
    if p_over != p_over:  # NaN: an UNPRICED slice
        typer.echo(f"P({target} > {threshold}) is not served for this position (D-0036).")
        raise typer.Exit(code=2)
    typer.echo(f"P({target} > {threshold}) = {p_over:.4f}")

    if explain:
        contributions = predictor.explain_row(row, target)
        typer.echo("top feature attributions (stage-two conditional model):")
        for c in contributions[:10]:
            typer.echo(f"  {c['feature']:<24} shap={c['shap_value']:+.3f}  value={c['feature_value']:.3f}")


@app.command()
def calibrate(
    report: str = typer.Option("reports/calibration.html", help="Output path for the HTML report."),
) -> None:
    """Phase 5, the calibration gate: independent season-granular walk-forward over the
    composed probability, completed games only, dense threshold calibration, interval
    coverage, P(active) calibrated separately, MAE vs the naive baseline, segment
    breakouts, a calibrator-agreement check against the served models, and a fresh
    leakage audit. Writes the HTML report and ``reports/calibration_summary.json``, which
    the weekly board quotes its measured figures from."""
    con = warehouse_mod.open_warehouse()
    try:
        result = calib_mod.run_full_report(con)
    finally:
        con.close()

    verdict_html, findings_html, open_findings_html = findings_mod.build_narrative_sections(result)

    out_path = Path(report) if Path(report).is_absolute() else PROJECT_ROOT / report
    calib_report.render_html(result, findings_html, open_findings_html, verdict_html, out_path)
    summary_path = write_calibration_summary(result, out_path.parent / "calibration_summary.json")

    lo, hi = result["seasons_scored"][0], result["seasons_scored"][-1]
    typer.echo(f"calibration gate: walk-forward {lo}-{hi} ({len(result['seasons_scored'])} seasons), n={result['n_rows_scored']:,}")
    # Two-sided, calibrated: the measured interval figure. The naive pooled number is
    # never quoted as coverage (D-0038), and this line once crashed on it (AUDIT.md B5).
    for target, t in result["targets"].items():
        cov = t["calibrated"]["interval_coverage_two_sided_subset"]
        typer.echo(
            f"  {target}: p10-p90 two-sided coverage (calibrated) {cov['coverage']:.1%} "
            f"[{cov['ci_lo_95']:.1%}, {cov['ci_hi_95']:.1%}], n={cov['n']:,} — against an 80% target"
        )
    agreement = result.get("production_calibrator_agreement", {})
    typer.echo(f"  served calibrators agree with the gate: {bool(agreement.get('agree'))} "
               f"(max |diff| {agreement.get('max_abs_diff', float('nan')):.3f})")
    typer.echo(f"report written to {out_path}")
    typer.echo(f"summary written to {summary_path}")
    typer.echo("done.")


def write_calibration_summary(result: dict, path: Path) -> Path:
    """The handful of gate figures other surfaces quote, so none of them is typed by hand
    (AUDIT.md B12)."""
    import json
    from datetime import UTC, datetime

    summary = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d"),
        "seasons_scored": result["seasons_scored"],
        "n_rows_scored": result["n_rows_scored"],
        "coverage_two_sided_calibrated": {
            t: {k: v[k] for k in ("coverage", "ci_lo_95", "ci_hi_95", "n")}
            for t, v in ((t, r["calibrated"]["interval_coverage_two_sided_subset"]) for t, r in result["targets"].items())
        },
        "mae_vs_baseline": {
            t: {k: r.get("mae_rmse_pooled", {}).get(k) for k in ("mae_model", "mae_baseline", "n")}
            for t, r in result["targets"].items()
        },
        "calibrator_agreement": {
            k: result.get("production_calibrator_agreement", {}).get(k) for k in ("agree", "max_abs_diff", "same_methods")
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))
    return path


def _resolve_season_week(con, season: int | None, week: int | None) -> tuple[int, int]:
    from gridiron.ingest.nflverse import current_nfl_season
    from gridiron.report import week as week_report

    season = season if season is not None else current_nfl_season()
    if week is None:
        week = week_report.next_unplayed_week(con, season)
        if week is None:
            typer.echo(f"no unplayed week in {season} in the data on disk; pass --week", err=True)
            raise typer.Exit(code=1)
    return season, week


@app.command()
def report(
    season: int | None = typer.Option(None, help="Season; defaults to the current one"),
    week: int | None = typer.Option(None, help="Week; defaults to the next unplayed week"),
    out: str | None = typer.Option(None, help="Output path; defaults to reports/week.html"),
) -> None:
    """Generate the weekly projections board as static HTML (no server, by design).
    Without --week it builds the next unplayed week."""
    # The Makefile used to pass WEEK=3 whatever the date (AUDIT.md H6).
    from gridiron.report import week as week_report

    con = warehouse_mod.open_warehouse(read_only=True)
    try:
        season, week = _resolve_season_week(con, season, week)
        out_path = (Path(out) if Path(out).is_absolute() else PROJECT_ROOT / out) if out else week_report.default_out_path()
        written = week_report.build_report(season, week, con, out_path)
    finally:
        con.close()
    typer.echo(f"wrote {written} ({season} week {week})")


@app.command()
def weekly(
    season: int | None = typer.Option(None, help="Season; defaults to the current one"),
    week: int | None = typer.Option(None, help="Week; defaults to the next unplayed week"),
    retrain: bool = typer.Option(False, "--retrain", help="Also retrain the models (then re-run `calibrate`)."),
) -> None:
    """The weekly loop: re-pull the current season and the news feeds, rebuild signals
    and features, (optionally) retrain, and build the board. Run it again after the
    Friday injury report publishes — designations move the numbers more than anything."""
    from gridiron.ingest.nflverse import current_nfl_season

    season = season if season is not None else current_nfl_season()
    seasons = list(range(2016, season + 1))
    typer.echo(f"[1/5] ingest: current season {season} (always re-pulled) + news")
    nflverse_ingest.ingest_all(seasons)
    try:
        news_ingest.ingest_news()
    except news_ingest.NewsIngestError as exc:
        typer.echo(f"      news unavailable this run: {exc}", err=True)
    typer.echo("[2/5] signals")
    signals_build.build_signals(seasons)
    con = warehouse_mod.open_warehouse()
    try:
        typer.echo("[3/5] features")
        features_build.build_features(con, seasons)
        if retrain:
            typer.echo("[4/5] train")
            train_mod.run_training(con)
            typer.echo("      models changed — run `gridiron calibrate` before relying on the gate's figures")
        else:
            typer.echo("[4/5] train: skipped (pass --retrain)")
        typer.echo("[5/5] report")
        from gridiron.report import week as week_report

        season, week = _resolve_season_week(con, season, week)
        written = week_report.build_report(season, week, con, week_report.default_out_path())
    finally:
        con.close()
    typer.echo(f"wrote {written} ({season} week {week})")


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
    season: int | None = typer.Option(None, help="Season; defaults to the current one"),
    week: int | None = typer.Option(None, help="Week; defaults to the next unplayed week"),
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

    from gridiron.fantasy import scoring, td_estimate

    con = wh.open_warehouse(read_only=True)
    try:
        season, week = _resolve_season_week(con, season, week)
        mine: set[str] = set()
        rules = scoring.league_rules(platform) if platform else None
        if platform:
            mapped, reason = fantasy_board.load_roster(platform, con, season, team)
            if mapped is None:
                typer.echo(f"note: {platform} unavailable — {reason}")
                typer.echo("      showing all available players, including any you already roster.\n")
            else:
                mine = set(mapped.gsis_ids)
                taken, why = fantasy_board.league_rostered(platform, con, season)
                if taken is None:
                    typer.echo(f"excluding {len(mine)} players on {mapped.team_name} only — "
                               f"league rosters unavailable ({why})\n")
                else:
                    mine = mine | taken
                    typer.echo(f"excluding {len(mine)} players rostered in your league\n")
        table, notes = wv.build(con, season, week, Predictor.load(),
                                rostered_gsis=mine or None,
                                available_below=owned_below, top_n=top,
                                rules=rules,
                                td_coefs=td_estimate.fit(con, season) if rules is not None else None)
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
def startsit(
    platform: str = typer.Option("all", help="espn, cbs, or all"),
    season: int | None = typer.Option(None, help="Season; defaults to the current one"),
    week: int | None = typer.Option(None, help="Week; defaults to the next unplayed week"),
    team: str | None = typer.Option(None, help="Your team name, if the league has several"),
) -> None:
    """Start/sit for your own roster(s): best RB/WR/TE/flex lineup by expected points under
    each league's own scoring. READ-ONLY. QB, K and D/ST are not compared (not modelled).
    Touchdowns use an UNVALIDATED red-zone estimate, labelled as such."""
    from gridiron.fantasy import board as fantasy_board
    from gridiron.fantasy import scoring, td_estimate
    from gridiron.fantasy import startsit as ss
    from gridiron.models.distribution import Predictor

    platforms = ["espn", "cbs"] if platform == "all" else [platform]
    con = warehouse_mod.open_warehouse(read_only=True)
    try:
        season, week = _resolve_season_week(con, season, week)
        features = con.execute("SELECT * FROM features WHERE season = ? AND week = ?", [season, week]).pl()
        if features.height == 0:
            typer.echo(f"no feature rows for {season} week {week} — run `gridiron weekly` first", err=True)
            raise typer.Exit(code=1)
        predictor = Predictor.load()
        td_coefs = td_estimate.fit(con, season)
        any_ok = False
        for plat in platforms:
            typer.echo(f"\n=== {plat.upper()} — {season} week {week} ===")
            mapped, reason = fantasy_board.load_roster(plat, con, season, team)
            if mapped is None:
                typer.echo(f"  source unavailable — {reason}")
                continue
            any_ok = True
            rules = scoring.league_rules(plat)
            typer.echo(f"  {mapped.team_name}  |  scoring: {rules.label()}")
            for n in rules.notes:
                typer.echo(f"  note: {n}")
            res = ss.recommend(mapped, ss.score_players(mapped, features, predictor, rules, td_coefs))
            typer.echo(f"\n  {'slot':7}{'start':24}{'exp pts':>8}{'if plays':>9}{'P(act)':>7}{'TD est':>7}  status / note")
            for r in res.rows:
                pick, cur = r["pick"], r["current"]
                proj = (pick or {}).get("proj") or {}
                name = (pick or {}).get("name") or "—"
                mark = ("  <- START" + (f" (bench {r['replaces']})" if r.get("replaces") else "")) if r["change"] else ""
                if proj:
                    nums = f"{proj['expected_pts']:>8.1f}{proj['pts_if_plays']:>9.1f}{proj['p_active']:>7.2f}{proj['td_est']:>7.2f}"
                else:
                    nums = f"{'-':>8}{'-':>9}{'-':>7}{'-':>7}"
                status = proj.get("report_status") or ""
                typer.echo(f"  {r['slot']:7}{str(name)[:23]:24}{nums}  {status} {r['note']}{mark}")
            bench = [b for b in res.bench if b.get("proj")]
            if bench:
                typer.echo("\n  bench (expected pts): " + ", ".join(
                    f"{b['name']} {b['proj']['expected_pts']:.1f}" for b in sorted(bench, key=lambda b: -b['proj']['expected_pts'])))
            for n in res.notes:
                typer.echo(f"  note: {n}")
        typer.echo(f"\n  {td_estimate.LABEL}.")
        typer.echo("  expected pts = P(active) x points if he plays. Yards and receptions are the calibrated model;")
        typer.echo("  the TD term is not. QB passing, K and D/ST are not modelled and are never compared.")
    finally:
        con.close()
    if not any_ok:
        raise typer.Exit(code=1)


@app.command("espn-login")
def espn_login(timeout: int = typer.Option(300, help="Seconds to wait for you to sign in")) -> None:
    """Sign in to ESPN in a browser window; your login cookies are saved to
    .secrets/espn.json automatically. You type your password into ESPN's own page —
    this tool never sees it, and never prints the cookies."""
    from gridiron.fantasy import espn_login as el

    typer.echo("Opening a browser window — sign in to ESPN there. It closes by itself when done.")
    try:
        fields = el.login(timeout_s=timeout)
    except el.LoginFailed as exc:
        typer.echo(f"ESPN sign-in did not complete: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"saved .secrets/espn.json (league {fields.get('league_id')}, team {fields.get('team_id')}, "
               f"season {fields.get('season')}). Login values are not shown.")
    if not fields.get("league_id"):
        typer.echo("Add your league: put \"league_id\" (leagueId= in your league URL) in .secrets/espn.json.")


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

    con = wh.open_warehouse(read_only=True)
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


if __name__ == "__main__":
    app()
