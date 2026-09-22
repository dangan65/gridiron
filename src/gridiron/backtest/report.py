"""Renders ``result`` from ``calibration.run_full_report`` to a single self-contained
HTML file — no server, no CDN, no JS framework, opens directly with ``open
reports/calibration.html``. Reliability is shown as predicted-vs-actual bars (CSS
width, not a charting library) so the file has zero external dependencies and still
renders in a plain ``file://`` load.
"""

from __future__ import annotations

import html
from pathlib import Path

_CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem auto; max-width: 1100px; color: #1a1a1a; line-height: 1.45; }
h1 { border-bottom: 3px solid #222; padding-bottom: .3rem; }
h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccc; padding-bottom: .2rem; }
h3 { margin-top: 1.5rem; }
table { border-collapse: collapse; width: 100%; margin: .8rem 0 1.5rem 0; font-size: .88rem; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
th { background: #222; color: #fff; text-align: center; position: sticky; top: 0; }
td:first-child, td.left { text-align: left; }
tr:nth-child(even) { background: #f7f7f7; }
.bar-cell { min-width: 160px; }
.bar-track { position: relative; height: 14px; background: #eee; border-radius: 3px; overflow: visible; }
.bar-pred { position: absolute; top: 0; left: 0; height: 14px; background: #7aa6c2; border-radius: 3px 0 0 3px; }
.bar-actual-marker { position: absolute; top: -3px; width: 2px; height: 20px; background: #c0392b; }
.gap-bad { color: #b30000; font-weight: 600; }
.gap-warn { color: #b36b00; font-weight: 600; }
.gap-ok { color: #1a7a1a; }
.callout { background: #fff6e5; border-left: 4px solid #d99400; padding: .8rem 1rem; margin: 1rem 0; }
.finding { background: #fff0f0; border-left: 4px solid #b30000; padding: .8rem 1rem; margin: .8rem 0; }
.finding.low, .finding.low-sev { border-left-color: #d99400; background: #fffaf0; }
.finding.medium-sev { border-left-color: #cc7a00; background: #fff5e8; }
.finding.clean { border-left-color: #1a7a1a; background: #f2fff2; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: .75rem; font-weight: 600; color: #fff; }
.badge.high { background: #b30000; }
.badge.medium { background: #d99400; }
.badge.low { background: #6b8e23; }
.badge.info { background: #555; }
code { background: #eee; padding: 1px 5px; border-radius: 3px; }
.small { font-size: .82rem; color: #444; }
.verdict { font-size: 1.15rem; padding: 1rem 1.2rem; border-radius: 6px; }
.verdict.qualified { background: #fff6e5; border: 2px solid #d99400; }
.side-by-side { display: flex; gap: 1.2rem; align-items: flex-start; margin: .5rem 0 1.2rem 0; }
.side-by-side > div { flex: 1; min-width: 0; border: 1px solid #ddd; border-radius: 6px; padding: .6rem .8rem; }
.side-by-side h4 { margin-top: 0; }
.side-by-side .raw { background: #fafafa; }
.side-by-side .calibrated { background: #f2f8ff; }
"""


def _side_by_side(label_a: str, html_a: str, label_b: str, html_b: str, cls_a: str = "raw", cls_b: str = "calibrated") -> str:
    return (
        "<div class='side-by-side'>"
        f"<div class='{cls_a}'><h4>{label_a}</h4>{html_a}</div>"
        f"<div class='{cls_b}'><h4>{label_b}</h4>{html_b}</div>"
        "</div>"
    )


def _gap_class(gap: float, warn: float = 0.05, bad: float = 0.10) -> str:
    a = abs(gap)
    if a >= bad:
        return "gap-bad"
    if a >= warn:
        return "gap-warn"
    return "gap-ok"


def _bar_row(predicted: float, actual: float) -> str:
    pw = max(0.0, min(100.0, predicted * 100))
    aw = max(0.0, min(100.0, actual * 100))
    return (
        f'<div class="bar-track"><div class="bar-pred" style="width:{pw:.1f}%"></div>'
        f'<div class="bar-actual-marker" style="left:{aw:.1f}%"></div></div>'
    )


def _decile_rows_html(rows: list[dict]) -> str:
    out = []
    for r in rows:
        gap = r["gap"]
        out.append(
            f"<tr><td>{r['decile']}</td><td>{r['n']:,}</td>"
            f"<td>{r['predicted_mean']:.3f}</td><td>{r['actual_rate']:.3f} "
            f"<span class='small'>[{r['ci_lo_95']:.3f}, {r['ci_hi_95']:.3f}]</span></td>"
            f"<td class='{_gap_class(gap)}'>{gap:+.3f}</td>"
            f"<td class='bar-cell'>{_bar_row(r['predicted_mean'], r['actual_rate'])}</td></tr>"
        )
    return "\n".join(out)


def _threshold_section_html(target: str, threshold_cal: dict) -> str:
    blocks = []
    for group_name, by_t in threshold_cal.items():
        rows_html = []
        for t in sorted(by_t.keys()):
            deciles = [d for d in by_t[t] if d["n"] >= 30]
            if not deciles:
                continue
            rows_html.append(f"<h4>t = {t}</h4><table><tr><th>decile</th><th>n</th><th>predicted</th><th>actual [95% CI]</th><th>gap</th><th>predicted (bar) / actual (marker)</th></tr>{_decile_rows_html(deciles)}</table>")
        blocks.append(f"<h3>{html.escape(group_name)}</h3>" + "\n".join(rows_html))
    return "\n".join(blocks)


def _mae_table_html(rows: list[dict], key_col: str) -> str:
    out = [f"<tr><th>{key_col}</th><th>n</th><th>MAE model</th><th>MAE baseline</th><th>improvement</th><th>RMSE model</th><th>RMSE baseline</th></tr>"]
    for r in sorted(rows, key=lambda r: str(r.get(key_col, ""))):
        n = r["n"]
        mae_m, mae_b = r["mae_model"], r["mae_baseline"]
        improvement = (mae_b - mae_m) / mae_b * 100 if mae_b else float("nan")
        rmse_m = r.get("rmse_model")
        rmse_b = r.get("rmse_baseline")
        rmse_cells = f"<td>{rmse_m:.2f}</td><td>{rmse_b:.2f}</td>" if rmse_m is not None else "<td>—</td><td>—</td>"
        cls = "gap-ok" if improvement > 0 else "gap-bad"
        out.append(
            f"<tr><td class='left'>{html.escape(str(r.get(key_col, '')))}</td><td>{n:,}</td>"
            f"<td>{mae_m:.2f}</td><td>{mae_b:.2f}</td><td class='{cls}'>{improvement:+.1f}%</td>{rmse_cells}</tr>"
        )
    return "<table>" + "\n".join(out) + "</table>"


def _segment_week_html(rows: list[dict]) -> str:
    out = ["<table><tr><th>week bucket</th><th>n</th><th>MAE model</th><th>MAE baseline</th></tr>"]
    for r in rows:
        out.append(f"<tr><td class='left'>{r['week_bucket']}</td><td>{r['n']:,}</td><td>{r['mae_model']:.2f}</td><td>{r['mae_baseline']:.2f}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def _segment_magnitude_html(rows: list[dict]) -> str:
    out = ["<table><tr><th>magnitude bucket</th><th>predicted range</th><th>n</th><th>MAE model</th><th>MAE baseline</th></tr>"]
    for r in rows:
        lo, hi = r["pred_range"]
        out.append(
            f"<tr><td class='left'>{r['magnitude_bucket']}</td><td>[{lo:.1f}, {hi:.1f}]</td>"
            f"<td>{r['n']:,}</td><td>{r['mae_model']:.2f}</td><td>{r['mae_baseline']:.2f}</td></tr>"
        )
    out.append("</table>")
    return "\n".join(out)


def _segment_position_html(rows: list[dict]) -> str:
    out = ["<table><tr><th>position</th><th>n</th><th>MAE model</th><th>MAE baseline</th></tr>"]
    for r in rows:
        out.append(f"<tr><td class='left'>{r['position']}</td><td>{r['n']:,}</td><td>{r['mae_model']:.2f}</td><td>{r['mae_baseline']:.2f}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def _coverage_html(pooled: dict, two_sided: dict, by_position: list[dict]) -> str:
    out = [
        (
            "<div class='callout'><b>Read this before the number below.</b> "
            f"<code>X &gt;= 0</code> always, and {pooled['frac_p10_zero']:.1%} of this population has "
            "<code>p10 = 0</code> by construction — the model itself already assigns &ge;10% mass at or below "
            "zero before any conditional shape is applied (heavy zero-inflation from stage one). For those rows "
            "<code>actual &gt;= p10</code> is trivially true, so the naive p10-p90 check silently degrades into "
            "\"is actual &lt;= p90\" for most of the population — a one-sided test of the 90th percentile, not a "
            "two-sided test of an 80% central interval. Both numbers are reported below, labeled.</div>"
        )
    ]
    out.append(
        "<p><b>Pooled p10-p90 coverage (naive, full population):</b> "
        f"{pooled['coverage']:.1%} [{pooled['ci_lo_95']:.1%}, {pooled['ci_hi_95']:.1%}] "
        f"(n={pooled['n']:,}) against an 80% target — <b>read as a check on the p90 threshold alone</b> for "
        f"the {pooled['frac_p10_zero']:.1%} of rows where p10 collapsed to 0.</p>"
    )
    out.append(
        "<p><b>Two-sided subset (p10 &gt; 0 only — the honest test of an 80% central interval):</b> "
        f"{two_sided['coverage']:.1%} [{two_sided['ci_lo_95']:.1%}, {two_sided['ci_hi_95']:.1%}] "
        f"(n={two_sided['n']:,}, {two_sided['frac_of_population']:.1%} of the scored population).</p>"
    )
    out.append("<table><tr><th>group</th><th>n</th><th>naive coverage</th><th>95% CI</th><th>% rows with p10=0</th></tr>")
    for r in by_position:
        gap = r["coverage"] - 0.80
        out.append(
            f"<tr><td class='left'>{html.escape(r['position_group'])}</td><td>{r['n']:,}</td>"
            f"<td class='{_gap_class(gap)}'>{r['coverage']:.1%}</td>"
            f"<td class='small'>[{r['ci_lo_95']:.1%}, {r['ci_hi_95']:.1%}]</td>"
            f"<td>{r['frac_p10_zero']:.1%}</td></tr>"
        )
    out.append("</table>")
    return "\n".join(out)


def _worst_cells_html(rows: list[dict]) -> str:
    out = ["<table><tr><th>position group</th><th>t</th><th>decile</th><th>n</th><th>predicted</th><th>actual</th><th>gap</th></tr>"]
    for r in rows:
        out.append(
            f"<tr><td class='left'>{html.escape(r['position_group'])}</td><td>{r['threshold']}</td>"
            f"<td>{r['decile']}</td><td>{r['n']:,}</td><td>{r['predicted_mean']:.3f}</td>"
            f"<td>{r['actual_rate']:.3f}</td><td class='{_gap_class(r['gap'])}'>{r['gap']:+.3f}</td></tr>"
        )
    out.append("</table>")
    return "\n".join(out)


def _active_calibration_html(p_active: dict) -> str:
    out = []
    for group, rows in p_active["by_group"].items():
        out.append(f"<h3>{html.escape(group)}</h3><table><tr><th>bin</th><th>n</th><th>predicted</th><th>actual [95% CI]</th><th>gap</th><th>predicted (bar) / actual (marker)</th></tr>")
        for r in rows:
            gap = r["gap"]
            out.append(
                f"<tr><td>{r['decile']/10:.1f}</td><td>{r['n']:,}</td><td>{r['predicted_mean']:.3f}</td>"
                f"<td>{r['actual_rate']:.3f} <span class='small'>[{r['ci_lo_95']:.3f}, {r['ci_hi_95']:.3f}]</span></td>"
                f"<td class='{_gap_class(gap)}'>{gap:+.3f}</td><td class='bar-cell'>{_bar_row(r['predicted_mean'], r['actual_rate'])}</td></tr>"
            )
        out.append("</table>")
    return "\n".join(out)


def _leakage_html(checks: dict) -> str:
    out = []
    ts = checks["target_share_L1_reconstruction"]
    rate = ts["n_mismatches"] / ts["n_rows"] if ts["n_rows"] else 0
    cls = "clean" if rate < 0.001 else "finding"
    out.append(
        f"<div class='finding {cls}'><b>Off-by-one re-derivation (target_share_L1).</b> "
        f"{ts['n_mismatches']:,} / {ts['n_rows']:,} rows ({rate:.4%}) disagree with a fresh "
        f"shift(1) reconstruction from raw player_stats. {ts['note']}</div>"
    )

    kc = checks["observed_at_before_kickoff"]
    cls = "clean" if kc["n_violations"] == 0 else "finding"
    out.append(f"<div class='finding {cls}'><b>observed_at &lt; kickoff, every signals row.</b> Violations found: <b>{kc['n_violations']}</b>. {kc['note']}</div>")

    null_rows = checks["p_used_given_active_nullness_vs_outcome"]
    out.append("<div class='finding clean'><b>p_used_given_active nullness vs. did-the-player-play (D-0027 regression test, re-run).</b>"
                "<table><tr><th>played</th><th>n</th><th>n null p_used_given_active</th><th>null rate</th></tr>")
    for r in null_rows:
        rate = r["n_null"] / r["n"] if r["n"] else 0
        out[-1] += f"<tr><td class='left'>{r['played']}</td><td>{r['n']:,}</td><td>{r['n_null']:,}</td><td>{rate:.3%}</td></tr>"
    out[-1] += "</table></div>"

    corrs = checks["same_week_correlation_smell_test"]
    out.append("<div class='finding clean'><b>Same-week correlation smell test (top 10 |r| against same-week rushing+receiving yards).</b>"
                "<table><tr><th>feature</th><th>same-week corr</th></tr>")
    for r in corrs:
        flag = " <span class='badge high'>&gt;0.75</span>" if abs(r["same_week_corr"]) > 0.75 else ""
        out[-1] += f"<tr><td class='left'>{html.escape(r['feature'])}</td><td>{r['same_week_corr']:.3f}{flag}</td></tr>"
    out[-1] += "</table></div>"

    return "\n".join(out)


def _degenerate_calibrator_html(audit: dict) -> str:
    out = []
    for label, key in (("This gate's own walk-forward-fit calibrators (final scored season)", "walk_forward_final_season"), ("Production manifest (models/manifest.json)", "production_manifest")):
        flags = audit.get(key, [])
        if not flags:
            out.append(f"<div class='finding clean'><b>{label}:</b> no degenerate (near-constant-output) non-identity calibrator detected.</div>")
            continue
        rows = "".join(
            f"<tr><td class='left'>{html.escape(f['target'])}</td><td class='left'>{html.escape(f['position_group'])}</td>"
            f"<td>{html.escape(f['method'])}</td><td>[{f['probe_input_range'][0]:.2f}, {f['probe_input_range'][1]:.2f}]</td>"
            f"<td>[{f['probe_output_range'][0]:.4f}, {f['probe_output_range'][1]:.4f}]</td><td>{f['output_span']:.5f}</td></tr>"
            for f in flags
        )
        out.append(
            f"<div class='finding'><b>{label}:</b> {len(flags)} degenerate calibrator(s) found — output barely "
            "varies despite a wide raw-input probe range, the signature of a calibrator collapsed toward the "
            "pool's base rate rather than a real correction."
            f"<table><tr><th>target</th><th>group</th><th>method</th><th>probe input range</th><th>probe output range</th><th>output span</th></tr>{rows}</table></div>"
        )
    return "\n".join(out)


def _wiring_check_html(check: dict) -> str:
    if "error" in check:
        return f"<div class='finding'><b>Could not run:</b> {html.escape(check['error'])}</div>"
    out = []
    for target, r in check.items():
        cls = "clean" if r["match"] else "finding"
        declared = ", ".join(f"{g}={m}" for g, m in r["declared_calibrators"].items())
        out.append(
            f"<div class='finding {cls}'><b>{html.escape(target)}</b> (season {r['season_sampled']}, "
            f"t={r['threshold']}, n={r['n']:,}): manually recomputed calibrated probability "
            f"(raw survival from the real production boosters + <code>calib.apply_calibrator</code> using the "
            f"manifest's declared calibrators) vs. <code>Predictor.predict_over</code> directly — "
            f"max |diff| = <b>{r['max_abs_diff_vs_manual_recompute']:.2e}</b> "
            f"({'MATCH' if r['match'] else 'MISMATCH — the gate is not exercising what production serves'}). "
            f"Declared calibrators: {html.escape(declared)}.</div>"
        )
    return "\n".join(out)


def render_html(result: dict, findings_html: str, open_findings_html: str, verdict_html: str, out_path: Path) -> None:
    seasons = result["seasons_scored"]
    parts: list[str] = [f"<!doctype html><html><head><meta charset='utf-8'><title>Gridiron — Calibration Report (Phase 5)</title><style>{_CSS}</style></head><body>"]
    parts.append("<h1>Gridiron — Calibration Report (Phase 5, the gate)</h1>")
    parts.append(
        f"<p class='small'>Walk-forward, season-granular, retrained at each step on every season strictly "
        f"before the one scored. Seasons scored: {seasons[0]}-{seasons[-1]} ({len(seasons)} seasons). "
        f"n={result['n_rows_scored']:,} scored player-weeks, unconditional population (active or not, used or not) "
        f"— this is the composed contract <code>P(X&gt;t) = P(active) x P(used|active) x P(X&gt;t|used)</code>, "
        f"tested against realized outcomes including the zeros. No posted-line, EV, or market-beating claim appears "
        f"anywhere in this report — that is out of scope until Phase 6 and cannot be backtested regardless "
        f"(no free prop-price history exists).</p>"
    )

    parts.append(f"<div class='verdict qualified'>{verdict_html}</div>")

    parts.append("<h2>Raw vs. calibrated — read this first</h2>")
    parts.append(
        "<div class='callout'>Every headline metric below (interval coverage, dense threshold calibration, "
        "worst cells) is reported twice: <b>raw</b> (the pre-calibration composed probability — what Phase 5's "
        "first pass measured, kept so a reader can see whether the calibration layer is contributing anything) "
        "and <b>calibrated</b> (the composed probability run through a position-group, walk-forward-safe "
        "calibrator — this is the quantity <code>Predictor.predict_over</code> actually serves, and the one "
        "that matters for whether Phase 6 can trust it). The calibrated numbers use <b>this gate's own "
        "independently-fit, season-safe calibrators</b> (fit only on strictly-prior seasons, via the exact same "
        "<code>gridiron.models.calibrate</code> code production uses) — never the production manifest's "
        "calibrator directly, which is fit on the full pool including every scored season and would be leakage "
        "here. See the production wiring check and degenerate-calibrator audit below for how the two are "
        "cross-checked against each other.</div>"
    )

    for target in ("rushing_yards", "receiving_yards", "receptions"):
        t = result["targets"][target]
        raw, cal = t["raw"], t["calibrated"]
        parts.append(f"<h2>{target}</h2>")

        parts.append("<h3>Interval coverage (p10-p90 composed band), target 80%</h3>")
        parts.append(
            _side_by_side(
                "RAW (pre-calibration)",
                _coverage_html(raw["interval_coverage_pooled"], raw["interval_coverage_two_sided_subset"], raw["interval_coverage_by_position"]),
                "CALIBRATED (production path)",
                _coverage_html(cal["interval_coverage_pooled"], cal["interval_coverage_two_sided_subset"], cal["interval_coverage_by_position"]),
            )
        )

        parts.append("<h3>Dense threshold calibration, composed probability, by position group</h3>")
        parts.append(
            _side_by_side(
                "RAW (pre-calibration)", _threshold_section_html(target, raw["threshold_calibration"]),
                "CALIBRATED (production path)", _threshold_section_html(target, cal["threshold_calibration"]),
            )
        )

        parts.append("<h3>Where t is least honest (largest |predicted − actual| gap, n &ge; 100)</h3>")
        parts.append(
            _side_by_side(
                "RAW (pre-calibration)", _worst_cells_html(raw["worst_calibration_cells"]),
                "CALIBRATED (production path)", _worst_cells_html(cal["worst_calibration_cells"]),
            )
        )

        parts.append(
            "<p class='small'>MAE/RMSE and the position/week/magnitude segments below are computed from the "
            "point estimate <code>E[X]</code>, which calibration (a transform of <code>P(X&gt;t)</code> only) "
            "does not touch — reported once, not duplicated raw/calibrated.</p>"
        )
        parts.append("<h3>MAE / RMSE vs. naive baseline (trailing-3, opponent-adjusted), per season</h3>")
        parts.append(_mae_table_html(t["mae_rmse_by_season"], "season"))
        parts.append("<h3>Pooled (the pooled number is the number; per-season above is the honest breakdown, not a substitute)</h3>")
        parts.append(_mae_table_html([t["mae_rmse_pooled"]], "_k"))

        parts.append("<h3>Segment: by position (pre-registered)</h3>")
        parts.append(_segment_position_html(t["segment_by_position"]))
        parts.append("<h3>Segment: by week-of-season (pre-registered)</h3>")
        parts.append(_segment_week_html(t["segment_by_week_bucket"]))
        parts.append("<h3>Segment: by projection magnitude (pre-registered)</h3>")
        parts.append(_segment_magnitude_html(t["segment_by_magnitude"]))

    parts.append("<h2>P(active), calibrated separately</h2>")
    parts.append(
        "<p class='small'>Independently re-derived: ground truth is recomputed here directly from "
        "<code>snap_counts.offense_snaps &gt; 0</code>, not read back from anything Phase 2 already claims about "
        "itself. Joined to the <code>signals</code> table's stored, walk-forward-honest <code>p_active</code>.</p>"
    )
    parts.append(_active_calibration_html(result["p_active_calibration"]))

    parts.append("<h2>Production calibration wiring check</h2>")
    parts.append(
        "<p class='small'>Loads the real, deployed <code>Predictor</code> and confirms that manually recomputing "
        "raw survival from the production boosters, then applying <code>calib.apply_calibrator</code> with the "
        "manifest's own declared calibrators, reproduces <code>Predictor.predict_over</code>'s output exactly. "
        "This is the check the orchestrator asked for: it fails loudly if the gate (or production itself) ever silently "
        "drifts from what the manifest declares should be applied.</p>"
    )
    parts.append(_wiring_check_html(result["production_wiring_check"]))

    parts.append("<h2>Degenerate-calibrator audit</h2>")
    parts.append(
        "<p class='small'>Checks every non-identity calibrator (this gate's own walk-forward-fit ones, and "
        "production's manifest) for a near-constant output across a wide range of raw input probabilities — "
        "the signature of a calibrator that collapsed toward the pool's base rate rather than learning a real "
        "correction. See the 'where this is weakest' section for the finding this produced.</p>"
    )
    parts.append(_degenerate_calibrator_html(result["degenerate_calibrator_audit"]))

    parts.append("<h2>Leakage audit</h2>")
    parts.append(_leakage_html(result["leakage_audit"]))

    parts.append("<h2>Where this is weakest</h2>")
    parts.append(findings_html)

    parts.append("<h2>Open findings (overridden by the orchestrator, carried as caveats)</h2>")
    parts.append(open_findings_html)

    parts.append("</body></html>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts))
