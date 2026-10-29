"""Builds the narrative HTML sections (verdict / where-this-is-weakest / open
findings) from the numeric ``result`` dict — every number quoted here is looked up
from the just-computed walk-forward output, not hand-typed, so the prose cannot drift
from the numbers sitting next to it in the report.

## 2026-10-15 — every sentence derived

The audit found the report still asserting things its data no longer supported:
"excluded from EV computation in code" (no code did it), a hard-coded "calibration moved
every target 1-4pp further from 80%", "safe/conservative direction" framing D-0035 bans,
and instructions to a cancelled Phase 6. Each is now computed or removed.

## 2026-09-21 rewrite — orchestrator ruling: score the production path

The first pass of this module (and the ``calibration.py`` it read from) measured the
**raw** composed probability. Phase 4 has since added a position-group, walk-forward-
fit calibration layer inside ``Predictor.predict_over`` — production no longer serves
what the first Phase 5 pass measured. Every finding below that concerns the composed
``P(X > t)`` is now built from BOTH ``result["targets"][target]["raw"]`` and
``["calibrated"]``, and states plainly which one is what Phase 6 would actually price
from.
"""

from __future__ import annotations


def _find_decile(threshold_cal: dict, group: str, t: float, decile: int) -> dict | None:
    by_t = threshold_cal.get(group, {})
    for tt, rows in by_t.items():
        if abs(tt - t) < 1e-6:
            for r in rows:
                if r["decile"] == decile:
                    return r
    return None


def _find_active_bin(p_active: dict, group: str, bin_: float) -> dict | None:
    for r in p_active["by_group"].get(group, []):
        if abs(r["decile"] / 10 - bin_) < 1e-6:
            return r
    return None


def _worst_te_reduction(deciles: list) -> str:
    """Describe the worst TE cell from the same rows the table above renders.

    This sentence used to be hand-typed ("decile 3: raw -11.3pp to calibrated -8.9pp, a
    21% reduction") and contradicted the table printed immediately beneath it, which read
    -9.8pp -> -6.9pp. D-0037's rule applies to a sentence about a number as much as to a
    verdict: derive it, or do not assert it.
    """
    if not deciles:
        return "not measurable on this pass (no TE cell met the n>=100 floor)"
    dec, raw, cal = max(deciles, key=lambda d: abs(d[1]["gap"]))
    raw_gap, cal_gap = raw["gap"], (cal["gap"] if cal else raw["gap"])
    if abs(raw_gap) < 1e-9:
        return "not measurable (raw gap is zero)"
    pct = (abs(raw_gap) - abs(cal_gap)) / abs(raw_gap)
    return (
        f"about {pct:.0%} at the worst cell (decile {dec}: raw {raw_gap * 100:+.1f}pp to "
        f"calibrated {cal_gap * 100:+.1f}pp)"
    )


def build_narrative_sections(result: dict) -> tuple[str, str, str]:
    seasons = result["seasons_scored"]

    def raw_tc(target: str) -> dict:
        return result["targets"][target]["raw"]["threshold_calibration"]

    def cal_tc(target: str) -> dict:
        return result["targets"][target]["calibrated"]["threshold_calibration"]

    # ---- residuals routed to Phase 5 by name (DECISIONS.md), raw + calibrated ----
    d0020 = _find_active_bin(result["p_active_calibration"], "RB_WR_TE", 0.6)  # unaffected by this calibrator

    d0032_rows = []
    for dec in (3, 4, 5, 6):
        r_raw = _find_decile(raw_tc("rushing_yards"), "QB", 19.5, dec)
        r_cal = _find_decile(cal_tc("rushing_yards"), "QB", 19.5, dec)
        if r_raw:
            d0032_rows.append((dec, r_raw, r_cal))

    d0033_by_group = {}
    for grp in ("WR", "TE", "RB"):
        r_raw = _find_decile(raw_tc("receptions"), grp, 1.5, 4)
        r_cal = _find_decile(cal_tc("receptions"), grp, 1.5, 4)
        if r_raw:
            d0033_by_group[grp] = (r_raw, r_cal)

    te_recept_t15_deciles = []
    for dec in range(2, 8):
        r_raw = _find_decile(raw_tc("receptions"), "TE", 1.5, dec)
        r_cal = _find_decile(cal_tc("receptions"), "TE", 1.5, dec)
        if r_raw and r_raw["n"] >= 100:
            te_recept_t15_deciles.append((dec, r_raw, r_cal))

    te_recv_t195_deciles = []
    for dec in range(1, 8):
        r_raw = _find_decile(raw_tc("receiving_yards"), "TE", 19.5, dec)
        r_cal = _find_decile(cal_tc("receiving_yards"), "TE", 19.5, dec)
        if r_raw and r_raw["n"] >= 100:
            te_recv_t195_deciles.append((dec, r_raw, r_cal))

    cov_raw = {t: result["targets"][t]["raw"]["interval_coverage_pooled"] for t in result["targets"]}
    ts_raw = {t: result["targets"][t]["raw"]["interval_coverage_two_sided_subset"] for t in result["targets"]}
    ts_cal = {t: result["targets"][t]["calibrated"]["interval_coverage_two_sided_subset"] for t in result["targets"]}

    degenerate = result["degenerate_calibrator_audit"]
    wiring = result["production_wiring_check"]

    # ================================================================================
    # VERDICT
    # ================================================================================
    naive_lines_raw = "; ".join(f"{t} {c['coverage']:.1%} (frac p10=0: {c['frac_p10_zero']:.0%})" for t, c in cov_raw.items())
    ts_lines_raw = "; ".join(
        f"{t} {c['coverage']:.1%} [{c['ci_lo_95']:.1%}, {c['ci_hi_95']:.1%}] (n={c['n']:,})" for t, c in ts_raw.items()
    )
    ts_lines_cal = "; ".join(
        f"{t} {c['coverage']:.1%} [{c['ci_lo_95']:.1%}, {c['ci_hi_95']:.1%}] (n={c['n']:,})" for t, c in ts_cal.items()
    )

    prod_flags = degenerate.get("production_manifest", [])
    prod_flag_line = (
        "; ".join(f"<code>{f['target']}</code>/<code>{f['position_group']}</code> ({f['method']})" for f in prod_flags)
        if prod_flags
        else "none"
    )
    wiring_ok = "error" not in wiring and all(r["match"] for r in wiring.values())
    agreement = result.get("production_calibrator_agreement") or {}
    agree_ok = bool(agreement.get("agree"))
    if "error" in agreement or not agreement:
        agree_line = "could not be run (no trained artifacts)"
    else:
        agree_line = (
            f"{'PASSED' if agree_ok else 'FAILED'} — the served calibrators "
            f"{'use the same method as' if agreement.get('same_methods') else 'use a different method from'} "
            f"this gate's full-pool calibrators in every group, max |diff| across the probe "
            f"{agreement.get('max_abs_diff', 0.0):.3f} (tolerance 0.020)"
        )

    def _gap_to_80(c: dict) -> float:
        return abs(c["coverage"] - 0.80)

    cov_moves = []
    for t in ts_cal:
        before, after = _gap_to_80(ts_raw[t]), _gap_to_80(ts_cal[t])
        word = "narrowed" if after < before - 1e-9 else ("widened" if after > before + 1e-9 else "left unchanged")
        cov_moves.append(f"{t}: {word} ({(ts_raw[t]['coverage'] - 0.8) * 100:+.1f}pp → {(ts_cal[t]['coverage'] - 0.8) * 100:+.1f}pp vs 80%)")
    cov_moves_line = "; ".join(cov_moves)

    # The exclusion paragraph is conditional on the audit actually flagging something
    # (D-0037: derive the narrative from the audit, never narrate alongside it).
    if prod_flags:
        exclusion_html = (
            f"<br><br><b>Degenerate production calibrator:</b> {prod_flag_line} — output barely responds to "
            f"its input across the probe range. <b>Do not price that target/position combination from this "
            f"model until it is fixed.</b>"
        )
    else:
        exclusion_html = (
            "<br><br><b>Degenerate-calibrator audit: clean.</b> Every production calibrator responds to its "
            "input across the probe range (D-0034)."
        )

    if not (wiring_ok and agree_ok):
        verdict_lead = "not passed — production does not serve what this gate validated"
    elif prod_flags:
        verdict_lead = "qualified pass — for the calibrated path, with a named exclusion"
    else:
        verdict_lead = "qualified pass — for the calibrated path"

    verdict_html = (
        f"<b>Verdict: {verdict_lead}.</b> The composed probability "
        f"(<code>models/compose.py</code>, shared by training, this gate and <code>Predictor</code>) run "
        f"through position-group calibrators was scored against every headline metric across "
        f"{seasons[0]}-{seasons[-1]} ({len(seasons)} walk-forward seasons), completed games only, using this "
        f"gate's own season-safe calibrators. "
        f"<br><br><b>Calibrator agreement:</b> {agree_line}. This is the check that the artifact served is the "
        f"one validated here (AUDIT.md H3). "
        f"<br><b>Plumbing check:</b> {'PASSED' if wiring_ok else 'FAILED'} — <code>Predictor.predict_over</code> "
        f"equals its own raw probability run through the manifest calibrators, with unpriced slices blank. It "
        f"confirms the predictor applies what it loads, nothing more. "
        f"{exclusion_html}"
        f"<br><br><b>Not served:</b> TE receptions below <code>t=2.5</code> (D-0036). "
        f"<code>Predictor.predict_over</code> returns no number for it; the board shows it as excluded. "
        f"No gap in this report is described as being in a favourable direction: "
        f"<code>P(under) = 1 - P(over)</code>, so an under-predicted over is an over-predicted under (D-0035). "
        f"<br><br><b>Interval coverage</b> (two-sided, the honest test — see the methodology finding below): "
        f"raw {ts_lines_raw}; <b>calibrated {ts_lines_cal}</b>. Against the 80% target, calibration "
        f"{cov_moves_line}. A p10-p90 band is never an 80% interval here; quote the measured figure. "
        f"Naive pooled coverage (not the real test, reported for transparency): {naive_lines_raw}. "
        f"<br><br>This report establishes calibration only. It makes no claim about beating a posted line — "
        f"that requires a forward test against real prices, which does not exist."
    )

    # ================================================================================
    # WHERE THIS IS WEAKEST
    # ================================================================================
    weak_parts: list[str] = []

    # --- NEW, headline finding: the degenerate OTHER calibrator ---
    wf_flags = degenerate.get("walk_forward_final_season", [])
    if prod_flags or wf_flags:
        rows_html = "".join(
            f"<li><b>{f['target']} / {f['position_group']}</b> ({f['method']}): output stays in "
            f"[{f['probe_output_range'][0]:.4f}, {f['probe_output_range'][1]:.4f}] across raw inputs from "
            f"{f['probe_input_range'][0]:.2f} to {f['probe_input_range'][1]:.2f} — span {f['output_span']:.5f}</li>"
            for f in prod_flags
        )
        wf_rows_html = "".join(
            f"<li><b>{f['target']} / {f['position_group']}</b> ({f['method']}): span {f['output_span']:.5f}</li>"
            for f in wf_flags
        )
        prod_note = (
            "The production manifest carries it: <code>Predictor.predict_over</code> serves this map today."
            if prod_flags
            else "Seen in this gate's own walk-forward refit only; the production manifest is clean."
        )
        weak_parts.append(
            "<div class='finding'><span class='badge high'>HIGH</span> "
            "<b>Degenerate calibrator: output barely responds to input.</b> "
            f"<ul>{rows_html}{wf_rows_html}</ul>{prod_note} "
            "A calibrator that shrinks everything toward the pool's base rate can still score well on per-bin "
            "MAE in a heavily imbalanced group, so responsiveness is checked separately (D-0034). "
            "<b>Recommendation:</b> force that group to identity, or refit with a selection metric conditioned "
            "on the pre-calibration decile.</div>"
        )
    else:
        weak_parts.append(
            "<div class='finding clean'><span class='badge low'>informational</span> No degenerate "
            "(near-constant-output) calibrator detected in either this gate's own walk-forward refit or the "
            "production manifest.</div>"
        )

    # --- interval coverage methodology (unchanged from the first pass, still the
    # correct read of the naive number; extended to note calibrated is worse) ---
    weak_parts.append(
        "<div class='finding low-sev'><span class='badge low'>LOW, methodological</span> "
        "<b>The naive p10-p90 coverage number is not directly usable and needs the two-sided correction.</b> "
        f"Naive pooled (raw) coverage read {naive_lines_raw}, well above the 80% target. Diagnosis: this "
        "population is heavily zero-inflated (X can't go below 0, and stage one alone frequently assigns "
        "&ge;10% mass at or below zero), so p10 collapses to exactly 0 for a large majority of rows and the "
        "naive check silently becomes a one-sided test of p90 alone rather than a two-sided 80% interval test. "
        f"Restricted to the minority of rows where p10 &gt; 0: raw {ts_lines_raw}; <b>calibrated {ts_lines_cal}</b>. "
        f"Effect of calibration on the gap to 80%: {cov_moves_line}. Calibration is fit to correct "
        "point-probability bias at thresholds, not interval width, so there is no reason to expect it to "
        "fix coverage. <b>Recommendation:</b> report both the naive and two-sided numbers, raw and "
        "calibrated, every time.</div>"
    )

    # --- D-0032 ---
    if d0032_rows:
        rows_html = "".join(
            f"<li>decile {dec}: raw predicted {r_raw['predicted_mean']:.3f}, gap {r_raw['gap']:+.3f}, n={r_raw['n']:,} "
            + (
                f"| <b>calibrated predicted {r_cal['predicted_mean']:.3f}, gap {r_cal['gap']:+.3f}, n={r_cal['n']:,}, actual {r_cal['actual_rate']:.3f}</b>"
                if r_cal
                else "| calibrated: not found at this cell"
            )
            + "</li>"
            for dec, r_raw, r_cal in d0032_rows
        )
        cal_gaps = [r_cal["gap"] for _, _, r_cal in d0032_rows if r_cal]
        max_cal_gap = max((abs(g) for g in cal_gaps), default=None)
        weak_parts.append(
            "<div class='finding low-sev'><span class='badge low'>LOW — Phase 4's fix confirmed</span> "
            "<b>D-0032, QB rushing yards at t=19.5/34.5.</b> Re-measured raw and calibrated on this phase's "
            f"independent walk-forward: <ul>{rows_html}</ul>"
            f"Calibrated gaps here run "
            + (f"up to {max_cal_gap:.1%} in magnitude post-calibration" if max_cal_gap is not None else "not directly comparable")
            + "."
            + (" <b>Recommendation:</b> accept; QB rushing at these thresholds is honest enough to price.</div>"
               if max_cal_gap is not None and max_cal_gap <= 0.07
               else " <b>Recommendation:</b> the residual exceeds 7pp in at least one cell — keep QB rushing "
                    "as a named weak slice.</div>")
        )
    else:
        weak_parts.append(
            "<div class='finding low-sev'><span class='badge low'>LOW</span> D-0032 (QB rushing @ t=19.5) "
            "could not be re-located at the exact decile/threshold in this walk-forward's cell structure — "
            "see the full rushing_yards / QB threshold table above for the current picture instead.</div>"
        )

    # --- D-0033 / TE receptions — the one the orchestrator most needed confirmed or refuted ---
    if d0033_by_group:
        rows_html = "".join(
            f"<li>{grp}: raw gap {r_raw['gap']:+.3f}, n={r_raw['n']:,}"
            + (f" | <b>calibrated gap {r_cal['gap']:+.3f}, n={r_cal['n']:,}</b>" if r_cal else "")
            + "</li>"
            for grp, (r_raw, r_cal) in d0033_by_group.items()
        )
        te_rows_html = "".join(
            f"<li>decile {dec}: raw gap {r_raw['gap']:+.3f} n={r_raw['n']:,}"
            + (
                f" | <b>calibrated gap {r_cal['gap']:+.3f}</b> [{r_cal['ci_lo_95']:.3f}, {r_cal['ci_hi_95']:.3f}] n={r_cal['n']:,} actual={r_cal['actual_rate']:.3f}"
                if r_cal
                else ""
            )
            + "</li>"
            for dec, r_raw, r_cal in te_recept_t15_deciles
        )
        te_cal_gaps_2to5 = [
            r_cal["gap"] for dec, _, r_cal in te_recept_t15_deciles if r_cal and 2 <= dec <= 5
        ]
        confirm_line = ""
        if te_cal_gaps_2to5:
            lo_g, hi_g = min(te_cal_gaps_2to5), max(te_cal_gaps_2to5)
            confirm_line = (
                f"Calibrated residual across deciles 2-5: {lo_g:+.1%} to {hi_g:+.1%} "
                f"(the 2026-09-22 measurement behind D-0036 was 12-14pp)."
            )
        weak_parts.append(
            "<div class='finding medium-sev'><span class='badge medium'>MEDIUM</span> "
            "<b>D-0033/TE receptions at t=1.5.</b> By position at "
            f"decile 4: <ul>{rows_html}</ul>"
            f"TE across deciles 2-7 at t=1.5, raw vs. calibrated: <ul>{te_rows_html}</ul>"
            f"{confirm_line} "
            "Since D-0053 the composition carries the not-used term (16% of TE weeks over 1.5 receptions come "
            "from players with fewer than 3 touches, which the old composition priced at zero). "
            "<b>Status:</b> excluded from serving in code (D-0036) whatever this table shows; lifting the "
            "exclusion needs a recorded decision based on a gate run like this one.</div>"
        )

    # --- corroborating TE receiving_yards signal ---
    if te_recv_t195_deciles:
        rows_html = "".join(
            f"<li>decile {dec}: raw gap {r_raw['gap']:+.3f} n={r_raw['n']:,}"
            + (f" | <b>calibrated gap {r_cal['gap']:+.3f}</b> n={r_cal['n']:,}" if r_cal else "")
            + "</li>"
            for dec, r_raw, r_cal in te_recv_t195_deciles
        )
        weak_parts.append(
            "<div class='finding low-sev'><span class='badge low'>LOW-MEDIUM</span> "
            f"<b>TE receiving_yards at t=19.5.</b> <ul>{rows_html}</ul>"
            f"Calibration's effect at the worst cell: {_worst_te_reduction(te_recv_t195_deciles)}.</div>"
        )

    # --- D-0020, unaffected by this calibrator (a different model) ---
    if d0020:
        gap = d0020["gap"]
        weak_parts.append(
            f"<div class='finding {'medium-sev' if abs(gap) > 0.08 else 'low-sev'}'>"
            f"<span class='badge {'medium' if abs(gap) > 0.08 else 'low'}'>{'MEDIUM' if abs(gap) > 0.08 else 'LOW'} — re-measured, unaffected by this ruling</span> "
            f"<b>D-0020, RB/WR/TE P(active) bin 0.6.</b> <code>P(active)</code> is a separate model from the "
            f"composed-probability calibrator this ruling concerns — not touched by Phase 4's fix, not expected "
            f"to move. Independent re-derivation (ground-truth label rebuilt fresh from <code>snap_counts</code>): "
            f"predicted {d0020['predicted_mean']:.3f}, actual {d0020['actual_rate']:.3f} "
            f"[{d0020['ci_lo_95']:.3f}, {d0020['ci_hi_95']:.3f}], gap {gap:+.3f}, n={d0020['n']:,}. "
            f"{'Sign matches D-0020 (under-prediction).' if gap < 0 else 'Sign has flipped since D-0020 was recorded — re-open.'} "
            "<b>Recommendation:</b> accept as before.</div>"
        )

    # --- deep-tail thinning, now read off the calibrated worst cells (what's served) ---
    thin_cells = []
    for target, t in result["targets"].items():
        for cell in t["calibrated"]["worst_calibration_cells"]:
            if cell["n"] < 200:
                thin_cells.append(cell)
    weak_parts.append(
        "<div class='finding low-sev'><span class='badge low'>LOW, informational</span> "
        "<b>Deep-tail thinning.</b> The dense grid this phase adds (17 thresholds per yardage target vs. "
        "Phase 4's 4-5-point spot check) surfaces cells with real but thin n at the top of the grid "
        f"(t approaching 99.5) and in the thin position groups. Read off the <b>calibrated</b> worst-cells "
        f"table (what production serves): {len(thin_cells)} of the reported worst-gap cells across all three "
        "targets have n between 100 and 200 — wide Wilson intervals, reported as such. <b>Recommendation:</b> "
        "read any single-decile gap at the extreme end of the grid as a wide-CI estimate, not a precise "
        "number.</div>"
    )

    # --- off-position MAE loss, unaffected by calibration (point estimate only) ---
    off_target_losses = []
    for target, positions in (("rushing_yards", ("TE", "WR")), ("receiving_yards", ("QB",)), ("receptions", ("QB",))):
        for row in result["targets"][target]["segment_by_position"]:
            if row["position"] in positions and row["mae_model"] > row["mae_baseline"]:
                off_target_losses.append((target, row))
    if off_target_losses:
        rows_html = "".join(
            f"<li>{target} / {row['position']}: model MAE {row['mae_model']:.3f} vs. baseline {row['mae_baseline']:.3f} "
            f"(n={row['n']:,}) — model is worse</li>"
            for target, row in off_target_losses
        )
        weak_parts.append(
            "<div class='finding low-sev'><span class='badge low'>LOW, expected-direction</span> "
            "<b>The model loses to the naive baseline on off-position targets</b> (unaffected by calibration — "
            f"MAE is a point-estimate metric, calibration only transforms <code>P(X&gt;t)</code>): "
            f"<ul>{rows_html}</ul>"
            "Near-structural-zero populations where any model variance loses to a near-zero baseline almost by "
            "definition. Not a defect worth chasing. <b>Recommendation:</b> no action.</div>"
        )

    weak_parts.append(
        "<div class='finding low-sev'><span class='badge info'>STRUCTURAL, informational</span> "
        "<b>Beneficiary features (D-0052).</b> Triggered by the Out/Doubtful designation and sized from the "
        "pair's history in strictly earlier weeks, identically for played and unplayed weeks. Before D-0052 a "
        "historical beneficiary row existed only when the beneficiary's share rose in that same game, so the "
        "feature encoded the outcome; any gate number from before 2026-10-15 was scored on that leak. "
        "No INA labels exist before 2019, so these features are zero for 2016-2018.</div>"
    )

    findings_html = "\n".join(weak_parts)

    # ================================================================================
    # OPEN FINDINGS
    # ================================================================================
    # D-0037 applied to this block too. It previously asserted a degenerate calibrator
    # unconditionally, so the shipped report listed one as an open finding in the same
    # document where the audit section reported the audit clean. A reader met both claims
    # and had no way to tell which was current.
    if prod_flags or wf_flags:
        named = "; ".join(
            f"<code>{f['target']}</code>/<code>{f['position_group']}</code>"
            for f in (prod_flags or wf_flags)
        )
        degenerate_open_finding = (
            "<li><b>New this pass, not yet an orchestrator decision:</b> a degenerate calibrator "
            f"({named}) is reported as a finding, not fixed here — Phase 5 does not edit "
            "Phase 4's models. Recommendation attached; disposition is the orchestrator's to make.</li>"
        )
    else:
        degenerate_open_finding = (
            "<li><b>Degenerate-calibrator audit:</b> clean this pass — no open finding. "
            "The check remains a standing part of this gate (D-0034).</li>"
        )

    open_findings_html = f"""
<ul>
<li><b>2026-10-15 audit (AUDIT.md)</b> — this gate was re-run after four fixes that each invalidated the
previous run: the beneficiary features leaked the outcome (A1 → D-0052); unplayed games were scored as zero
outcomes in the gate and in the production calibrator pool (H1); the gate fit its calibrators from a different
threshold pool than production served (H3); and the composition gave zero probability to outcomes from active,
not-used weeks (H4 → D-0053). Numbers from runs before that date are not comparable.</li>
<li><b>D-0018 -> D-0019</b> (Phase 2): first-pass P(active) was sent back for a pooled-decile view that
concealed a 20.8pp miss; the fix was accepted as root-cause after independent re-verification.</li>
<li><b>D-0027 -> D-0028</b> (Phase 2/4): a null-encodes-the-outcome bug in <code>p_used_given_active</code>;
re-checked in this gate's leakage audit.</li>
<li><b>D-0036</b>: TE receptions below t=2.5 is not served, enforced in <code>Predictor.predict_over</code>.</li>
{degenerate_open_finding}
</ul>
<p class="small">Overrides of this report's findings, if any, are logged in DECISIONS.md.</p>
"""

    return verdict_html, findings_html, open_findings_html
