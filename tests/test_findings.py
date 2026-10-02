"""Regression tests for the gate report's narrative (`backtest/findings.py`).

This module writes the most consequential prose in the project — the verdict a human
reads to decide what is safe to price — and until now it had **no tests at all**. It has
shipped the same defect twice.

D-0037 ruled: *"a generated report states conclusions computed from its own data.
Narrative asserted alongside the data instead of derived from it is a defect, however
accurate it happens to be on the day it is written."* That fix was applied to **one of
four** hardcoded blocks. The shipped report consequently contained, in the same document:

    "no degenerate (near-constant-output) non-identity calibrator detected"
    "New this pass... the degenerate rushing_yards / OTHER calibrator ... is reported
     as a finding, not fixed here"

The Open Findings section pointed the reader at a defect the audit section said did not
exist. A single test over two synthetic `result` dicts — one clean, one flagged — catches
every occurrence, which is what this file is.
"""

from __future__ import annotations

import pytest

from gridiron.backtest import findings as fx

TARGETS = ("rushing_yards", "receiving_yards", "receptions")


def _coverage() -> dict:
    return {"coverage": 0.77, "ci_lo_95": 0.76, "ci_hi_95": 0.78, "n": 8000, "frac_p10_zero": 0.9}


def _decile_rows() -> list[dict]:
    return [
        {"decile": d, "predicted_mean": d / 10, "actual_rate": d / 10 + 0.05,
         "gap": -0.05, "n": 500, "ci_lo_95": 0.0, "ci_hi_95": 1.0}
        for d in range(0, 10)
    ]


def _threshold_cal() -> dict:
    grids = {"rushing_yards": [19.5, 34.5], "receiving_yards": [19.5], "receptions": [1.5]}
    out: dict = {}
    for group in ("QB", "RB", "WR", "TE", "OTHER", "RB_WR_TE"):
        out[group] = {t: _decile_rows() for t in sorted({v for vs in grids.values() for v in vs})}
    return out


def _result(prod_flags: list[dict] | None = None, wf_flags: list[dict] | None = None) -> dict:
    side = {
        "threshold_calibration": _threshold_cal(),
        "interval_coverage_pooled": _coverage(),
        "interval_coverage_two_sided_subset": _coverage(),
        "worst_calibration_cells": [
            {"position_group": "TE", "threshold": 1.5, "decile": 4, "gap": -0.14,
             "predicted_mean": 0.45, "actual_rate": 0.59, "n": 820},
            {"position_group": "QB", "threshold": 79.5, "decile": 9, "gap": -0.05,
             "predicted_mean": 0.9, "actual_rate": 0.95, "n": 140},
        ],
        "mae_rmse": {"pooled": {"model_mae": 11.4, "baseline_mae": 12.4}},
    }
    # `segment_by_position` sits on the target, not on raw/calibrated.
    return {
        "seasons_scored": [2017, 2018, 2019],
        "targets": {
            t: {
                "raw": dict(side),
                "calibrated": dict(side),
                "segment_by_position": [
                    {"position": "WR", "mae_model": 11.0, "mae_baseline": 12.0, "n": 9000},
                    {"position": "RB", "mae_model": 10.0, "mae_baseline": 11.0, "n": 5000},
                    {"position": "TE", "mae_model": 8.0, "mae_baseline": 9.0, "n": 4000},
                    {"position": "QB", "mae_model": 2.0, "mae_baseline": 1.5, "n": 3000},
                ],
            }
            for t in TARGETS
        },
        "p_active_calibration": {
            "by_group": {
                "RB_WR_TE": [{"decile": 6, "predicted_mean": 0.65, "actual_rate": 0.78,
                              "gap": -0.13, "n": 1601, "ci_lo_95": 0.0, "ci_hi_95": 1.0}],
                "QB": [],
            }
        },
        "degenerate_calibrator_audit": {
            "production_manifest": prod_flags or [],
            "walk_forward_final_season": wf_flags or [],
        },
        "production_wiring_check": {"rushing_yards": {"match": True, "max_abs_diff": 0.0}},
    }


def _all_sections(result: dict) -> str:
    verdict, body, open_findings = fx.build_narrative_sections(result)
    return verdict + body + open_findings


def test_clean_audit_makes_no_degenerate_claim_anywhere():
    """THE regression. With an empty flag list, the words must not appear as an assertion
    in any section — the shipped bug was in Open Findings, which the original D-0037 fix
    never touched."""
    verdict, body, open_findings = fx.build_narrative_sections(_result())
    assert "clean" in open_findings.lower()
    assert "not yet an orchestrator decision" not in open_findings, (
        "Open Findings asserts a degenerate calibrator while the audit is clean — "
        "the exact contradiction D-0037 was written to prevent"
    )
    # The verdict is allowed to explain what the check is for; it must not claim a finding.
    assert "Do not price" not in verdict


def test_flagged_audit_names_the_actual_flagged_group():
    """Prose must name what the audit flagged, not a hardcoded example. The old code said
    'rushing_yards/OTHER' regardless of which group was actually degenerate."""
    flags = [{"target": "receptions", "position_group": "TE", "method": "platt",
              "output_span": 0.0002, "probe_input_range": [0.02, 0.9],
              "probe_output_range": [0.0020, 0.0022]}]
    text = _all_sections(_result(prod_flags=flags))
    assert "receptions" in text and "TE" in text
    assert "not yet an orchestrator decision" in text
    assert "Do not price" in text


def test_a_walk_forward_only_flag_does_not_assert_a_production_defect():
    """The latent half of the bug: a flag in the gate's own refit while the production
    manifest is clean must not produce 'this is a production-serving bug today'."""
    wf = [{"target": "rushing_yards", "position_group": "OTHER", "method": "platt",
           "output_span": 0.0003, "probe_input_range": [0.02, 0.9],
           "probe_output_range": [0.0020, 0.0023]}]
    verdict, _, _ = fx.build_narrative_sections(_result(wf_flags=wf))
    assert "Do not price" not in verdict, (
        "verdict asserts a production exclusion from a walk-forward-only flag"
    )


def test_te_reduction_sentence_is_derived_from_the_rows_not_typed():
    """The third hardcoded block claimed 'decile 3: raw -11.3pp to calibrated -8.9pp, a
    21% reduction' directly beneath a table reading -9.8pp -> -6.9pp. The sentence must
    now move when the data moves."""
    rows = [(3, {"gap": -0.200, "n": 500}, {"gap": -0.100})]
    out = fx._worst_te_reduction(rows)
    assert "-20.0pp" in out and "-10.0pp" in out and "50%" in out
    # and a different input must give a different sentence
    other = fx._worst_te_reduction([(4, {"gap": -0.080, "n": 500}, {"gap": -0.072})])
    assert out != other
    assert "-8.0pp" in other


def test_te_reduction_handles_no_qualifying_cell():
    assert "not measurable" in fx._worst_te_reduction([])


def test_sections_render_without_none_or_dict_leaking_into_the_prose():
    """A missing lookup renders an 'unavailable' branch rather than printing None or {}
    into the page."""
    text = _all_sections(_result())
    for leak in ("None", "{}", "nan"):
        assert leak not in text, f"{leak!r} leaked into the rendered narrative"
