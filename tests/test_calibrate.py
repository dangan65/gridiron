"""Tests for gridiron.models.calibrate — the position-aware post-hoc calibrator Phase 5
required after finding the composed P(X>t) badly miscalibrated for TE and QB.

The one property that must never break: calibration is a monotone non-decreasing map
applied to an already-monotone-non-increasing-in-t survival function, so the composed,
calibrated P(X>t) stays monotone non-increasing in t. That is pinned explicitly here on
a dense t grid, for every calibrator method this module can produce.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridiron.models import calibrate as cal


def test_position_group_for_receiving_and_rushing() -> None:
    assert cal.position_group_for("receiving_yards", "TE") == "TE"
    assert cal.position_group_for("receiving_yards", "WR") == "WR"
    assert cal.position_group_for("receiving_yards", "RB") == "RB"
    assert cal.position_group_for("receiving_yards", "QB") == "OTHER"
    assert cal.position_group_for("receptions", "TE") == "TE"
    assert cal.position_group_for("rushing_yards", "QB") == "QB"
    assert cal.position_group_for("rushing_yards", "RB") == "RB"
    assert cal.position_group_for("rushing_yards", "WR") == "OTHER"


def test_per_bin_mae_recovers_zero_for_perfectly_calibrated_input() -> None:
    rng = np.random.default_rng(0)
    p = np.repeat(np.linspace(0.05, 0.95, 10), 500)
    label = (rng.uniform(size=p.shape) < p).astype(float)
    mae = cal.per_bin_mae(p, label, n_bins=10, min_n=30)
    assert mae < 0.03  # near zero, allowing for sampling noise


def test_per_bin_mae_detects_a_biased_input() -> None:
    rng = np.random.default_rng(0)
    p = np.repeat(np.linspace(0.05, 0.95, 10), 500)
    true_rate = np.clip(p + 0.2, 0, 1)  # true rate always 20pp above predicted
    label = (rng.uniform(size=p.shape) < true_rate).astype(float)
    mae = cal.per_bin_mae(p, label, n_bins=10, min_n=30)
    assert mae > 0.15


def test_select_and_fit_falls_back_to_identity_below_min_n() -> None:
    p = np.array([0.1, 0.2, 0.3])
    label = np.array([0.0, 1.0, 0.0])
    result, diag = cal.select_and_fit(p, label, min_n=300)
    assert result["method"] == "identity"
    assert diag["selected"] == "identity"


def test_select_and_fit_handles_all_single_class_pool_without_raising() -> None:
    """Regression test: a legitimate real-world pool — e.g. a low-volume position
    group at a high threshold — can be all-0 (nobody in the pool ever exceeded the
    threshold). Platt (logistic regression) raises on a single-class fit; this must
    not propagate as a crash, it must fall back to isotonic or identity."""
    rng = np.random.default_rng(4)
    n = 5000
    p = rng.uniform(0.0, 0.3, size=n)
    label = np.zeros(n)  # every single row is a "no" — single class throughout
    calibrator, diagnostics = cal.select_and_fit(p, label, min_n=300)
    assert diagnostics["selected"] in ("isotonic", "identity")
    calibrated = cal.apply_calibrator(calibrator, p)
    assert np.all(calibrated >= -1e-9)


def test_select_and_fit_corrects_a_known_biased_signal() -> None:
    """Raw predicted probability systematically understates the truth by 20pp (the
    exact shape of the TE finding) — the fitted calibrator should bring per-bin MAE on
    held-out data much closer to zero than the raw input."""
    rng = np.random.default_rng(1)
    n = 20_000
    p_raw = rng.uniform(0.05, 0.95, size=n)
    true_rate = np.clip(p_raw + 0.20, 0.0, 1.0)
    label = (rng.uniform(size=n) < true_rate).astype(float)

    calibrator, diagnostics = cal.select_and_fit(p_raw, label, min_n=300)
    assert diagnostics["selected"] in ("isotonic", "platt")

    # score the calibrator on a FRESH draw from the same generative process
    p_test = rng.uniform(0.05, 0.95, size=5000)
    true_rate_test = np.clip(p_test + 0.20, 0.0, 1.0)
    label_test = (rng.uniform(size=5000) < true_rate_test).astype(float)

    mae_before = cal.per_bin_mae(p_test, label_test)
    calibrated = cal.apply_calibrator(calibrator, p_test)
    mae_after = cal.per_bin_mae(calibrated, label_test)
    assert mae_after < mae_before * 0.5


def test_apply_calibrator_isotonic_is_monotone_non_decreasing() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 3000)
    true_rate = np.clip(p + 0.1, 0, 1)
    label = (rng.uniform(size=3000) < true_rate).astype(float)
    calibrator = cal.fit_isotonic(p, label)

    grid = np.linspace(0, 1, 201)
    out = cal.apply_calibrator(calibrator, grid)
    assert np.all(np.diff(out) >= -1e-12)


def test_platt_with_negative_slope_is_disqualified_by_select_and_fit() -> None:
    """A pathological inverse relationship (higher raw p -> lower true rate) must never
    win the selection, because an applied negative-slope Platt map would invert the
    monotone-in-t guarantee."""
    rng = np.random.default_rng(3)
    n = 5000
    p = rng.uniform(0.05, 0.95, size=n)
    true_rate = np.clip(1.0 - p, 0.0, 1.0)  # inverted relationship
    label = (rng.uniform(size=n) < true_rate).astype(float)
    calibrator, diagnostics = cal.select_and_fit(p, label, min_n=300)
    assert diagnostics["selected"] != "platt"
    if calibrator["method"] == "platt":  # pragma: no cover - safety net, should never fire
        assert calibrator["a"] >= 0


@pytest.mark.parametrize("method", ["isotonic", "platt", "identity"])
def test_composed_survival_stays_monotone_in_t_after_calibration(method) -> None:
    """The property Phase 5 explicitly asked to have pinned: for every calibrator
    method this module can produce, a monotone-non-increasing-in-t raw survival curve
    stays monotone-non-increasing-in-t after calibration, checked on a dense grid."""
    if method == "isotonic":
        calibrator = {"method": "isotonic", "x": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "y": [0.0, 0.05, 0.5, 0.55, 0.9, 1.0]}
    elif method == "platt":
        calibrator = {"method": "platt", "a": 2.5, "b": -1.0}
    else:
        calibrator = {"method": "identity"}

    # a synthetic but realistic monotone-non-increasing raw survival function of t
    t_grid = np.linspace(-5, 300, 400)
    raw_survival = np.clip(1.0 - t_grid / 120.0, 0.0, 1.0) ** 2  # smooth, non-increasing, in [0,1]
    assert np.all(np.diff(raw_survival) <= 1e-12)  # sanity: the synthetic curve is itself valid

    calibrated = cal.apply_calibrator(calibrator, raw_survival)
    assert np.all(np.diff(calibrated) <= 1e-9), f"monotonicity broken for method={method}"
    assert np.all((calibrated >= -1e-9) & (calibrated <= 1.0 + 1e-9))


# --- degeneracy guard (D-0034) -------------------------------------------------------


def test_saturated_platt_is_detected_as_degenerate():
    """The exact shape Phase 5 found in production: positive slope, huge negative
    intercept, sigmoid parked in its flat tail. Passes the monotonicity guard, maps
    every input to ~0.2%."""
    c = {"method": "platt", "a": 0.15187384550633373, "b": -6.188657349040267}
    p = np.linspace(0.001, 0.9, 500)
    in_span, out_span = cal.calibrator_span(c, p)
    assert out_span < 0.001, f"expected a collapsed map, got span {out_span}"
    assert in_span > 0.5
    assert cal.is_degenerate(c, p)


def test_healthy_calibrator_is_not_degenerate():
    """A real isotonic map over the same inputs must survive the guard — the check has
    to reject collapse without rejecting ordinary calibration."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.0, 1.0, 4000)
    label = (rng.uniform(0, 1, 4000) < np.clip(p * 0.8 + 0.1, 0, 1)).astype(float)
    c = cal.fit_isotonic(p, label)
    assert not cal.is_degenerate(c, p)


def test_select_and_fit_rejects_a_degenerate_platt_in_favour_of_identity():
    """Regression pin for D-0034. A pool with a near-zero base rate is exactly where
    Platt saturates and where per-bin MAE rewards it for doing so: predicting ~0
    everywhere is 'right' almost always. Selection must not take that deal."""
    rng = np.random.default_rng(7)
    n = 6000
    p = rng.uniform(0.0, 0.9, n)
    # base rate ~0.2%, essentially independent of p — the shape that saturates Platt
    label = (rng.uniform(0, 1, n) < 0.002).astype(float)
    c, diag = cal.select_and_fit(p, label)
    chosen = cal.apply_calibrator(c, np.array([0.01, 0.89]))
    assert not cal.is_degenerate(c, p), (
        f"selected a degenerate calibrator: {c} -> {chosen}, diagnostics {diag}"
    )
    assert c["method"] == "identity", f"expected identity fallback, got {c['method']}"


def test_calibrator_cannot_manufacture_certainty() -> None:
    """AUDIT.md B7: every fitted isotonic map reached exactly 1.0, serving P(under)=0. The
    output is held inside [min(raw, eps), max(raw, 1-eps)]; a raw 0 stays 0."""
    from gridiron.models import calibrate as calib

    cal = {"method": "isotonic", "x": [0.0, 0.5, 0.7, 1.0], "y": [0.0, 0.6, 1.0, 1.0]}
    p = np.array([0.0, 0.004, 0.5, 0.75, 0.995, 1.0])
    out = calib.apply_calibrator(cal, p)
    assert out[0] == 0.0
    assert out[3] <= 1 - calib.CERTAINTY_EPS + 1e-12
    assert out[4] == pytest.approx(0.995) and out[5] == pytest.approx(1.0)  # raw already that certain
    assert np.all(np.diff(calib.apply_calibrator(cal, np.linspace(0, 1, 500))) >= -1e-12)
