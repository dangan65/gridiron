"""E4 — early-season shrinkage. Narrow by construction; these tests keep it narrow."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gridiron.models import early_shrink as es


def test_fit_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    pred = rng.uniform(5, 120, 4000)
    actual = 30.0 + 0.90 * (pred - 30.0) + rng.normal(0, 8, 4000)
    params = es.fit(pred, actual)
    assert params is not None
    assert abs(params["slope"] - 0.90) < 0.03


def test_fit_rejects_an_implausible_slope():
    """A wild slope is a broken fit, not a discovery — it must fall back to identity."""
    rng = np.random.default_rng(1)
    pred = rng.uniform(5, 120, 4000)
    actual = 0.2 * pred + rng.normal(0, 5, 4000)   # slope far below the accepted band
    assert es.fit(pred, actual) is None


def test_fit_rejects_a_thin_sample():
    rng = np.random.default_rng(2)
    pred = rng.uniform(5, 120, 50)
    assert es.fit(pred, 0.9 * pred) is None


def test_shrinkage_pulls_toward_the_centre_and_narrows_the_spread():
    params = {"slope": 0.9, "centre": 50.0, "n": 1000}
    pred = np.array([10.0, 50.0, 100.0])
    out = es.apply(params, pred, np.array([1, 1, 1]))
    assert out[1] == pytest.approx(50.0)          # the centre is a fixed point
    assert out[0] > pred[0]                        # below-centre pulled up
    assert out[2] < pred[2]                        # above-centre pulled down
    assert out.std() < pred.std()                  # spread narrowed


def test_shrinkage_applies_only_to_early_weeks():
    """The measured slope REVERSES later in the season (rushing is mildly
    under-confident by week 6), so applying this league-wide would degrade most of the
    year. Weeks past MAX_WEEK must come back untouched."""
    params = {"slope": 0.9, "centre": 50.0, "n": 1000}
    pred = np.array([10.0, 10.0, 10.0, 10.0])
    weeks = np.array([1, 3, 4, 12])
    out = es.apply(params, pred, weeks)
    assert out[0] != pred[0] and out[1] != pred[1]          # weeks 1 and 3 shrunk
    np.testing.assert_array_equal(out[2:], pred[2:])        # weeks 4 and 12 untouched


def test_nothing_is_eligible_while_e4_is_disabled():
    """Superseded by the disable. When E4 was live only rushing_yards was eligible;
    it is now off entirely pending serve-population validation (D-0049)."""
    for target in ("rushing_yards", "receptions", "receiving_yards"):
        assert not es.is_eligible(target)


def test_apply_with_no_params_is_identity():
    pred = np.array([10.0, 50.0, 100.0])
    np.testing.assert_array_equal(es.apply(None, pred, np.array([1, 1, 1])), pred)


def test_fit_all_ignores_ineligible_targets_and_late_weeks():
    rng = np.random.default_rng(3)
    n = 3000
    df = pl.DataFrame({
        "week": rng.integers(1, 4, n),
        "rushing_yards": rng.uniform(1, 150, n),
        "receptions": rng.uniform(1, 10, n),
    })
    preds = {
        "rushing_yards": df["rushing_yards"].to_numpy() / 0.9,
        "receptions": df["receptions"].to_numpy() / 0.9,
    }
    fitted = es.fit_all(df, preds)
    # Nothing is eligible while E4 is disabled, so fit_all returns nothing at all.
    assert fitted == {}


def test_shrinkage_is_disabled_until_revalidated_on_the_serve_population():
    """E4 is off. It helped on the population it was fitted on (`actual > 0`: +0.101 MAE,
    10/10 seasons) and hurt on the population production actually serves (all RB/QB in
    weeks 1-3: -0.411 MAE, 0/10 seasons) -- four times the magnitude, opposite sign.

    Both acceptance tests measured the fit population. Neither measured the serve
    population. Re-enabling requires a third test that does (D-0049)."""
    assert es.ELIGIBLE_TARGETS == (), "E4 re-enabled without serve-population validation"
    assert not es.is_eligible("rushing_yards")


def test_disabled_shrinkage_leaves_predictions_untouched():
    params = {"slope": 0.9, "centre": 30.0, "n": 1000}
    pred = np.array([5.0, 30.0, 120.0])
    # is_eligible gates the call site, so with nothing eligible the model never shrinks
    assert not es.is_eligible("rushing_yards")
    import numpy.testing as npt
    npt.assert_array_equal(es.apply(None, pred, np.array([1, 1, 1])), pred)
