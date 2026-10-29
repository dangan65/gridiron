"""Tests for gridiron.models — Phase 4, the distributional models.

Split by cost: synthetic, no-I/O tests for the statistical machinery (quantile
survival/mean, NB dispersion, stage-one composition, baseline leakage) run first and
fast; a handful of real-data tests reuse the Parquet cache already on disk (season
2019, per the repo convention set in tests/test_warehouse.py) to prove the pipeline
behaves correctly against real rows without paying for a full 10-season walk-forward
fit in the test suite — that cost belongs to `make train`, not `pytest`.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gridiron.ingest import nflverse as nv
from gridiron.ingest import warehouse as wh
from gridiron.models import baseline as bl
from gridiron.models import dataset as ds
from gridiron.models import distribution as dist
from gridiron.models import quantile as qm
from gridiron.models import receptions as rc
from gridiron.models import stage1

CACHED_SEASON = 2019


def _ensure_cache() -> None:
    nv.load_injuries([CACHED_SEASON])
    nv.load_player_stats([CACHED_SEASON])
    nv.load_snap_counts([CACHED_SEASON])
    nv.load_rosters_weekly([CACHED_SEASON])
    nv.load_schedules([CACHED_SEASON])
    nv.load_pbp([CACHED_SEASON])
    nv.load_players()


@pytest.fixture(scope="module")
def con():
    _ensure_cache()
    connection = wh.open_warehouse()
    yield connection
    connection.close()


# --------------------------------------------------------------------------------
# quantile.py — synthetic, no I/O
# --------------------------------------------------------------------------------


def test_yards_survival_monotone_non_increasing_in_t() -> None:
    grid = np.array([[1.0, 4.0, 8.0, 12.0, 20.0, 30.0, 40.0, 55.0, 70.0]])
    ts = np.linspace(-5, 300, 60)
    surv = np.array([qm.yards_survival(grid, t)[0] for t in ts])
    assert np.all(np.diff(surv) <= 1e-9)  # non-increasing
    assert surv.max() <= 1.0 + 1e-9
    assert surv.min() >= -1e-9


def test_yards_survival_handles_point_mass_at_zero() -> None:
    # several low quantiles tied at exactly 0 (zero-inflation edge case)
    grid = np.array([[0.0, 0.0, 0.0, 0.0, 2.0, 8.0, 15.0, 25.0, 40.0]])
    surv_at_0 = qm.yards_survival(grid, 0.0)[0]
    # P(X > 0) should equal 1 - (largest level whose value <= 0) = 1 - 0.30 (4th grid point)
    assert surv_at_0 == pytest.approx(1.0 - 0.30, abs=1e-6)
    surv_below = qm.yards_survival(grid, -0.5)[0]
    assert surv_below == pytest.approx(1.0)


def test_yards_survival_decays_past_top_quantile() -> None:
    grid = np.array([[1.0, 4.0, 8.0, 12.0, 20.0, 30.0, 40.0, 55.0, 70.0]])
    surv_95 = qm.yards_survival(grid, 70.0)[0]
    assert surv_95 == pytest.approx(0.05, abs=1e-6)
    surv_far = qm.yards_survival(grid, 500.0)[0]
    assert 0.0 <= surv_far < 0.05


def test_predict_quantile_grid_enforces_monotonicity_and_nonnegativity() -> None:
    class _FakeBooster:
        def __init__(self, val: float):
            self.val = val

        def predict(self, X):
            return np.full(X.shape[0], self.val)

    # deliberately out-of-order predictions per level (a plausible fit artifact)
    models = {
        0.05: _FakeBooster(5.0),
        0.10: _FakeBooster(2.0),  # crosses below 0.05's prediction
        0.20: _FakeBooster(-1.0),  # negative
        0.30: _FakeBooster(6.0),
        0.50: _FakeBooster(10.0),
        0.70: _FakeBooster(9.0),  # crosses below 0.50
        0.80: _FakeBooster(20.0),
        0.90: _FakeBooster(25.0),
        0.95: _FakeBooster(30.0),
    }
    grid = qm.predict_quantile_grid(models, np.zeros((3, 1)))
    assert (grid >= 0.0).all()
    assert (np.diff(grid, axis=1) >= 0.0).all()


def test_yards_mean_is_finite_and_positive_for_typical_grid() -> None:
    grid = np.array([[1.0, 4.0, 8.0, 12.0, 20.0, 30.0, 40.0, 55.0, 70.0]])
    mean = qm.yards_mean(grid)[0]
    assert np.isfinite(mean)
    assert mean > 20.0  # should sit somewhere above the median (right-skewed)


# --------------------------------------------------------------------------------
# receptions.py — synthetic, no I/O
# --------------------------------------------------------------------------------


def test_measured_dispersion_recovers_known_nb_ratio() -> None:
    rng = np.random.default_rng(0)
    mu = 4.0
    alpha = 0.25  # Var = mu + alpha*mu^2 => ratio = 1 + alpha*mu = 2.0
    r = 1.0 / alpha
    p = r / (r + mu)
    y = rng.negative_binomial(r, p, size=200_000)
    measured = rc.measured_dispersion(y)
    assert measured["ratio"] == pytest.approx(2.0, rel=0.03)


def test_nb_model_survival_matches_poisson_in_low_dispersion_limit() -> None:
    import scipy.stats as st

    class _ConstBooster:
        def predict(self, X):
            return np.full(X.shape[0], 3.0)

    model = rc.NBReceptionsModel(booster=_ConstBooster(), alpha=1e-6)
    X = np.zeros((5, 1))
    surv = model.survival(X, 4.5)
    poisson_surv = st.poisson.sf(4, 3.0)
    assert surv[0] == pytest.approx(poisson_surv, abs=1e-3)


def test_nb_model_survival_fatter_tail_than_poisson_when_overdispersed() -> None:
    import scipy.stats as st

    class _ConstBooster:
        def predict(self, X):
            return np.full(X.shape[0], 3.0)

    model = rc.NBReceptionsModel(booster=_ConstBooster(), alpha=0.5)
    X = np.zeros((5, 1))
    nb_surv = model.survival(X, 7.5)[0]
    poisson_surv = st.poisson.sf(7, 3.0)
    assert nb_surv > poisson_surv  # the whole point of NB over Poisson


def test_survival_monotone_non_increasing_in_t_nb() -> None:
    class _ConstBooster:
        def predict(self, X):
            return np.full(X.shape[0], 3.5)

    model = rc.NBReceptionsModel(booster=_ConstBooster(), alpha=0.2)
    X = np.zeros((3, 1))
    ts = np.arange(-1, 20)
    surv = np.array([model.survival(X, t)[0] for t in ts])
    assert np.all(np.diff(surv) <= 1e-12)


# --------------------------------------------------------------------------------
# stage1.py — synthetic, no I/O
# --------------------------------------------------------------------------------


def test_compute_active_used_prob_multiplies_with_no_fallback() -> None:
    df = pl.DataFrame(
        {
            "p_active": [0.9, None, 0.5, 0.8],
            "p_used_given_active": [0.7, None, None, 0.3],
        }
    )
    out = stage1.compute_active_used_prob(df)
    assert out["p_active_used"][0] == pytest.approx(0.9 * 0.7)
    assert out["p_active_used"][1] is None  # null p_active propagates, never guessed
    assert out["p_active_used"][2] is None  # null p_used_given_active propagates too — no fallback
    assert out["p_active_used"][3] == pytest.approx(0.8 * 0.3)


# --------------------------------------------------------------------------------
# baseline.py — leakage
# --------------------------------------------------------------------------------


def test_baseline_never_uses_current_week_outcome() -> None:
    df = pl.DataFrame(
        {
            "player_id": ["a"] * 4,
            "season": [2023] * 4,
            "week": [1, 2, 3, 4],
            "opp_pos_rank_L4": [None, None, None, 16.5],
            "rushing_yards": [10.0, 1000.0, 10.0, 10.0],  # week 2 outcome is a poison value
        }
    )
    out = bl.add_baseline_predictions(df, "rushing_yards")
    # week 3's baseline must not reflect week 2's poison outcome disproportionately
    # via anything other than a legitimate trailing average, and week 1 (no history)
    # must be 0, never derived from its own outcome.
    week1 = out.filter(pl.col("week") == 1)["rushing_yards_baseline"][0]
    assert week1 == 0.0
    week2 = out.filter(pl.col("week") == 2)["rushing_yards_baseline"][0]
    assert week2 == pytest.approx(10.0)  # only week 1 is in history, not week 2 itself


# --------------------------------------------------------------------------------
# dataset.py — real data (season 2019 cache)
# --------------------------------------------------------------------------------


def test_load_modeling_frame_grain_and_used_label(con) -> None:
    lo, hi = ds.full_history_range(con)
    df = ds.load_modeling_frame(con, CACHED_SEASON, CACHED_SEASON)
    assert df.height > 0
    dupes = df.group_by(["season", "week", "player_id"]).len().filter(pl.col("len") > 1)
    assert dupes.height == 0
    assert set(df["season"].unique().to_list()) == {CACHED_SEASON}
    # label_used matches the exact threshold Phase 2's usage.py trains on
    recomputed = (df["targets"] + df["carries"]) >= 3
    assert (df["label_used"] == recomputed).all()
    assert lo <= CACHED_SEASON <= hi


def test_encode_features_one_hot_position(con) -> None:
    df = ds.load_modeling_frame(con, CACHED_SEASON, CACHED_SEASON)
    out, feature_names = ds.encode_features(df)
    assert "pos_WR" in feature_names
    wr_rows = out.filter(pl.col("position") == "WR")
    assert (wr_rows["pos_WR"] == 1).all()
    assert (wr_rows["pos_QB"] == 0).all()
    # every declared feature actually exists as a numeric column ready for a design matrix
    X = out.select(feature_names).to_numpy().astype(float)
    assert X.shape[1] == len(feature_names)


# --------------------------------------------------------------------------------
# End-to-end on a reduced real slice — fast (single season, capped rounds)
# --------------------------------------------------------------------------------


def test_quantile_fit_predict_survival_roundtrip_on_real_data(con) -> None:
    df = ds.load_modeling_frame(con, CACHED_SEASON, CACHED_SEASON)
    df, feature_names = ds.encode_features(df)
    used = df.filter(pl.col("label_used"))
    assert used.height > 200
    X = qm.build_design_matrix(used, feature_names)
    y = used["receiving_yards"].to_numpy()
    models = qm.fit_quantile_models(X, y, feature_names)
    assert set(models.keys()) == set(qm.QUANTILE_GRID)
    grid = qm.predict_quantile_grid(models, X)
    assert grid.shape == (X.shape[0], len(qm.QUANTILE_GRID))
    assert (grid >= 0).all()
    assert (np.diff(grid, axis=1) >= -1e-9).all()
    surv_low = qm.yards_survival(grid, 5.0)
    surv_high = qm.yards_survival(grid, 100.0)
    assert (surv_low >= surv_high - 1e-9).all()  # monotone in t, row-wise


def test_nb_fit_predict_survival_roundtrip_on_real_data(con) -> None:
    df = ds.load_modeling_frame(con, CACHED_SEASON, CACHED_SEASON)
    df, feature_names = ds.encode_features(df)
    used = df.filter(pl.col("label_used"))
    X = used.select(feature_names).to_numpy().astype(float)
    y = used["receptions"].to_numpy()
    model = rc.fit_nb_model(X, y, feature_names)
    assert model.alpha > 0.0  # never collapses to exact Poisson
    mu = model.mean(X)
    assert (mu > 0).all()
    surv = model.survival(X, 4.5)
    assert (surv >= 0).all() and (surv <= 1).all()


# --------------------------------------------------------------------------------
# distribution.py — artifact save/load round-trip on tiny synthetic models
# --------------------------------------------------------------------------------


def test_predictor_save_load_roundtrip_and_composition(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dist, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dist, "MANIFEST_PATH", tmp_path / "manifest.json")

    feature_names = list(ds.NUMERIC_FEATURES) + [f"is_{c}" for c in ds.BOOLEAN_FEATURES] + [
        f"pos_{p}" for p in ds.POSITIONS
    ]
    n = 300
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, len(feature_names)))
    y_rush = np.clip(rng.normal(30, 15, size=n), 0, None)
    y_rec = rng.poisson(3.0, size=n)

    yards_models = {
        "rushing_yards": qm.fit_quantile_models(X, y_rush, feature_names),
        "receiving_yards": qm.fit_quantile_models(X, y_rush, feature_names),
    }
    receptions_model = rc.fit_nb_model(X, y_rec, feature_names)

    dist.save_artifacts(yards_models, receptions_model, feature_names, calibrators={}, extra_manifest={})
    predictor = dist.Predictor.load()

    df = pl.DataFrame(
        {f: [0.0] for f in ds.NUMERIC_FEATURES}
        | {c: [False] for c in ds.BOOLEAN_FEATURES}
        | {"position": ["WR"], "p_active": [0.9], "p_used_given_active": [0.6]}
    )
    p_over_low = predictor.predict_over(df, "rushing_yards", 5.0)[0]
    p_over_high = predictor.predict_over(df, "rushing_yards", 200.0)[0]
    assert 0.0 <= p_over_high <= p_over_low <= 0.9 * 0.6 + 1e-9

    p_over_rec = predictor.predict_over(df, "receptions", 2.5)[0]
    assert 0.0 <= p_over_rec <= 0.9 * 0.6 + 1e-9

    contributions = predictor.explain_row(df, "rushing_yards")
    assert len(contributions) == len(feature_names)
    assert {"feature", "shap_value", "feature_value"} <= contributions[0].keys()


def test_predictor_predict_over_stays_monotone_in_t_with_a_real_calibrator(tmp_path, monkeypatch) -> None:
    """Pins the exact failure mode Phase 5 warned about: a per-threshold calibrator
    patch could produce P(X>40) > P(X>30). Here the calibrator is a genuine,
    non-trivial fitted isotonic map (not identity), applied through the real
    Predictor.predict_over code path, and checked on a dense threshold grid."""
    monkeypatch.setattr(dist, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dist, "MANIFEST_PATH", tmp_path / "manifest.json")

    feature_names = list(ds.NUMERIC_FEATURES) + [f"is_{c}" for c in ds.BOOLEAN_FEATURES] + [
        f"pos_{p}" for p in ds.POSITIONS
    ]
    n = 400
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, len(feature_names)))
    y_rush = np.clip(rng.normal(40, 20, size=n), 0, None)
    y_rec = rng.poisson(4.0, size=n)

    yards_models = {
        "rushing_yards": qm.fit_quantile_models(X, y_rush, feature_names),
        "receiving_yards": qm.fit_quantile_models(X, y_rush, feature_names),
    }
    receptions_model = rc.fit_nb_model(X, y_rec, feature_names)

    # a genuine, non-degenerate isotonic calibrator (deliberately not identity —
    # under-corrects the low range, over-corrects the high range) applied to every
    # group this predictor will see in the test rows below.
    real_calibrator = {
        "method": "isotonic",
        "x": [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
        "y": [0.0, 0.02, 0.05, 0.5, 0.55, 0.92, 1.0],
    }
    calibrators = {
        "rushing_yards": {"QB": real_calibrator, "RB": real_calibrator, "OTHER": real_calibrator},
        "receiving_yards": {"TE": real_calibrator, "WR": real_calibrator, "RB": real_calibrator, "OTHER": real_calibrator},
        "receptions": {"TE": real_calibrator, "WR": real_calibrator, "RB": real_calibrator, "OTHER": real_calibrator},
    }

    dist.save_artifacts(yards_models, receptions_model, feature_names, calibrators=calibrators, extra_manifest={})
    predictor = dist.Predictor.load()

    for position in ("QB", "RB", "WR", "TE"):
        df = pl.DataFrame(
            {f: [0.3] for f in ds.NUMERIC_FEATURES}
            | {c: [False] for c in ds.BOOLEAN_FEATURES}
            | {"position": [position], "p_active": [0.95], "p_used_given_active": [0.8]}
        )
        for target, t_grid in [
            ("rushing_yards", np.linspace(-5, 150, 60)),
            ("receiving_yards", np.linspace(-5, 150, 60)),
            ("receptions", np.linspace(-1, 12, 60)),
        ]:
            p_over = np.array([predictor.predict_over(df, target, float(t))[0] for t in t_grid])
            p_over = p_over[~np.isnan(p_over)]  # D-0036's unpriced slice is blank, not a number
            assert np.all(np.diff(p_over) <= 1e-9), f"monotonicity broken: target={target} position={position}"
            assert np.all((p_over >= -1e-9) & (p_over <= 1.0 + 1e-9))


def test_te_receptions_below_2_5_is_never_served(tmp_path, monkeypatch) -> None:
    """D-0036 said 'excluded in code, not by documentation'; until 2026-10-15 no code did
    it and the board printed P(>1.5) for TEs (AUDIT.md H2). Pin it."""
    monkeypatch.setattr(dist, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dist, "MANIFEST_PATH", tmp_path / "manifest.json")
    feature_names = list(ds.NUMERIC_FEATURES) + [f"is_{c}" for c in ds.BOOLEAN_FEATURES] + [
        f"pos_{p}" for p in ds.POSITIONS
    ]
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, len(feature_names)))
    y = np.clip(rng.normal(30, 15, size=300), 0, None)
    yards = {t: qm.fit_quantile_models(X, y, feature_names) for t in ("rushing_yards", "receiving_yards")}
    dist.save_artifacts(yards, rc.fit_nb_model(X, rng.poisson(3.0, 300), feature_names), feature_names, {}, {})
    predictor = dist.Predictor.load()
    df = pl.DataFrame(
        {f: [0.0, 0.0] for f in ds.NUMERIC_FEATURES}
        | {c: [False, False] for c in ds.BOOLEAN_FEATURES}
        | {"position": ["TE", "WR"], "p_active": [0.9, 0.9], "p_used_given_active": [0.7, 0.7]}
    )
    low = predictor.predict_over(df, "receptions", 1.5)
    assert np.isnan(low[0]) and not np.isnan(low[1])
    assert not np.isnan(predictor.predict_over(df, "receptions", 2.5)).any()
    assert not np.isnan(predictor.predict_over(df, "receiving_yards", 1.5)).any()


# --- A0: the conditional projection (spec 2026-09-24) ---------------------------------


def _live_week_frame():
    """A real feature frame for the most recent week in the warehouse."""
    from gridiron.ingest import warehouse as wh

    con = wh.open_warehouse()
    try:
        row = con.execute(
            "SELECT season, MAX(week) FROM features GROUP BY season ORDER BY season DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        season, week = int(row[0]), int(row[1])
        return con.execute(
            "SELECT * FROM features WHERE season = ? AND week = ?", [season, week]
        ).pl()
    finally:
        con.close()


def test_conditional_mean_equals_unconditional_divided_by_availability():
    """`predict_active_mean` answers 'what if he plays?'; `predict_mean` answers 'what do
    we expect, averaging over him possibly sitting'. With the not-used term (D-0053) the
    first is the second divided by P(active) — pinned rather than assumed."""
    df = _live_week_frame()
    if df is None or df.height == 0:
        pytest.skip("no feature rows in the warehouse")
    try:
        p = dist.Predictor.load()
    except FileNotFoundError:
        pytest.skip("no trained artifacts on disk")

    pa = df["p_active"].to_numpy().astype(float)
    keep = ~np.isnan(pa) & (pa > 0.05)

    for target in ("receiving_yards", "rushing_yards", "receptions"):
        uncond = p.predict_mean(df, target)[keep]
        cond = p.predict_active_mean(df, target)[keep]
        np.testing.assert_allclose(cond, uncond / pa[keep], rtol=1e-9)


def test_conditional_mean_is_never_below_the_unconditional_one():
    """P(active and used) <= 1, so conditioning can only raise the number. A conditional
    projection below its unconditional counterpart would mean the availability term
    exceeded 1, which is incoherent."""
    df = _live_week_frame()
    if df is None or df.height == 0:
        pytest.skip("no feature rows in the warehouse")
    try:
        p = dist.Predictor.load()
    except FileNotFoundError:
        pytest.skip("no trained artifacts on disk")
    for target in ("receiving_yards", "rushing_yards", "receptions"):
        uncond = p.predict_mean(df, target)
        cond = p.predict_active_mean(df, target)
        m = ~(np.isnan(uncond) | np.isnan(cond))
        assert (cond[m] >= uncond[m] - 1e-9).all(), f"{target}: conditional fell below unconditional"


def test_threshold_probabilities_are_unaffected_by_the_conditional_projection():
    """The regression that matters most. `P(>t)` is unconditional by design — a scratch
    loses that question — and it is the property verified within 6.2pp out-of-sample.
    Adding a conditional point estimate must not perturb it."""
    df = _live_week_frame()
    if df is None or df.height == 0:
        pytest.skip("no feature rows in the warehouse")
    try:
        p = dist.Predictor.load()
    except FileNotFoundError:
        pytest.skip("no trained artifacts on disk")
    before = {t: p.predict_over(df, "receiving_yards", t) for t in (19.5, 39.5, 79.5)}
    _ = p.predict_conditional_mean(df, "receiving_yards")
    for t, vals in before.items():
        np.testing.assert_allclose(p.predict_over(df, "receiving_yards", t), vals, rtol=1e-12)


# --- AUDIT.md H1 / H4: completed games only; the not-used term --------------------------


def test_modeling_frame_never_contains_an_unplayed_game(con) -> None:
    """H1: a missing player_stats row is coalesced to 0, which is only a real outcome once
    the game is over. The gate and the production calibrator pool both read this frame."""
    lo, hi = ds.full_history_range(con)
    df = ds.load_modeling_frame(con, lo, hi)
    con.register("_mf", df.select(["season", "week", "team"]).unique().to_arrow())
    n_unplayed = con.execute(
        """
        SELECT COUNT(*) FROM _mf m JOIN (
            SELECT season, week, home_team AS team FROM schedules WHERE game_type='REG' AND result IS NULL
            UNION SELECT season, week, away_team FROM schedules WHERE game_type='REG' AND result IS NULL
        ) u USING (season, week, team)
        """
    ).fetchone()[0]
    con.unregister("_mf")
    assert n_unplayed == 0


def test_notused_table_and_survival_are_exact_and_monotone() -> None:
    from gridiron.models import compose

    rows = [{"position": "TE", "label_active": True, "label_used": False,
             "rushing_yards": 0.0, "receiving_yards": float(v), "receptions": float(v > 0) + float(v > 12)}
            for v in [0] * 150 + [8] * 30 + [25] * 20]
    rows += [{"position": "TE", "label_active": True, "label_used": True,
              "rushing_yards": 0.0, "receiving_yards": 99.0, "receptions": 9.0}] * 50  # excluded: used
    table = compose.fit_notused_table(pl.DataFrame(rows))
    pos = np.array(["TE", "TE", "WR"])
    s = compose.notused_survival(table, "receiving_yards", pos, 19.5)
    assert s[0] == pytest.approx(20 / 200) and s[1] == pytest.approx(20 / 200)
    assert compose.notused_survival(table, "receiving_yards", pos[:1], 7.5)[0] == pytest.approx(50 / 200)
    # WR had no rows of its own, so it falls back to the pooled table (all TE here)
    assert s[2] == pytest.approx(20 / 200)
    grid = [compose.notused_survival(table, "receiving_yards", pos[:1], t)[0] for t in np.linspace(-1, 40, 50)]
    assert np.all(np.diff(grid) <= 1e-12)
    assert compose.notused_mean(table, "receiving_yards", pos[:1])[0] == pytest.approx((30 * 8 + 20 * 25) / 200)


def test_composition_includes_the_not_used_mass() -> None:
    """H4: under the old composition an active player with < 3 touches could never go over."""
    from gridiron.models import compose

    p = compose.compose_over(np.array([0.9]), np.array([0.5]), np.array([0.8]), np.array([0.2]))
    assert p[0] == pytest.approx(0.9 * (0.5 * 0.8 + 0.5 * 0.2))
    old = 0.9 * 0.5 * 0.8
    assert p[0] > old
