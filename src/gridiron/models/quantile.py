"""Rushing yards / receiving yards, conditional on ``used``: a dense LightGBM
quantile grid rather than three interpolated points, per the phase brief ("the book
posts 45.5, not p50").

## Why a grid instead of a fitted parametric family

Both are permitted by the brief. A grid was chosen because the conditional
distribution is genuinely mixed: even restricted to ``touches >= 3`` ("used"), 2.3%
of WR/TE rows are still exactly zero receiving yards (a pure-rusher-with-3-carries
edge case) alongside a long right tail — a single gamma/lognormal shape does not fit
both a residual point mass near zero and a heavy tail well, whereas independently
fit quantiles do, by construction, at the cost of needing an explicit interpolation
and tail-extrapolation rule to answer arbitrary ``t`` (``distribution.py``).

## The grid

Nine points, symmetric around the median, denser in the tails where prop lines
cluster relative to a typical player's central tendency: {0.05, 0.10, 0.20, 0.30,
0.50, 0.70, 0.80, 0.90, 0.95}. Within the "9-19 points" range the phase brief asks
for; kept at the low end deliberately — each point is a separately-fit shallow
LightGBM model (small-n guardrail), so the point count multiplies training cost and
overfitting surface directly.

## Regularization, per the small-n guardrail

~35,000 "used" player-weeks pooled across 10 seasons, ~3,000-4,000 per walk-forward
training season. Shallow, heavily regularized trees: ``num_leaves=15``,
``max_depth=4``, ``min_child_samples=80``, ``learning_rate=0.05``, L1/L2 both on,
``n_estimators`` chosen by early stopping against the last 15% of the training rows,
capped at 400. Callers pass rows in chronological order (``season, week``), so that
slice is the most recent weeks — until 2026-10-15 the frames were sorted by
``player_id`` first and the "validation" rows were the newest-ID (youngest) players
(AUDIT.md B14).
"""

from __future__ import annotations

import numpy as np
import polars as pl

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover — make check enforces this at setup
    raise ImportError("lightgbm is required (brew install libomp on Apple Silicon)") from exc

QUANTILE_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95)

_LGB_PARAMS = dict(
    objective="quantile",
    num_leaves=15,
    max_depth=4,
    min_child_samples=80,
    learning_rate=0.05,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l1=0.5,
    lambda_l2=0.5,
    verbosity=-1,
    # Explicit rather than relying on LightGBM's defaults (AUDIT.md D19).
    seed=7,
    deterministic=True,
    force_col_wise=True,
)

#: The upper tail beyond q0.95 decays no faster than an e-fold every this many units.
#: Rows where q0.90 ~ q0.95 produced e-fold scales under 8 yards and probabilities like
#: 5e-4 for p95 + 20 — a near-certainty claim from two almost-equal fitted numbers
#: (AUDIT.md B15). 8 is the scale below which the audit found the tail fragile.
MIN_TAIL_SCALE = 8.0


def _split_validation(n_rows: int, val_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic tail-split for early stopping (never random — a shuffled split
    for a model selection step defeats the point of the walk-forward discipline just
    as surely as a shuffled train/test split would)."""
    cut = int(n_rows * (1 - val_frac))
    idx = np.arange(n_rows)
    return idx[:cut], idx[cut:]


def fit_quantile_models(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[float, "lgb.Booster"]:
    """One booster per quantile level in ``QUANTILE_GRID``, fit on (X, y). Rows must
    already be restricted to the "used" population (``label_used``) by the caller."""
    n = X.shape[0]
    train_idx, val_idx = _split_validation(n)
    models: dict[float, lgb.Booster] = {}
    for q in QUANTILE_GRID:
        params = dict(_LGB_PARAMS, alpha=q)
        if len(val_idx) >= 50:
            train_set = lgb.Dataset(X[train_idx], label=y[train_idx], feature_name=feature_names)
            val_set = lgb.Dataset(X[val_idx], label=y[val_idx], feature_name=feature_names, reference=train_set)
            booster = lgb.train(
                params,
                train_set,
                num_boost_round=400,
                valid_sets=[val_set],
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
            )
        else:
            # too little data for a validation split (early walk-forward seasons) —
            # fit a fixed, small round count instead of early stopping.
            train_set = lgb.Dataset(X, label=y, feature_name=feature_names)
            booster = lgb.train(params, train_set, num_boost_round=100)
        models[q] = booster
    return models


def predict_quantile_grid(models: dict[float, "lgb.Booster"], X: np.ndarray) -> np.ndarray:
    """Returns ``(n, K)`` array of predicted quantile values, ``K = len(QUANTILE_GRID)``
    in ascending level order, with monotonicity enforced (a lower quantile predicted
    above a higher one is a fit artifact, not a real crossing of the distribution) and
    clipped at 0 (yards/receptions cannot be negative)."""
    cols = [models[q].predict(X) for q in QUANTILE_GRID]
    grid = np.stack(cols, axis=1)
    grid = np.clip(grid, 0.0, None)
    grid = np.maximum.accumulate(grid, axis=1)  # enforce non-crossing quantiles
    return grid


def yards_survival(values: np.ndarray, t) -> np.ndarray:
    """Vectorized ``P(X > t | used)`` from a predicted quantile grid ``values`` of
    shape ``(n, K)`` (``K = len(QUANTILE_GRID)``, ascending, post-monotonicity). ``t``
    is a scalar or ``(n,)`` array of thresholds.

    Method: prepend a virtual point ``(value=0, level=0)`` (yards/receptions >= 0, so
    the CDF at 0- is exactly 0), then piecewise-linear interpolate the CDF between grid
    points. Ties in ``values`` (a real possibility under zero-inflation — several low
    quantiles can all be exactly 0) are handled correctly by construction: the "how
    many grid points have value <= t" count-based index naturally lands on the
    *rightmost* tied point, which is the correct right-continuous CDF at a point mass.
    Thresholds at or beyond the top grid quantile (0.95) use an exponential tail fit
    from the last two *distinct* quantile values, so the survival function decays
    smoothly rather than being undefined above the grid — this is what makes
    thresholds like 83.5 on a yardage target answerable at all.
    """
    levels = np.asarray(QUANTILE_GRID, dtype=float)
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    t_arr = np.broadcast_to(np.asarray(t, dtype=float), (n,)).astype(float)

    full_values = np.concatenate([np.zeros((n, 1)), values], axis=1)  # (n, K+1)
    full_levels = np.concatenate([[0.0], levels])  # (K+1,)

    counts = (full_values <= t_arr[:, None]).sum(axis=1)
    idx = counts - 1  # 0..K ; idx == K means "beyond the top real quantile" (tail)
    is_tail = idx == k
    idx_clip = np.clip(idx, 0, k - 1)

    v_lo = np.take_along_axis(full_values, idx_clip[:, None], axis=1).ravel()
    v_hi = np.take_along_axis(full_values, (idx_clip + 1)[:, None], axis=1).ravel()
    l_lo = full_levels[idx_clip]
    l_hi = full_levels[idx_clip + 1]
    denom = np.where(v_hi > v_lo, v_hi - v_lo, 1.0)
    frac = np.clip((t_arr - v_lo) / denom, 0.0, 1.0)
    cdf = l_lo + frac * (l_hi - l_lo)

    tail_rows = np.where(is_tail)[0]
    if len(tail_rows):
        slope = _tail_slope(values[tail_rows])
        v_top = values[tail_rows, -1]
        surv_top = 1.0 - levels[-1]
        surv_t = surv_top * np.exp(slope * (t_arr[tail_rows] - v_top))
        cdf[tail_rows] = 1.0 - np.clip(surv_t, 0.0, surv_top)

    return 1.0 - cdf


def _tail_slope(values: np.ndarray) -> np.ndarray:
    """Log-survival slope of the exponential tail beyond the top quantile, per row: from
    the top value and the nearest *distinct* value below it, decaying no faster than
    ``MIN_TAIL_SCALE`` per e-fold. Shared by ``yards_survival`` and ``yards_mean`` so the
    probability and the mean use the same tail (they used to differ — B15)."""
    levels = np.asarray(QUANTILE_GRID, dtype=float)
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    v_top = values[:, -1]
    surv_top = 1.0 - levels[-1]
    slope = np.full(n, -1.0 / MIN_TAIL_SCALE)
    for i in range(n):
        j = k - 2
        while j >= 0 and values[i, j] >= v_top[i]:
            j -= 1
        if j < 0:
            continue  # every top quantile tied: no information, use the floor scale
        surv_prev = 1.0 - levels[j]
        s_ = (np.log(surv_top) - np.log(surv_prev)) / (v_top[i] - values[i, j])
        if s_ < -1e-6:
            slope[i] = s_
    return np.maximum(slope, -1.0 / MIN_TAIL_SCALE)


def yards_mean(values: np.ndarray) -> np.ndarray:
    """Approximate ``E[X | used]`` per row from the quantile grid: trapezoidal
    integration of the survival function across the grid, plus an analytic
    exponential-tail integral beyond the top quantile. Used only for the point-estimate
    (MAE/RMSE) comparison against the naive baseline — the probability contract itself
    (``yards_survival``) does not depend on this being exact."""
    levels = np.asarray(QUANTILE_GRID, dtype=float)
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    full_values = np.concatenate([np.zeros((n, 1)), values], axis=1)
    full_levels = np.concatenate([[0.0], levels])
    surv = 1.0 - full_levels  # (K+1,)
    seg = 0.5 * (surv[:-1] + surv[1:])[None, :] * (full_values[:, 1:] - full_values[:, :-1])
    body = seg.sum(axis=1)

    surv_top = 1.0 - levels[-1]
    tail = surv_top / (-_tail_slope(values))
    return body + tail


def build_design_matrix(df: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
    return df.select(feature_names).to_numpy().astype(float)
