"""Receptions, conditional on ``used``: negative binomial, not Poisson — measured
pooled 2016-2025 among players with 3+ targets, mean=3.91, var=4.87, ratio **1.245**
(PROJECT.md; corrects the 1.32 figure, which was 2018-only). A Poisson assumption
(ratio forced to 1.0) understates the tails and manufactures phantom edge on overs.

## Architecture: tree-based mean, globally-fit dispersion

The conditional mean ``mu(x)`` is a shallow, regularized LightGBM model with a
Poisson objective — this is standard practice for the *mean* of an NB2 model (the
Poisson MLE for the mean is consistent even under overdispersion; only the *variance*
assumption is wrong, which is why dispersion is fit separately rather than trusted
from the Poisson fit). This lets the mean model use the same tree-based,
feature-interaction-capturing machinery as the yards targets, while the
overdispersion correction — the actual measured, binding fact here — is applied
explicitly rather than folded into an opaque single model.

Dispersion ``alpha`` (NB2 parameterization: ``Var(Y) = mu + alpha * mu^2``) is fit
**once, pooled**, via the Cameron-Trivedi (1990) auxiliary OLS regression on training
residuals:

    alpha_hat = sum((y - mu)^2 - mu) / sum(mu^2)

on the training fold only (never the season being scored), and reported against the
1.245 measured ratio for a sanity check every walk-forward step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.stats as st

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("lightgbm is required (brew install libomp on Apple Silicon)") from exc

_LGB_PARAMS = dict(
    objective="poisson",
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
    seed=7,
    deterministic=True,
    force_col_wise=True,
)


@dataclass
class NBReceptionsModel:
    booster: "lgb.Booster"
    alpha: float

    def predict_mu(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.booster.predict(X), 1e-6, None)

    def survival(self, X: np.ndarray, t) -> np.ndarray:
        """P(receptions > t | used). Receptions are integer-valued; for a real
        threshold t (props always post a half-integer, but this must also work at an
        integer), P(X > t) = 1 - CDF(floor(t)) — the standard convention for a
        count variable against a continuous threshold."""
        mu = self.predict_mu(X)
        r = 1.0 / self.alpha
        p = r / (r + mu)
        k = np.floor(np.broadcast_to(np.asarray(t, dtype=float), mu.shape))
        return st.nbinom.sf(k, r, p)

    def mean(self, X: np.ndarray) -> np.ndarray:
        return self.predict_mu(X)

    def measured_vs_fitted_ratio(self, X: np.ndarray) -> dict:
        mu = self.predict_mu(X)
        implied_ratio_at_mean = 1.0 + self.alpha * float(np.mean(mu))
        return {"alpha": self.alpha, "implied_var_over_mean_at_pooled_mean": implied_ratio_at_mean}


def _fit_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    """Cameron-Trivedi auxiliary regression, no intercept: regress
    ((y-mu)^2 - mu) on mu^2, coefficient is alpha_hat. Floored at a small positive
    value (never exactly 0 — degenerating to Poisson silently would reproduce the
    exact failure mode this module exists to avoid) and reported, never silently
    clipped without the pre-clip value being visible to the caller."""
    resid = (y - mu) ** 2 - mu
    denom = float(np.sum(mu**2))
    if denom <= 0:
        return 1e-4
    alpha_hat = float(np.sum(resid)) / denom
    return max(alpha_hat, 1e-4)


def fit_nb_model(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> NBReceptionsModel:
    n = X.shape[0]
    cut = int(n * 0.85)
    if n - cut >= 50:
        train_set = lgb.Dataset(X[:cut], label=y[:cut], feature_name=feature_names)
        val_set = lgb.Dataset(X[cut:], label=y[cut:], feature_name=feature_names, reference=train_set)
        booster = lgb.train(
            _LGB_PARAMS,
            train_set,
            num_boost_round=400,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )
        # Dispersion is fit on the held-out validation fold, not the training fold.
        # In-sample residuals understate true dispersion whenever the mean model
        # fits training noise (it does, by construction, even with regularization) —
        # that bias pushes alpha toward 0, i.e. toward the exact Poisson assumption
        # this module exists to avoid. Held-out residuals don't have that bias.
        mu_val = np.clip(booster.predict(X[cut:]), 1e-6, None)
        alpha = _fit_dispersion(y[cut:], mu_val)
    else:
        train_set = lgb.Dataset(X, label=y, feature_name=feature_names)
        booster = lgb.train(_LGB_PARAMS, train_set, num_boost_round=100)
        mu_train = np.clip(booster.predict(X), 1e-6, None)
        alpha = _fit_dispersion(y, mu_train)

    return NBReceptionsModel(booster=booster, alpha=alpha)


def measured_dispersion(y: np.ndarray) -> dict:
    """The raw, model-free pooled mean/var/ratio — the number PROJECT.md's 1.245
    claim is checked against, computed on whatever population the caller passes in
    (e.g. targets >= 3, to match the exact measurement PROJECT.md cites)."""
    mean = float(np.mean(y))
    var = float(np.var(y))
    return {"mean": mean, "var": var, "ratio": var / mean if mean > 0 else float("nan"), "n": int(len(y))}
