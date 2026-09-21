"""Per-feature attribution (SHAP), required on every prediction per the phase brief:
"a projection that departs from a posted line without a legible reason is not
actionable." Uses ``shap.TreeExplainer`` — exact, fast for LightGBM, no sampling
approximation needed for the tree structure itself (only the *rows* scored are
sampled, to keep runtime bounded on repeated CLI calls).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import shap


def mean_abs_shap(booster, X: np.ndarray, feature_names: list[str], sample_size: int = 3000) -> pl.DataFrame:
    """Mean |SHAP value| per feature, computed on a deterministic sample (first
    ``sample_size`` rows — not random, so a re-run reproduces the same ranking)."""
    X_sample = X[:sample_size]
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X_sample)
    importance = np.abs(shap_values).mean(axis=0)
    return pl.DataFrame({"feature": feature_names, "mean_abs_shap": importance}).sort(
        "mean_abs_shap", descending=True
    )


def explain_row(booster, x_row: np.ndarray, feature_names: list[str]) -> list[dict]:
    """Per-feature SHAP contribution for a single player-week row, sorted by
    |contribution| descending — the "legible reason" a single prediction ships with."""
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(x_row.reshape(1, -1))[0]
    rows = [
        {"feature": f, "shap_value": float(v), "feature_value": float(x)}
        for f, v, x in zip(feature_names, shap_values, x_row, strict=True)
    ]
    rows.sort(key=lambda r: abs(r["shap_value"]), reverse=True)
    return rows
