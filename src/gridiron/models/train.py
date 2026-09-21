"""Orchestrates Phase 4 end to end: walk-forward evaluation (season-granular retrain,
matching Phase 2's precedent) against the naive baseline, a final production fit on
the full history, SHAP feature attribution, and artifact save.

## Retrain cadence

**Season-granular**, identical to Phase 2's own walk-forward pattern
(``signals/usage.py``'s ``run_walk_forward``): train on every season strictly before
the one being scored, predict the whole test season, roll forward one season at a
time. This is the cadence production will actually use — a new season's Week 1
already has a full prior season of "used" player-weeks to train on, and retraining
mid-season would add three targets x nine quantile levels x weekly refits for a
population that grows by only ~500-800 "used" rows a week, for negligible calibration
gain over a small-n, shallow-tree model. The first season in the warehouse (2016) has
no prior season and is skipped from walk-forward scoring for that reason — same
boundary Phase 2 hit and documented (D-0019).

## What this computes, and what it doesn't

This is **not** the Phase 5 calibration gate. It reports point-accuracy (MAE/RMSE vs.
the naive baseline, per season and pooled — the phase brief's explicit requirement)
and a threshold-calibration *spot check* (a handful of representative thresholds per
target, deciles of predicted probability against realized frequency, pooled across
walk-forward seasons) as a sanity check that the model is in the right neighborhood
before Phase 5's adversarial, full walk-forward gate runs. Nothing here is a
pass/fail; everything is reported as a finding.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import polars as pl

from gridiron.models import baseline as bl
from gridiron.models import dataset as ds
from gridiron.models import distribution as dist
from gridiron.models import explain as explain_mod
from gridiron.models import quantile as qm
from gridiron.models import receptions as rc
from gridiron.models import stage1
from gridiron.signals.availability import wilson_ci

logger = logging.getLogger("gridiron.models.train")

# Representative thresholds for the threshold-calibration spot check — not exhaustive
# (that is Phase 5's job across a dense grid), chosen to bracket where props actually
# post: modest, median-ish, and deep-tail per target.
_SPOT_THRESHOLDS = {
    "rushing_yards": (19.5, 39.5, 59.5, 79.5),
    "receiving_yards": (19.5, 39.5, 59.5, 79.5),
    "receptions": (1.5, 2.5, 3.5, 4.5, 5.5),
}


def _fit_target_walk_forward(
    train_used: pl.DataFrame, test_full: pl.DataFrame, target: str, feature_names: list[str]
) -> dict:
    X_train = qm.build_design_matrix(train_used, feature_names)
    y_train = train_used[target].to_numpy()
    X_test = test_full.select(feature_names).to_numpy().astype(float)

    if target == "receptions":
        model = rc.fit_nb_model(X_train, y_train, feature_names)
        cond_mean = model.mean(X_test)
        surv_by_t = {t: model.survival(X_test, t) for t in _SPOT_THRESHOLDS[target]}
        diagnostics = {"alpha": model.alpha, **model.measured_vs_fitted_ratio(X_train)}
    else:
        models = qm.fit_quantile_models(X_train, y_train, feature_names)
        grid = qm.predict_quantile_grid(models, X_test)
        cond_mean = qm.yards_mean(grid)
        surv_by_t = {t: qm.yards_survival(grid, t) for t in _SPOT_THRESHOLDS[target]}
        diagnostics = {}

    return {"cond_mean": cond_mean, "surv_by_t": surv_by_t, "diagnostics": diagnostics}


def run_walk_forward(con: duckdb.DuckDBPyConnection, full_df: pl.DataFrame, feature_names: list[str]) -> dict:
    seasons = sorted(full_df["season"].unique().to_list())
    per_season_metrics: dict[int, dict] = {}
    pooled_spot_rows: dict[str, list[dict]] = {t: [] for t in dist.ALL_TARGETS}
    pooled_diagnostics: dict[str, list[dict]] = {"receptions": []}

    full_df = stage1.compute_active_used_prob(full_df)
    full_df = full_df.with_columns(
        pl.when(pl.col("position") == "QB").then(pl.lit("QB")).otherwise(pl.lit("RB_WR_TE")).alias("position_group")
    )
    for target in dist.ALL_TARGETS:
        full_df = bl.add_baseline_predictions(full_df, target)

    # 96 rows (0.11%) carry a null p_active AND a null p_used_given_active — the same
    # 96 rows in both cases (2020 wk4/wk5, 2022 wk17 — documented schedule anomalies,
    # not a Phase 2 gap anymore). p_active_used is therefore null there too, by
    # construction (stage1.py no longer fills either column). Dropped from evaluation
    # rather than silently propagating null/NaN through MAE/reliability.
    n_before = full_df.height
    full_df = full_df.filter(pl.col("p_active_used").is_not_null())
    n_dropped = n_before - full_df.height
    if n_dropped:
        logger.warning("walk-forward: dropped %d/%d rows with null p_active_used", n_dropped, n_before)

    for i, test_season in enumerate(seasons):
        if i == 0:
            continue  # 2016 boundary — no prior season, same as Phase 2's precedent
        train_seasons = seasons[:i]
        train_df = full_df.filter(pl.col("season").is_in(train_seasons))
        test_df = full_df.filter(pl.col("season") == test_season)
        train_used = train_df.filter(pl.col("label_used"))
        if train_used.height < 200:
            logger.warning("season %s: only %d 'used' training rows, skipping", test_season, train_used.height)
            continue

        season_metrics = {}
        for target in dist.ALL_TARGETS:
            result = _fit_target_walk_forward(train_used, test_df, target, feature_names)
            p_active_used = test_df["p_active_used"].to_numpy()
            pred_mean = p_active_used * result["cond_mean"]
            actual = test_df[target].to_numpy()
            baseline_pred = test_df[f"{target}_baseline"].to_numpy()

            mae_model = float(np.mean(np.abs(actual - pred_mean)))
            rmse_model = float(np.sqrt(np.mean((actual - pred_mean) ** 2)))
            mae_base = float(np.mean(np.abs(actual - baseline_pred)))
            rmse_base = float(np.sqrt(np.mean((actual - baseline_pred) ** 2)))
            season_metrics[target] = {
                "n": test_df.height,
                "mae_model": mae_model,
                "rmse_model": rmse_model,
                "mae_baseline": mae_base,
                "rmse_baseline": rmse_base,
            }
            if result["diagnostics"]:
                pooled_diagnostics["receptions"].append({"season": test_season, **result["diagnostics"]})

            pos_group = test_df["position_group"].to_numpy()
            for t, surv in result["surv_by_t"].items():
                p_over = p_active_used * surv
                label_over = (actual > t).astype(int)
                for row_p, row_label, row_pg in zip(p_over, label_over, pos_group, strict=True):
                    pooled_spot_rows[target].append(
                        {"threshold": t, "p_over": float(row_p), "label_over": int(row_label), "position_group": row_pg}
                    )

        per_season_metrics[test_season] = season_metrics

    reliability = _reliability_from_spot_rows(pooled_spot_rows)
    return {
        "per_season_metrics": per_season_metrics,
        "reliability": reliability,
        "receptions_dispersion_by_season": pooled_diagnostics["receptions"],
    }


def _reliability_from_spot_rows(pooled_spot_rows: dict[str, list[dict]]) -> dict:
    """Per D-0019: never a pooled scalar/curve as calibration evidence — split by
    position group (QB vs RB/WR/TE) at minimum, same discipline Phase 2 already
    applies to P(active)."""
    out: dict[str, list[dict]] = {}
    for target, rows in pooled_spot_rows.items():
        if not rows:
            continue
        df = pl.DataFrame(rows)
        target_rows = []
        for (threshold, pos_group), tdf in df.group_by(["threshold", "position_group"]):
            tdf = tdf.with_columns((pl.col("p_over") * 10).floor().clip(0, 9).cast(pl.Int32).alias("decile"))
            for decile, g in tdf.group_by("decile"):
                decile = decile[0] if isinstance(decile, tuple) else decile
                n = g.height
                k = int(g["label_over"].sum())
                lo_ci, hi_ci = wilson_ci(k, n)
                target_rows.append(
                    {
                        "threshold": float(threshold),
                        "position_group": pos_group,
                        "decile": int(decile),
                        "n": n,
                        "predicted_mean": float(g["p_over"].mean()),
                        "actual_rate": k / n,
                        "ci_lo_95": lo_ci,
                        "ci_hi_95": hi_ci,
                    }
                )
        out[target] = sorted(target_rows, key=lambda r: (r["position_group"], r["threshold"], r["decile"]))
    return out


def fit_production_models(full_df: pl.DataFrame, feature_names: list[str]) -> tuple[dict, "rc.NBReceptionsModel"]:
    """Final artifacts, fit on the entire warehouse history — what actually gets
    saved to ``models/`` and served by the CLI."""
    used = full_df.filter(pl.col("label_used"))
    yards_models: dict[str, dict[float, object]] = {}
    for target in dist.YARDS_TARGETS:
        X = qm.build_design_matrix(used, feature_names)
        y = used[target].to_numpy()
        yards_models[target] = qm.fit_quantile_models(X, y, feature_names)

    X = used.select(feature_names).to_numpy().astype(float)
    y = used["receptions"].to_numpy()
    receptions_model = rc.fit_nb_model(X, y, feature_names)
    return yards_models, receptions_model


def compute_shap_importances(
    yards_models: dict, receptions_model: "rc.NBReceptionsModel", full_df: pl.DataFrame, feature_names: list[str]
) -> dict[str, list[dict]]:
    used = full_df.filter(pl.col("label_used"))
    X = used.select(feature_names).to_numpy().astype(float)
    out: dict[str, list[dict]] = {}
    for target in dist.YARDS_TARGETS:
        imp = explain_mod.mean_abs_shap(yards_models[target][0.5], X, feature_names)
        out[target] = imp.to_dicts()
    imp = explain_mod.mean_abs_shap(receptions_model.booster, X, feature_names)
    out["receptions"] = imp.to_dicts()
    return out


def run_training(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> dict:
    lo, hi = ds.full_history_range(con)

    full_df = ds.load_modeling_frame(con, lo, hi).sort(["player_id", "season", "week"])
    full_df, feature_names = ds.encode_features(full_df)

    measured_dispersion = rc.measured_dispersion(
        full_df.filter(pl.col("label_used"))["receptions"].to_numpy()
    )
    measured_dispersion_targets3 = rc.measured_dispersion(
        full_df.filter(pl.col("targets") >= 3)["receptions"].to_numpy()
    )

    wf = run_walk_forward(con, full_df, feature_names)

    logger.info("fitting production models on full history (%d seasons)", hi - lo + 1)
    full_df_with_stage1 = stage1.compute_active_used_prob(full_df)
    for target in dist.ALL_TARGETS:
        full_df_with_stage1 = bl.add_baseline_predictions(full_df_with_stage1, target)
    yards_models, receptions_model = fit_production_models(full_df_with_stage1, feature_names)
    shap_importances = compute_shap_importances(yards_models, receptions_model, full_df_with_stage1, feature_names)

    dist.save_artifacts(
        yards_models,
        receptions_model,
        feature_names,
        extra_manifest={
            "trained_seasons": [lo, hi],
            "requested_seasons": seasons,
            "usage_threshold": ds.USAGE_THRESHOLD,
        },
    )

    summary = {
        "seasons_trained_on": [lo, hi],
        "feature_names": feature_names,
        "receptions_measured_dispersion_used_pop": measured_dispersion,
        "receptions_measured_dispersion_targets3": measured_dispersion_targets3,
        "receptions_fitted_alpha": receptions_model.alpha,
        "receptions_fitted_ratio_check": receptions_model.measured_vs_fitted_ratio(
            full_df_with_stage1.filter(pl.col("label_used")).select(feature_names).to_numpy().astype(float)
        ),
        "walk_forward": wf,
        "shap_importances": shap_importances,
    }

    # Not part of the served artifact (manifest.json is), but a diagnostics dump for
    # Phase 5's benefit — the walk-forward MAE/reliability numbers this phase produced
    # as a sanity check, not a substitute for Phase 5's own adversarial gate.
    import json

    from gridiron.paths import MODELS_DIR

    (MODELS_DIR / "train_diagnostics.json").write_text(json.dumps(summary, indent=2, default=str))

    return summary
