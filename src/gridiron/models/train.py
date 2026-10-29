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
from gridiron.models import calibrate as calib
from gridiron.models import compose
from gridiron.models import dataset as ds
from gridiron.models import early_shrink as es
from gridiron.paths import OOS_PREDICTIONS_PATH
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
    # 34.5 added per Phase 5's D-0032 finding (QB rushing gaps reported at both
    # 19.5 and 34.5) — the calibration pool and reporting must cover the exact
    # thresholds the finding was measured at, not just a nearby one.
    "rushing_yards": (19.5, 34.5, 39.5, 59.5, 79.5),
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
        surv_by_t = {t: model.survival(X_test, t) for t in calib.CALIBRATION_THRESHOLDS[target]}
        diagnostics = {"alpha": model.alpha, **model.measured_vs_fitted_ratio(X_train)}
    else:
        models = qm.fit_quantile_models(X_train, y_train, feature_names)
        grid = qm.predict_quantile_grid(models, X_test)
        cond_mean = qm.yards_mean(grid)
        surv_by_t = {t: qm.yards_survival(grid, t) for t in calib.CALIBRATION_THRESHOLDS[target]}
        diagnostics = {}

    return {"cond_mean": cond_mean, "surv_by_t": surv_by_t, "diagnostics": diagnostics}


def run_walk_forward(con: duckdb.DuckDBPyConnection, full_df: pl.DataFrame, feature_names: list[str]) -> dict:
    """Walk-forward evaluation **plus** walk-forward-fit position-group calibration of
    the composed ``P(X > t)``. The calibrator for a given scored season is fit only on
    the pool of raw (predicted, realized) pairs accumulated from strictly earlier
    scored seasons — the same discipline as the stage-two models themselves, applied
    one level up. Both raw and calibrated reliability are reported (D-0033/D-0034); the
    calibrated curve is the one that matters going forward, the raw curve is what
    justified building this at all."""
    seasons = sorted(full_df["season"].unique().to_list())
    per_season_metrics: dict[int, dict] = {}
    pooled_diagnostics: dict[str, list[dict]] = {"receptions": []}
    calibrator_selection_history: dict[str, dict[str, list[dict]]] = {
        t: {g: [] for g in calib.calibration_groups_for(t)} for t in dist.ALL_TARGETS
    }
    # running pool of prior-scored-seasons' (p_over_raw, label_over) pairs, keyed
    # (target, position_group) — this is what each season's calibrator is fit on.
    pool: dict[str, dict[str, list[tuple[float, int]]]] = {
        t: {g: [] for g in calib.calibration_groups_for(t)} for t in dist.ALL_TARGETS
    }
    # every scored row, kept for the final pooled raw-vs-calibrated reliability report
    all_spot_rows: dict[str, list[dict]] = {t: [] for t in dist.ALL_TARGETS}
    # out-of-sample CONDITIONAL predictions, kept so E4's early-season shrinkage can be
    # fit on predictions the model never trained on (early_shrink.py). One frame per
    # scored season per eligible target.
    oos_conditional: list[pl.DataFrame] = []

    full_df = stage1.compute_active_used_prob(full_df)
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

        # P(X > t | active, not used), fit on this fold's training seasons only.
        notused_table = compose.fit_notused_table(train_df)
        p_active = test_df["p_active"].to_numpy()
        p_used = test_df["p_used_given_active"].to_numpy()
        test_positions = test_df["position"].to_numpy()

        season_metrics = {}
        # This season's own new (raw_p, label) pairs, per (target, position_group) —
        # buffered separately and merged into `pool` only after the ENTIRE season has
        # been scored (every target, every threshold). Merging mid-season would let a
        # later threshold's calibrator train on this same season's own earlier-
        # threshold rows, which is exactly the leakage this design exists to avoid —
        # "a calibrator fitted on the season it scores is leakage" applies to any part
        # of that season, not just literally the same threshold.
        season_new_pool_entries: dict[str, dict[str, list[tuple[float, int]]]] = {
            t: {g: [] for g in calib.calibration_groups_for(t)} for t in dist.ALL_TARGETS
        }

        for target in dist.ALL_TARGETS:
            result = _fit_target_walk_forward(train_used, test_df, target, feature_names)
            notused_mean = compose.notused_mean(notused_table, target, test_positions)
            pred_mean = compose.compose_mean(p_active, p_used, result["cond_mean"], notused_mean)
            active_pred = p_used * result["cond_mean"] + (1.0 - p_used) * notused_mean
            actual = test_df[target].to_numpy()
            # Collected for every target, not just the shrinkage-eligible one: the
            # per-player track record on the weekly board needs genuinely
            # out-of-sample predictions, and grading the model on weeks it trained on
            # would be self-marking.
            # Unplayed games never reach this point: `load_modeling_frame` keeps
            # completed games only, so every stored `actual` is a real outcome.
            oos_conditional.append(
                pl.DataFrame({
                    "season": test_df["season"].to_numpy(),
                    "week": test_df["week"].to_numpy(),
                    "player_id": test_df["player_id"].to_numpy(),
                    "target": [target] * test_df.height,
                    "cond_pred": result["cond_mean"],
                    "active_pred": active_pred,
                    "actual": actual.astype(float),
                })
            )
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

            positions = test_df["position"].to_numpy()
            pos_groups = np.array([calib.position_group_for(target, p) for p in positions])

            # One calibrator per (target, position_group) for this whole season, fit
            # ONCE on the pool as it stood at the start of the season (strictly prior
            # seasons only) and reused across every threshold — the calibrator maps
            # "raw predicted probability" to "calibrated probability" independent of
            # which threshold produced that raw value, so refitting per-threshold
            # would be both wasteful and a false degree of freedom.
            season_calibrators: dict[str, dict] = {}
            for group in calib.calibration_groups_for(target):
                group_pool = pool[target][group]
                if len(group_pool) >= 300:
                    pool_arr = np.array(group_pool)
                    calibrator, diag = calib.select_and_fit(pool_arr[:, 0], pool_arr[:, 1])
                    diag["season_scored"] = test_season
                    diag["n_pool_at_fit_time"] = len(group_pool)
                    calibrator_selection_history[target][group].append(diag)
                else:
                    calibrator = dict(calib.IDENTITY_CALIBRATOR)
                season_calibrators[group] = calibrator

            # Every threshold of the shared grid feeds the pool (the same grid the gate
            # uses, so production and gate calibrators are fit the same way — H3); only
            # the spot thresholds are kept for the diagnostics reliability table.
            for t, surv in result["surv_by_t"].items():
                p_over_raw = compose.compose_over(
                    p_active, p_used, surv, compose.notused_survival(notused_table, target, test_positions, t)
                )
                label_over = (actual > t).astype(int)
                if t not in _SPOT_THRESHOLDS[target]:
                    for row_p_raw, row_label, row_pg in zip(p_over_raw, label_over, pos_groups, strict=True):
                        season_new_pool_entries[target][row_pg].append((row_p_raw, row_label))
                    continue

                p_over_calibrated = np.empty_like(p_over_raw)
                for group in calib.calibration_groups_for(target):
                    mask = pos_groups == group
                    if not mask.any():
                        continue
                    p_over_calibrated[mask] = calib.apply_calibrator(season_calibrators[group], p_over_raw[mask])

                for row_p_raw, row_p_cal, row_label, row_pg in zip(
                    p_over_raw, p_over_calibrated, label_over, pos_groups, strict=True
                ):
                    all_spot_rows[target].append(
                        {
                            "threshold": t,
                            "p_over_raw": float(row_p_raw),
                            "p_over_calibrated": float(row_p_cal),
                            "label_over": int(row_label),
                            "position_group": row_pg,
                        }
                    )
                    season_new_pool_entries[target][row_pg].append((row_p_raw, row_label))

        # Merge this season's raw rows into the pool now — available to the NEXT
        # scored season's calibrator, never to this one's.
        for target in dist.ALL_TARGETS:
            for group, entries in season_new_pool_entries[target].items():
                pool[target][group].extend(entries)

        per_season_metrics[test_season] = season_metrics

    reliability = _reliability_from_spot_rows(all_spot_rows)
    return {
        "per_season_metrics": per_season_metrics,
        "reliability": reliability,
        "receptions_dispersion_by_season": pooled_diagnostics["receptions"],
        "calibrator_selection_history": calibrator_selection_history,
        "_pooled_calibration_pool": pool,  # consumed by run_training to fit the production calibrators
        # consumed by run_training to fit E4's early-season shrinkage on out-of-sample
        # conditional predictions rather than in-sample fits
        "_oos_conditional": (
            pl.concat(oos_conditional, how="vertical_relaxed") if oos_conditional else None
        ),
    }


def _reliability_from_spot_rows(all_spot_rows: dict[str, list[dict]]) -> dict:
    """Per D-0019: never a pooled scalar/curve as calibration evidence — split by
    position group. Reports raw AND calibrated side by side per (target,
    position_group, threshold, decile), bucketed on the RAW predicted probability
    (deciles must be defined on a fixed axis so raw and calibrated rows land in the
    same bins and are directly comparable row for row)."""
    out: dict[str, list[dict]] = {}
    for target, rows in all_spot_rows.items():
        if not rows:
            continue
        df = pl.DataFrame(rows)
        target_rows = []
        for (threshold, pos_group), tdf in df.group_by(["threshold", "position_group"]):
            tdf = tdf.with_columns((pl.col("p_over_raw") * 10).floor().clip(0, 9).cast(pl.Int32).alias("decile"))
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
                        "predicted_mean_raw": float(g["p_over_raw"].mean()),
                        "predicted_mean_calibrated": float(g["p_over_calibrated"].mean()),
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


def fit_production_calibrators(pool: dict[str, dict[str, list[tuple[float, int]]]]) -> tuple[dict, dict]:
    """The calibrator actually served at inference time: one per (target,
    position_group), fit on **all** pooled walk-forward out-of-sample pairs (every
    scored season, 2017-2025) — legitimate for production use because a genuinely
    future week is, by construction, after every season in this pool; there is no
    "season this was fit on" to leak from. Selection still uses the chronological
    tail-slice / per-bin-MAE discipline inside ``calibrate.select_and_fit``."""
    calibrators: dict[str, dict[str, dict]] = {}
    diagnostics: dict[str, dict[str, dict]] = {}
    for target, groups in pool.items():
        calibrators[target] = {}
        diagnostics[target] = {}
        for group, pairs in groups.items():
            if len(pairs) < 300:
                calibrators[target][group] = dict(calib.IDENTITY_CALIBRATOR)
                diagnostics[target][group] = {"selected": "identity", "reason": "pool below min_n", "n_pool": len(pairs)}
                continue
            arr = np.array(pairs)
            cal_fit, diag = calib.select_and_fit(arr[:, 0], arr[:, 1])
            calibrators[target][group] = cal_fit
            diagnostics[target][group] = diag
    return calibrators, diagnostics


def _latest_completed_week(df: pl.DataFrame) -> list[int]:
    s, w = df.select(pl.col("season").max()).item(), None
    w = df.filter(pl.col("season") == s)["week"].max()
    return [int(s), int(w)]


def _provenance() -> dict:
    """What produced these artifacts, so ``models/`` can be tied back to its inputs
    (AUDIT.md D8/D19): commit, time, library versions, and a hash of every derived
    parquet the models were fit from."""
    import datetime as _dt
    import hashlib
    import importlib.metadata as md
    import subprocess

    from gridiron.paths import FEATURES_DIR, PROJECT_ROOT, SIGNALS_DIR

    def _git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except Exception:  # noqa: BLE001 — provenance is best-effort, never fatal
            return None

    data_hashes = {}
    for d in (FEATURES_DIR, SIGNALS_DIR):
        for f in sorted(d.glob("*.parquet")):
            data_hashes[f"{d.name}/{f.name}"] = hashlib.blake2b(f.read_bytes(), digest_size=12).hexdigest()
    versions = {}
    for pkg in ("lightgbm", "polars", "duckdb", "numpy", "scipy", "scikit-learn", "nflreadpy"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    return {
        "created_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src")),
        "library_versions": versions,
        "data_hashes": data_hashes,
    }


def run_training(con: duckdb.DuckDBPyConnection) -> dict:
    lo, hi = ds.full_history_range(con)

    full_df = ds.load_modeling_frame(con, lo, hi).sort(["season", "week", "player_id"])  # chronological: B14
    full_df, feature_names = ds.encode_features(full_df)

    measured_dispersion = rc.measured_dispersion(
        full_df.filter(pl.col("label_used"))["receptions"].to_numpy()
    )
    measured_dispersion_targets3 = rc.measured_dispersion(
        full_df.filter(pl.col("targets") >= 3)["receptions"].to_numpy()
    )

    wf = run_walk_forward(con, full_df, feature_names)
    calibration_pool = wf.pop("_pooled_calibration_pool")
    production_calibrators, production_calibrator_diagnostics = fit_production_calibrators(calibration_pool)

    logger.info("fitting production models on full history (%d seasons)", hi - lo + 1)
    full_df_with_stage1 = stage1.compute_active_used_prob(full_df)
    for target in dist.ALL_TARGETS:
        full_df_with_stage1 = bl.add_baseline_predictions(full_df_with_stage1, target)
    yards_models, receptions_model = fit_production_models(full_df_with_stage1, feature_names)
    shap_importances = compute_shap_importances(yards_models, receptions_model, full_df_with_stage1, feature_names)

    # E4: early-season shrinkage of the CONDITIONAL projection, fit on the walk-forward
    # OUT-OF-SAMPLE predictions — never in-sample fits — so the slope reflects how the
    # model behaves on data it did not train on. Same discipline the calibrators use one
    # level up. Only rushing yards is eligible, only weeks 1-3; early_shrink.py records
    # the two acceptance tests that narrowed it to that cell.
    early_shrink_params: dict[str, dict] = {}
    oos = wf.get("_oos_conditional")
    if oos is not None and oos.height:
        for target in es.ELIGIBLE_TARGETS:
            sub = oos.filter(pl.col("target") == target)
            if not sub.height:
                continue
            params = es.fit_all(
                sub.rename({"actual": target}), {target: sub["cond_pred"].to_numpy()}
            )
            early_shrink_params.update(params)
    for target, params in early_shrink_params.items():
        logger.info(
            "early-season shrinkage fitted for %s: slope=%.4f centre=%.2f (n=%d)",
            target, params["slope"], params["centre"], params["n"],
        )
    if not early_shrink_params:
        logger.info("early-season shrinkage: nothing qualified — serving unshrunk")

    dist.save_artifacts(
        yards_models,
        receptions_model,
        feature_names,
        production_calibrators,
        extra_manifest={
            # Completed games only (dataset.load_modeling_frame), every season in the
            # warehouse — including the current season's finished weeks.
            "trained_seasons": [lo, hi],
            "trained_through": _latest_completed_week(full_df),
            "usage_threshold": ds.USAGE_THRESHOLD,
            "early_shrink": early_shrink_params,
            "notused": compose.fit_notused_table(full_df),
            "provenance": _provenance(),
        },
    )

    # Persist the out-of-sample predictions so the weekly board can show a per-player
    # track record without re-running the walk-forward. These are what the model said
    # BEFORE each game, from a fit that never saw that season.
    oos = wf.get("_oos_conditional")
    if oos is not None and oos.height:
        OOS_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        oos.write_parquet(OOS_PREDICTIONS_PATH)
        logger.info("wrote %d out-of-sample predictions to %s", oos.height, OOS_PREDICTIONS_PATH)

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
        "production_calibrators": production_calibrators,
        "production_calibrator_diagnostics": production_calibrator_diagnostics,
    }

    # Not part of the served artifact (manifest.json is), but a diagnostics dump for
    # Phase 5's benefit — the walk-forward MAE/reliability numbers this phase produced
    # as a sanity check, not a substitute for Phase 5's own adversarial gate.
    import json

    from gridiron.paths import MODELS_DIR

    (MODELS_DIR / "train_diagnostics.json").write_text(json.dumps(summary, indent=2, default=str))

    return summary
