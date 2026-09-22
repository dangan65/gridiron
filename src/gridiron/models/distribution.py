"""The public deliverable: ``P(X > t)`` for arbitrary ``t``, composed from stage one
(consumed) and stage two (fit in this package), plus artifact save/load so inference
is callable from the CLI without retraining.

    P(X > t)  =  P(active and used)  x  P(X > t | used)

``Predictor`` is the single object the CLI and any future Phase 6/7 caller needs: load
once from ``models/``, then ``predict_over(df, target, threshold)`` for a batch of
player-weeks (a ``features``-shaped Polars frame) or ``predict_over_row`` for one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from gridiron.models import calibrate as calib
from gridiron.models import dataset as ds
from gridiron.models import explain as explain_mod
from gridiron.models import quantile as qm
from gridiron.models import stage1
from gridiron.models.receptions import NBReceptionsModel
from gridiron.paths import MODELS_DIR

YARDS_TARGETS = ("rushing_yards", "receiving_yards")
ALL_TARGETS = ("rushing_yards", "receiving_yards", "receptions")

MANIFEST_PATH = MODELS_DIR / "manifest.json"


def _quantile_booster_path(target: str, q: float) -> Path:
    return MODELS_DIR / f"{target}_q{q:.2f}.txt"


def _receptions_booster_path() -> Path:
    return MODELS_DIR / "receptions_booster.txt"


def save_artifacts(
    yards_models: dict[str, dict[float, "lgb.Booster"]],
    receptions_model: NBReceptionsModel,
    feature_names: list[str],
    calibrators: dict[str, dict[str, dict]],
    extra_manifest: dict,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for target, q_models in yards_models.items():
        for q, booster in q_models.items():
            booster.save_model(str(_quantile_booster_path(target, q)))
    receptions_model.booster.save_model(str(_receptions_booster_path()))

    manifest = {
        "feature_names": feature_names,
        "quantile_grid": list(qm.QUANTILE_GRID),
        "receptions_alpha": receptions_model.alpha,
        "yards_targets": list(YARDS_TARGETS),
        # position-aware post-hoc calibration of the COMPOSED P(X>t) — see
        # models/calibrate.py. {target: {position_group: calibrator_dict}}.
        "calibrators": calibrators,
        **extra_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=str))


@dataclass
class Predictor:
    yards_boosters: dict[str, dict[float, "lgb.Booster"]]
    receptions_model: NBReceptionsModel
    feature_names: list[str]
    calibrators: dict[str, dict[str, dict]]
    manifest: dict

    @classmethod
    def load(cls) -> "Predictor":
        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(
                f"no trained artifacts at {MODELS_DIR} — run 'gridiron train' first (Phase 4)."
            )
        manifest = json.loads(MANIFEST_PATH.read_text())
        feature_names = manifest["feature_names"]
        grid = manifest["quantile_grid"]

        yards_boosters: dict[str, dict[float, lgb.Booster]] = {}
        for target in YARDS_TARGETS:
            yards_boosters[target] = {
                q: lgb.Booster(model_file=str(_quantile_booster_path(target, q))) for q in grid
            }

        rec_booster = lgb.Booster(model_file=str(_receptions_booster_path()))
        receptions_model = NBReceptionsModel(booster=rec_booster, alpha=manifest["receptions_alpha"])

        # Older artifacts (pre-calibration) won't have this key — fall back to
        # identity everywhere rather than failing to load.
        calibrators = manifest.get("calibrators", {})

        return cls(
            yards_boosters=yards_boosters,
            receptions_model=receptions_model,
            feature_names=feature_names,
            calibrators=calibrators,
            manifest=manifest,
        )

    def _prep(self, df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
        encoded, _ = ds.encode_features(df)
        encoded = stage1.compute_active_used_prob(encoded)
        X = encoded.select(self.feature_names).to_numpy().astype(float)
        return encoded, X

    def predict_over(self, df: pl.DataFrame, target: str, threshold: float) -> np.ndarray:
        """Vectorized, **calibrated** ``P(target > threshold)`` for every row of
        ``df`` (a ``features``-table-shaped Polars frame — must carry every stage-two
        feature column plus ``p_active``/``p_used_given_active``/``position``).

        The raw composed probability (``P(active and used) x P(X > t | used)``) is run
        through a position-group-specific, walk-forward-fit calibrator (see
        ``calibrate.py`` — Phase 5 found the raw composed probability miscalibrated by
        11-20pp for TE and QB). The calibrator is a monotone non-decreasing map, so
        this stays monotone non-increasing in ``threshold`` by construction; pinned by
        ``tests/test_calibrate.py`` and ``tests/test_models.py``."""
        if target not in ALL_TARGETS:
            raise ValueError(f"unknown target {target!r} — must be one of {ALL_TARGETS}")
        encoded, X = self._prep(df)
        p_active_used = encoded["p_active_used"].to_numpy()

        if target == "receptions":
            surv = self.receptions_model.survival(X, threshold)
        else:
            grid = qm.predict_quantile_grid(self.yards_boosters[target], X)
            surv = qm.yards_survival(grid, threshold)

        p_over_raw = p_active_used * surv
        return self._apply_calibration(encoded, target, p_over_raw)

    def _apply_calibration(self, encoded: pl.DataFrame, target: str, p_over_raw: np.ndarray) -> np.ndarray:
        target_calibrators = self.calibrators.get(target, {})
        if not target_calibrators:
            return p_over_raw
        positions = encoded["position"].to_numpy()
        pos_groups = np.array([calib.position_group_for(target, p) for p in positions])
        out = p_over_raw.copy()
        for group in np.unique(pos_groups):
            mask = pos_groups == group
            cal_dict = target_calibrators.get(group, calib.IDENTITY_CALIBRATOR)
            out[mask] = calib.apply_calibrator(cal_dict, p_over_raw[mask])
        return out

    def predict_mean(self, df: pl.DataFrame, target: str) -> np.ndarray:
        """E[X] = P(active and used) x E[X | used] — used for point-estimate (MAE)
        comparisons against the naive baseline, not for pricing (the contract is
        P(X > t), not a point)."""
        encoded, X = self._prep(df)
        p_active_used = encoded["p_active_used"].to_numpy()
        if target == "receptions":
            cond_mean = self.receptions_model.mean(X)
        else:
            grid = qm.predict_quantile_grid(self.yards_boosters[target], X)
            cond_mean = qm.yards_mean(grid)
        return p_active_used * cond_mean

    def explain_row(self, df_row: pl.DataFrame, target: str) -> list[dict]:
        """Per-feature SHAP attribution for one player-week, from the stage-two
        conditional model (the median quantile booster for yards targets, the Poisson
        mean booster for receptions) — the "legible reason" behind the conditional
        shape. Stage one's own two probabilities are reported alongside, not through
        SHAP (they are not features of this booster)."""
        _, X = self._prep(df_row)
        if target == "receptions":
            booster = self.receptions_model.booster
        else:
            booster = self.yards_boosters[target][0.5]
        return explain_mod.explain_row(booster, X[0], self.feature_names)
