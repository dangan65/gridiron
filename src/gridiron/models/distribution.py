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
from gridiron.models import early_shrink as es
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
    early_shrink: dict[str, dict]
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
        # E4 (see early_shrink.py). Absent on artifacts trained before it existed, in
        # which case every projection is served unshrunk — identity, not an error.
        early_shrink = manifest.get("early_shrink", {})

        return cls(
            yards_boosters=yards_boosters,
            receptions_model=receptions_model,
            feature_names=feature_names,
            calibrators=calibrators,
            early_shrink=early_shrink,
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

    def _conditional_mean(self, X: np.ndarray, target: str, weeks: np.ndarray | None = None) -> np.ndarray:
        """``E[X | used]`` from the stage-two model, then E4's early-season shrinkage.

        Shared by both public mean methods so they cannot drift apart. The shrinkage is
        a no-op outside weeks 1-3 and for every target but rushing yards — see
        ``early_shrink.py`` for why widening it requires re-running both acceptance
        tests. ``P(X > t)`` does not route through here and is deliberately untouched.
        """
        if target == "receptions":
            raw = self.receptions_model.mean(X)
        else:
            grid = qm.predict_quantile_grid(self.yards_boosters[target], X)
            raw = qm.yards_mean(grid)
        if weeks is None or not es.is_eligible(target):
            return raw
        return es.apply(self.early_shrink.get(target), raw, weeks)

    def predict_mean(self, df: pl.DataFrame, target: str) -> np.ndarray:
        """``E[X] = P(active and used) x E[X | used]`` — the unconditional expectation,
        averaged over the worlds in which the player does not play.

        This is the right quantity for MAE comparisons against the naive baseline, and
        the wrong one to put in front of a reader asking "what will he do on Sunday?"
        — see ``predict_conditional_mean``. Not a pricing output either; the contract
        is ``P(X > t)``, not a point."""
        encoded, X = self._prep(df)
        p_active_used = encoded["p_active_used"].to_numpy()
        weeks = df["week"].to_numpy() if "week" in df.columns else None
        return p_active_used * self._conditional_mean(X, target, weeks)

    def predict_conditional_mean(self, df: pl.DataFrame, target: str) -> np.ndarray:
        """``E[X | he plays and is used]`` — what the player does *if he suits up*.

        This is the number a reader actually wants from a projections board, and
        displaying the unconditional one in its place is a measured defect, not a
        matter of taste. Over 2022-2026 walk-forward, among players who went on to
        play, the unconditional projection ran **+8.40 yards low on receiving and
        +7.79 on rushing**; conditioning removes almost exactly that much (rushing
        signed error +7.79 -> -0.09).

        It is deliberately *not* more accurate — MAE is essentially unchanged, because
        this corrects which question is answered rather than how well the model
        answers it. Expect the "actual cleared 90% of projection" rate to **fall**
        (receiving 64.6% -> 40.5%), because the bar rises. That is the projection
        becoming more right, not the model getting worse.

        ``P(X > t)`` stays unconditional and is untouched by this: "will he exceed 39.5
        yards" genuinely includes the world where he is inactive, and that is the
        property Phase 5 verified to within 6.2pp out-of-sample.
        """
        _, X = self._prep(df)
        weeks = df["week"].to_numpy() if "week" in df.columns else None
        return self._conditional_mean(X, target, weeks)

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
