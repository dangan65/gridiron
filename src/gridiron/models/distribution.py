"""The public deliverable: ``P(X > t)`` for arbitrary ``t``, composed from stage one
(consumed) and stage two (fit in this package), plus artifact save/load so inference
is callable from the CLI without retraining.

    P(X > t)  =  p_active x [ p_used x P(X > t | used) + (1 - p_used) x P(X > t | active, not used) ]

(composed in ``models/compose.py``, the one implementation shared with training and the
gate). Slices ruled unpriceable (``UNPRICED``) return NaN rather than a number.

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
from gridiron.models import compose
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

#: ``(target, position, below)``: ``P(target > t)`` is not served for ``position`` when
#: ``t < below``. D-0036: TE receptions below 2.5 stayed 12-14pp under-predicted after
#: calibration and was ruled excluded "in code, not by documentation" — but until
#: 2026-10-15 no code did it and the board printed it (AUDIT.md H2). Stays until a
#: re-run gate shows the slice calibrated and a decision lifts it.
UNPRICED: tuple[tuple[str, str, float], ...] = (("receptions", "TE", 2.5),)


def unpriced_mask(target: str, positions: np.ndarray, threshold: float) -> np.ndarray:
    positions = np.asarray(positions)
    mask = np.zeros(positions.shape, dtype=bool)
    for tgt, pos, below in UNPRICED:
        if tgt == target and threshold < below:
            mask |= positions == pos
    return mask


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


class ArtifactMismatchError(RuntimeError):
    """The trained artifacts expect features the current code no longer builds."""


@dataclass
class Predictor:
    yards_boosters: dict[str, dict[float, "lgb.Booster"]]
    receptions_model: NBReceptionsModel
    feature_names: list[str]
    calibrators: dict[str, dict[str, dict]]
    early_shrink: dict[str, dict]
    notused: dict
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
        # P(X > t | active, not used) per position (compose.py). Absent on artifacts
        # trained before D-0053, in which case the term is 0 — the old composition.
        notused = manifest.get("notused", {})

        return cls(
            yards_boosters=yards_boosters,
            receptions_model=receptions_model,
            feature_names=feature_names,
            calibrators=calibrators,
            early_shrink=early_shrink,
            notused=notused,
            manifest=manifest,
        )

    def _prep(self, df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
        encoded, current = ds.encode_features(df)
        missing = [f for f in self.feature_names if f not in encoded.columns]
        if missing:
            raise ArtifactMismatchError(
                f"models/ was trained on a different feature set than this code builds "
                f"(missing now: {missing[:5]}{'...' if len(missing) > 5 else ''}). "
                f"Run `gridiron train` to retrain on the current features."
            )
        encoded = stage1.compute_active_used_prob(encoded)
        X = encoded.select(self.feature_names).to_numpy().astype(float)
        return encoded, X

    def predict_over(self, df: pl.DataFrame, target: str, threshold: float) -> np.ndarray:
        """Vectorized, **calibrated** ``P(target > threshold)`` for every row of
        ``df`` (a ``features``-table-shaped Polars frame — must carry every stage-two
        feature column plus ``p_active``/``p_used_given_active``/``position``).

        The raw composed probability (``compose.compose_over``) is run through a
        position-group-specific, walk-forward-fit calibrator (see ``calibrate.py``).
        The calibrator is a monotone non-decreasing map, so this stays monotone
        non-increasing in ``threshold`` by construction; pinned by
        ``tests/test_calibrate.py`` and ``tests/test_models.py``.

        Rows in an ``UNPRICED`` slice come back as NaN — never a number."""
        encoded, raw = self.raw_over(df, target, threshold)
        out = self._apply_calibration(encoded, target, raw)
        out[unpriced_mask(target, encoded["position"].to_numpy(), threshold)] = np.nan
        return out

    def raw_over(self, df: pl.DataFrame, target: str, threshold: float) -> tuple[pl.DataFrame, np.ndarray]:
        """Uncalibrated composed ``P(X > t)`` and the encoded frame it came from."""
        if target not in ALL_TARGETS:
            raise ValueError(f"unknown target {target!r} — must be one of {ALL_TARGETS}")
        encoded, X = self._prep(df)
        if target == "receptions":
            surv = self.receptions_model.survival(X, threshold)
        else:
            grid = qm.predict_quantile_grid(self.yards_boosters[target], X)
            surv = qm.yards_survival(grid, threshold)
        return encoded, compose.composed_over_for_frame(encoded, target, threshold, surv, self.notused)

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
        """Unconditional ``E[X]``, averaged over the worlds in which the player does not
        play. The right quantity for MAE against the naive baseline; the wrong one to
        put in front of a reader asking what he will do on Sunday (see
        ``predict_active_mean``). Not a pricing output; the contract is ``P(X > t)``."""
        encoded, X = self._prep(df)
        weeks = df["week"].to_numpy() if "week" in df.columns else None
        return compose.compose_mean(
            encoded["p_active"].to_numpy(),
            encoded["p_used_given_active"].to_numpy(),
            self._conditional_mean(X, target, weeks),
            compose.notused_mean(self.notused, target, encoded["position"].to_numpy()),
        )

    def predict_active_mean(self, df: pl.DataFrame, target: str) -> np.ndarray:
        """``E[X | he suits up]`` = ``p_used x E[X | used] + (1 - p_used) x E[X | active,
        not used]`` — the board's "If he plays" number.

        Until 2026-10-15 the board showed ``E[X | used]`` (3+ touches) under that label,
        which overstates a part-time player's suits-up number by up to ~27 yards in the
        top 25 (AUDIT.md F5)."""
        encoded, X = self._prep(df)
        weeks = df["week"].to_numpy() if "week" in df.columns else None
        p_used = encoded["p_used_given_active"].to_numpy()
        return p_used * self._conditional_mean(X, target, weeks) + (1.0 - p_used) * compose.notused_mean(
            self.notused, target, encoded["position"].to_numpy()
        )

    def predict_conditional_mean(self, df: pl.DataFrame, target: str) -> np.ndarray:
        """``E[X | used]`` — conditional on 3+ touches, the stage-two population. Kept for
        diagnostics; reader-facing surfaces use ``predict_active_mean``."""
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
