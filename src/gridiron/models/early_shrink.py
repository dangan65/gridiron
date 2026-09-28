"""Early-season shrinkage of the conditional projection (experiment E4).

## What was measured

Regressing actual on predicted among players who played, on the conditional scale,
the fitted slope varies systematically by point in the season:

| target | weeks 1-3 | weeks 6+ |
|---|---|---|
| rushing_yards | **0.931** [0.885, 0.979] | 1.037 [1.011, 1.063] |
| receptions | 0.919 [0.869, 0.965] | 0.994 [0.972, 1.020] |
| receiving_yards | 0.999 [0.956, 1.038] | 1.036 [1.008, 1.058] |

A slope below 1 means the predictions are spread too widely — the model is
over-confident and the fix is to pull them toward the centre. **The direction reverses
later in the season**, so this must never be applied league-wide across all weeks: by
week 6 rushing is mildly *under*-confident and shrinking it would make things worse.

## Why only rushing yards

Only rushing cleared the pre-registered acceptance bar (Bonferroni-corrected 98.75% CI
excluding zero). Receptions had the worst slope of the three (0.919) and shrinkage still
did nothing for its MAE — an 8% slope error on a quantity averaging ~3 with integer
outcomes is a fraction of a reception, well inside the noise. Slope miscalibration and
MAE are not the same thing, and only the second one was the acceptance criterion.

## Evidence

- Walk-forward, slope fit only on seasons strictly before the one scored: **9/9 seasons
  improved**, MAE 18.358 -> 18.248 (0.6%), 98.75% CI [+0.0367, +0.1829].
- **Frozen-design holdout**: the design was re-derived using only seasons <= 2022 (where
  rushing showed slope 0.913 [0.849, 0.988] and receiving correctly did *not* qualify),
  then the frozen slope b=0.9128 was applied, never refit, to 2023-2026. Held: 4/4
  seasons, pooled +0.1176, 98.75% CI [+0.0103, +0.2240].

The second test is the one that matters. Walk-forward proves the *model* did not see the
future; only the holdout proves the *analyst* did not, and the design here was chosen
after looking at a diagnostic spanning every season. The held-out interval is much wider
and its lower bound sits near zero — that is the cost of researcher degrees of freedom
showing up honestly rather than being hidden.
"""

from __future__ import annotations

import numpy as np
import polars as pl

#: DISABLED 2026-09-28. Nothing is eligible; ``apply`` is an identity everywhere.
#:
#: E4 was fitted and validated on rows where ``actual > 0`` and applied at inference to
#: **every** RB/QB row in weeks 1-3. Those are not the same population, and the
#: difference is not academic:
#:
#: | population | n | MAE change | seasons improved |
#: |---|---|---|---|
#: | validated on (`actual > 0`) | 3,428 | **+0.101** | 10/10 |
#: | actually served (all RB/QB) | 6,326 | **-0.411** | **0/10** |
#:
#: Four times the magnitude, opposite sign. The cause is visible: 58% of served rows are
#: backups and committee backs with `touches < 3`, whose raw prediction already averages
#: 19.3 yards against 0.9 actual. Shrinking pulls that *toward* the 30.05 centre, making
#: an existing over-prediction worse.
#:
#: Both acceptance tests -- walk-forward and the frozen-design holdout -- evaluated the
#: fit population. Neither asked what population the code path actually touches. That is
#: the failure D-0047 was written to prevent, committed in the experiment whose write-up
#: invokes it.
#:
#: Re-enabling requires a third test: evaluate on the serve population, not the fit
#: population. See D-0049.
ELIGIBLE_TARGETS: tuple[str, ...] = ()
MAX_WEEK = 3

#: A fitted slope outside this range is rejected as implausible and falls back to
#: identity (no shrinkage). Nine seasons of fits landed in 0.859-0.944; anything far
#: outside that is a broken fit, not a discovery.
_SLOPE_BOUNDS = (0.70, 1.00)


def fit(pred: np.ndarray, actual: np.ndarray) -> dict | None:
    """Fit ``actual ~ a + b*pred`` and return the shrinkage parameters, or None when the
    sample is too thin or the slope implausible.

    Only rows where the player actually played belong here: the quantity being corrected
    is ``E[X | he plays]``, so its calibration is measured on those who did.
    """
    m = ~(np.isnan(pred) | np.isnan(actual))
    pred, actual = pred[m], actual[m]
    if len(pred) < 300:
        return None
    b, _ = np.polyfit(pred, actual, 1)
    if not (_SLOPE_BOUNDS[0] <= b <= _SLOPE_BOUNDS[1]):
        return None
    return {"slope": float(b), "centre": float(pred.mean()), "n": int(len(pred))}


def apply(params: dict | None, pred: np.ndarray, weeks: np.ndarray) -> np.ndarray:
    """Pull predictions toward the centre, for eligible weeks only.

    Rows outside weeks 1..MAX_WEEK are returned untouched — the slope reverses later in
    the season, so applying this everywhere would actively degrade the bulk of the year.
    """
    if params is None:
        return pred
    out = pred.copy()
    eligible = np.asarray(weeks) <= MAX_WEEK
    if not eligible.any():
        return out
    b, mu = params["slope"], params["centre"]
    out[eligible] = mu + b * (pred[eligible] - mu)
    return out


def is_eligible(target: str) -> bool:
    return target in ELIGIBLE_TARGETS


def fit_all(df: pl.DataFrame, conditional_preds: dict[str, np.ndarray]) -> dict[str, dict]:
    """Fit shrinkage for every eligible target from a scored frame.

    ``df`` must carry ``week`` and the raw target columns. Only weeks 1..MAX_WEEK and
    rows with a positive actual (i.e. the player played) contribute.
    """
    weeks = df["week"].to_numpy()
    out: dict[str, dict] = {}
    for target in ELIGIBLE_TARGETS:
        if target not in conditional_preds or target not in df.columns:
            continue
        actual = df[target].to_numpy().astype(float)
        m = (weeks <= MAX_WEEK) & (actual > 0)
        params = fit(conditional_preds[target][m], actual[m])
        if params is not None:
            out[target] = params
    return out
