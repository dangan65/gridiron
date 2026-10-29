"""Position-aware post-hoc calibration of the **composed** survival
``P(X > t) = P(active and used) x P(X > t | used)``.

Phase 5 found this materially miscalibrated for TE (receiving targets) and QB
(rushing), by 11-20 percentage points across the mid-range — hidden by a pooled view
that averaged a well-calibrated RB against a badly-off TE. Each factor is individually
defensible; the *product* is what gets priced, so the product is what gets calibrated
— not `p_active`, not `p_used_given_active`, not the stage-two conditional survival
individually.

## Why one scalar map per (target, position_group) generalizes to every threshold

A per-threshold classifier calibrator (fit separately at t=19.5, t=39.5, ...) would not
answer an arbitrary posted line, and re-introduces the "three quantiles" problem this
project exists to avoid. Instead: pool ``(raw predicted P(X > t), realized X > t)``
pairs across *many* rows and *several* representative thresholds per position group,
and fit a single **monotone non-decreasing** map ``g: [0,1] -> [0,1]`` from raw
probability to calibrated probability (exactly Platt/isotonic calibration, generalized
from "predicted probability of a binary classifier" to "predicted probability of an
arbitrary-threshold survival function" — the pairs are constructed identically either
way).

**Why this preserves monotonicity in `t` automatically.** The raw composed survival
``S(t)`` is already monotone non-increasing in `t` by construction
(``quantile.yards_survival`` / ``NBReceptionsModel.survival``, both tested). If `g` is
monotone non-decreasing, then ``g(S(t))`` is monotone non-increasing in `t` too — a
non-increasing function composed with a non-decreasing one stays non-increasing. So
calibration is applied as a single scalar transform of whatever raw probability comes
out for any `t`, not as t-specific patches, and the monotonicity guardrail is a
property of the construction, not something enforced after the fact by clipping.
Verified explicitly in ``tests/test_calibrate.py`` and ``tests/test_models.py`` across
a dense `t` grid — see "pin monotonicity" tests.

## Position groups

Only the groups Phase 5 asked for get a real calibrator; everything else is priced
uncalibrated (``identity``) — this project prices what was shown to be broken, not
groups with no evidence either way:

- ``receiving_yards`` / ``receptions``: ``TE``, ``WR``, ``RB``. QB (and anything else)
  is ``identity``.
- ``rushing_yards``: ``QB``, ``RB``. WR/TE (jet sweeps, negligible volume) are
  ``identity``.

## Method selection — per-bin MAE averaged over chronological folds, not a pooled scalar (D-0019)

For each (target, position_group), the candidate pool is split into chronological
expanding-window folds (fold *i* trains on every fold before it, validates on fold
*i* — the pool itself is already built from seasons strictly before the one being
scored, so every fold is a validation split within already-safe historical data, never
a peek at the scored season). Isotonic, Platt, and identity are each scored on every
fold by **per-bin mean absolute calibration error** (mean of |predicted - actual|
across probability deciles with n >= 30, matching Phase 2's D-0019 metric — never a
pooled Brier/log-loss scalar), and the **average across folds** decides the winner,
which is then refit on the full pool. A single train/validation split was tried first
and rejected: it put `identity` marginally ahead of `isotonic` for TE receiving yards
purely from tail-slice noise, even though the full season-by-season walk-forward
evaluation clearly showed calibration helping that group. Identity is always a
candidate: a calibrator that scores worse than "do nothing" is never selected over
doing nothing.

Platt is disqualified as a candidate whenever its fitted slope is negative — a
negative-slope Platt map is monotone *decreasing*, which would invert the
monotone-in-`t` guarantee above. Isotonic regression is fit with ``increasing=True``,
so it can never do this by construction.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

RECEIVING_TARGETS = ("receiving_yards", "receptions")
RUSHING_TARGETS = ("rushing_yards",)

RECEIVING_POSITION_GROUPS = ("TE", "WR", "RB")
RUSHING_POSITION_GROUPS = ("QB", "RB")

OTHER = "OTHER"  # identity-calibrated — not a group Phase 5 found evidence on

#: The thresholds every calibration pool is built from — training's production
#: calibrators (``train.py``) and the gate's walk-forward calibrators
#: (``backtest/calibration.py``) alike. They used to differ (4-5 spot thresholds vs this
#: dense grid), so the gate validated a calibrator production never served: for
#: ``receiving_yards/RB`` the gate fit isotonic while production served identity
#: (AUDIT.md H3). Step 5 for yards (19.5-99.5), step 1 for receptions (1.5-7.5).
CALIBRATION_THRESHOLDS: dict[str, tuple[float, ...]] = {
    "rushing_yards": tuple(t + 0.5 for t in range(19, 100, 5)),
    "receiving_yards": tuple(t + 0.5 for t in range(19, 100, 5)),
    "receptions": (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5),
}

#: A calibrator may move a probability but may not manufacture certainty the raw model
#: did not claim: its output is kept within [min(raw, EPS), max(raw, 1 - EPS)]. Every
#: fitted isotonic map used to reach exactly 1.0 (e.g. QB rushing for raw >= 0.747),
#: serving P(under) = 0 (AUDIT.md B7). A raw 0 (a player ruled out) stays 0.
CERTAINTY_EPS = 0.01


def position_group_for(target: str, position: str) -> str:
    """The calibration group for a (target, position) pair. Anything outside the
    groups Phase 5 flagged is ``OTHER`` and gets identity calibration."""
    if target in RECEIVING_TARGETS:
        return position if position in RECEIVING_POSITION_GROUPS else OTHER
    if target in RUSHING_TARGETS:
        return position if position in RUSHING_POSITION_GROUPS else OTHER
    raise ValueError(f"unknown target {target!r}")


def calibration_groups_for(target: str) -> tuple[str, ...]:
    """Every group (real + OTHER) this target's rows can fall into — used to make sure
    every row always gets *some* calibrator (identity if nothing else)."""
    if target in RECEIVING_TARGETS:
        return (*RECEIVING_POSITION_GROUPS, OTHER)
    if target in RUSHING_TARGETS:
        return (*RUSHING_POSITION_GROUPS, OTHER)
    raise ValueError(f"unknown target {target!r}")


IDENTITY_CALIBRATOR: dict = {"method": "identity"}


def per_bin_mae(p: np.ndarray, label: np.ndarray, n_bins: int = 10, min_n: int = 30) -> float:
    """Mean absolute calibration error across probability bins with n >= min_n —
    D-0019's metric. NaN (not 0) if no bin qualifies, so an empty/thin pool is never
    silently scored as "perfect"."""
    if len(p) == 0:
        return float("nan")
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    errs = []
    for b in range(n_bins):
        mask = bins == b
        n = int(mask.sum())
        if n < min_n:
            continue
        errs.append(abs(float(p[mask].mean()) - float(label[mask].mean())))
    return float(np.mean(errs)) if errs else float("nan")


def fit_isotonic(p: np.ndarray, label: np.ndarray) -> dict:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(p, label)
    return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def fit_platt(p: np.ndarray, label: np.ndarray) -> dict:
    lr = LogisticRegression()
    lr.fit(p.reshape(-1, 1), label)
    return {"method": "platt", "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def apply_calibrator(cal: dict, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    method = cal["method"]
    if method == "identity":
        return p
    if method == "isotonic":
        out = np.interp(p, cal["x"], cal["y"])
    elif method == "platt":
        out = 1.0 / (1.0 + np.exp(-(cal["a"] * p + cal["b"])))
    else:
        raise ValueError(f"unknown calibrator method {method!r}")
    # Both bounds are non-decreasing in p, so clipping keeps the map monotone.
    return np.clip(out, np.minimum(p, CERTAINTY_EPS), np.maximum(p, 1.0 - CERTAINTY_EPS))


#: A calibrator must preserve at least this fraction of the raw input's dynamic range,
#: and at least this much absolute range, or it is treated as degenerate. See
#: ``is_degenerate``.
MIN_SPAN_FRACTION = 0.10
MIN_SPAN_ABSOLUTE = 0.01


def calibrator_span(cal: dict, p: np.ndarray) -> tuple[float, float]:
    """Return ``(input_span, output_span)`` measured over the *observed* inputs.

    Spans are p01-to-p99 rather than min-to-max so one stray row cannot make a
    collapsed map look responsive.
    """
    if len(p) == 0:
        return 0.0, 0.0
    lo, hi = float(np.percentile(p, 1)), float(np.percentile(p, 99))
    out = apply_calibrator(cal, np.array([lo, hi]))
    return hi - lo, float(out[1] - out[0])


def is_degenerate(cal: dict, p: np.ndarray) -> bool:
    """True when a calibrator has stopped being a function of its argument.

    Phase 5 found `rushing_yards / OTHER` fitted to Platt with slope +0.152 and
    intercept −6.19 — a positive slope, so the existing monotonicity guard passed it,
    but parked so deep in the sigmoid's saturated tail that the whole input range
    [0.001, 0.9] mapped onto [0.0020, 0.0023]. It was not correcting the signal, it was
    replacing it with a constant, and against a posted under that produces enormous
    fictional edge.

    Per-bin MAE cannot catch this on its own: on a group whose base rate is genuinely
    near zero, predicting ~0.2% everywhere is "right" almost always, because almost
    nothing happens. The metric cannot distinguish a well-calibrated map from one that
    has stopped responding to its input, so responsiveness needs its own test.

    Compression is not by itself a fault — narrowing an overconfident model's range is
    exactly what calibration is for. The fault is compressing so far that no pricing
    distinction survives. The threshold is therefore relative to the input's own range
    (a calibrator may not discard more than 90% of it) with an absolute floor for
    groups whose raw probabilities are already tightly packed.
    """
    in_span, out_span = calibrator_span(cal, p)
    return out_span < max(MIN_SPAN_ABSOLUTE, MIN_SPAN_FRACTION * in_span)


def select_and_fit(p: np.ndarray, label: np.ndarray, min_n: int = 300, n_folds: int = 5) -> tuple[dict, dict]:
    """Selects isotonic vs. Platt vs. identity by **averaging per-bin MAE across
    multiple chronological expanding-window folds** of the (already walk-forward-safe)
    pool, then refits the winner on the full pool.

    A single 85/15 tail split was the first version of this and it was too noisy for
    a real decision: on the production pool, a single tail slice put ``identity``
    marginally ahead of ``isotonic`` for TE receiving yards (0.0303 vs. 0.0321 per-bin
    MAE — within sampling noise of each other) even though the season-by-season
    walk-forward evaluation clearly showed calibration helping that exact group across
    many seasons. Averaging across folds is still 100% chronological (fold *i* trains
    on everything before it, exactly the walk-forward discipline, just applied
    *within* the calibrator-selection step instead of once) — it reduces the variance
    of the selection decision, it does not look at anything out of order.

    Returns ``(calibrator, diagnostics)``; ``diagnostics`` reports every candidate's
    per-fold and averaged score, so a reader can see how close/noisy the decision was.
    """
    p = np.asarray(p, dtype=float)
    label = np.asarray(label, dtype=float)
    n = len(p)
    if n < min_n:
        return dict(IDENTITY_CALIBRATOR), {"selected": "identity", "reason": "pool below min_n", "n_pool": n}

    chunks = [c for c in np.array_split(np.arange(n), n_folds + 1) if len(c) > 0]
    min_fold_val = max(50, min_n // 10)
    fold_scores: dict[str, list[float]] = {"isotonic": [], "platt": [], "identity": []}

    for i in range(1, len(chunks)):
        train_idx = np.concatenate(chunks[:i])
        val_idx = chunks[i]
        if len(train_idx) < min_n or len(val_idx) < min_fold_val:
            continue
        p_train, y_train = p[train_idx], label[train_idx]
        p_val, y_val = p[val_idx], label[val_idx]

        iso_cal = fit_isotonic(p_train, y_train)
        if not is_degenerate(iso_cal, p_val):
            fold_scores["isotonic"].append(per_bin_mae(apply_calibrator(iso_cal, p_val), y_val))

        # Platt needs both classes in the training fold — a low-volume group/high
        # threshold slice can legitimately be single-class. Isotonic handles that fine
        # (fits flat); Platt would raise. Skip the fold for Platt rather than crash.
        if len(np.unique(y_train)) >= 2:
            platt_cal = fit_platt(p_train, y_train)
            # monotonicity guard, then responsiveness guard — see is_degenerate
            if platt_cal["a"] >= 0 and not is_degenerate(platt_cal, p_val):
                fold_scores["platt"].append(per_bin_mae(apply_calibrator(platt_cal, p_val), y_val))

        fold_scores["identity"].append(per_bin_mae(p_val, y_val))

    avg_scores: dict[str, float] = {}
    for method, scores in fold_scores.items():
        valid = [s for s in scores if not np.isnan(s)]
        if valid:
            avg_scores[method] = float(np.mean(valid))

    if not avg_scores:
        return dict(IDENTITY_CALIBRATOR), {"selected": "identity", "reason": "no fold scoreable", "n_pool": n}

    best_name = min(avg_scores, key=lambda k: avg_scores[k])

    if best_name == "isotonic":
        final_cal = fit_isotonic(p, label)
    elif best_name == "platt":
        if len(np.unique(label)) < 2:  # guard the full-pool refit too
            final_cal, best_name = dict(IDENTITY_CALIBRATOR), "identity"
        else:
            final_cal = fit_platt(p, label)
        if best_name == "platt" and final_cal["a"] < 0:
            final_cal, best_name = dict(IDENTITY_CALIBRATOR), "identity"
    else:
        final_cal = dict(IDENTITY_CALIBRATOR)

    # The winner is refit on the full pool, so re-check responsiveness on what actually
    # ships: a map can survive fold selection and still collapse here. Falling back to
    # identity is deliberate — a calibrator that destroys the signal is strictly worse
    # than no calibrator, whatever its per-bin MAE says.
    degenerate_refit = False
    if final_cal["method"] != "identity" and is_degenerate(final_cal, p):
        degenerate_refit = True
        final_cal, best_name = dict(IDENTITY_CALIBRATOR), "identity"

    in_span, out_span = calibrator_span(final_cal, p)
    diagnostics = {
        "selected": best_name,
        "n_pool": n,
        "n_folds_used": len(fold_scores["identity"]),
        "avg_fold_scores": avg_scores,
        "per_fold_scores": fold_scores,
        "input_span": in_span,
        "output_span": out_span,
        "degenerate_refit_rejected": degenerate_refit,
    }
    return final_cal, diagnostics
