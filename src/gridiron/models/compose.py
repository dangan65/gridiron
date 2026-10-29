"""The one place ``P(X > t)`` and ``E[X]`` are composed from their stages.

```
P(X > t) = p_active x [ p_used x P(X > t | used) + (1 - p_used) x P(X > t | active, not used) ]
```

Training (``train.py``), the gate (``backtest/calibration.py``) and the served
``Predictor`` all call these functions, so the quantity the gate validates is by
construction the quantity production serves (AUDIT.md H3).

## Why the third term (AUDIT.md H4, D-0053)

The original composition was ``p_active x p_used x P(X > t | used)``: any outcome from
an active player with fewer than 3 touches (the ``used`` threshold) had probability 0.
That is not small at low thresholds. Measured 2017-2025: **16.0%** of TE weeks with
more than 1.5 receptions came from touches < 3 (receptions <= targets <= 2), 6.7% for
WR; 15.3% of TE weeks over 19.5 receiving yards. That gap is the structural root of the
D-0033 / D-0036 low-threshold under-prediction, which a scalar calibrator could only
partly absorb.

``P(X > t | active, not used)`` is the empirical distribution of the target among
active, not-used player-weeks, per position, fitted on the training rows of each fold
(walk-forward in the gate and in training, full history for production). Not-used
outcomes are small and nearly player-independent, so a per-position table is enough; a
position with fewer than ``_MIN_N`` rows falls back to the pooled table.

The term is monotone non-increasing in ``t``, so the composed probability stays
monotone in ``t`` before and after calibration.
"""

from __future__ import annotations

import numpy as np
import polars as pl

ALL_TARGETS = ("rushing_yards", "receiving_yards", "receptions")
POSITIONS = ("QB", "RB", "WR", "TE")
_MIN_N = 200

NotUsedTable = dict[str, dict[str, dict]]


def _dist(values: np.ndarray) -> dict:
    vals, counts = np.unique(values.astype(float), return_counts=True)
    return {"values": vals.tolist(), "counts": counts.astype(int).tolist(), "n": int(counts.sum())}


def fit_notused_table(df: pl.DataFrame) -> NotUsedTable:
    """``df`` is modeling-frame-shaped (``label_active``, ``label_used``, ``position``
    and the three targets). Only rows with ``label_active & ~label_used`` are used."""
    pop = df.filter(pl.col("label_active") & ~pl.col("label_used"))
    table: NotUsedTable = {}
    for target in ALL_TARGETS:
        pooled = _dist(pop[target].to_numpy()) if pop.height else None
        table[target] = {}
        for pos in POSITIONS:
            sub = pop.filter(pl.col("position") == pos)[target].to_numpy()
            if len(sub) >= _MIN_N:
                table[target][pos] = _dist(sub)
            elif pooled is not None:
                table[target][pos] = pooled
    return table


def notused_survival(table: NotUsedTable | None, target: str, positions: np.ndarray, t) -> np.ndarray:
    """``P(X > t | active, not used)`` per row. Zero where the table has no entry (an
    older manifest, or a position outside ``POSITIONS``)."""
    positions = np.asarray(positions)
    tt = np.broadcast_to(np.asarray(t, dtype=float), positions.shape)
    out = np.zeros(positions.shape, dtype=float)
    if not table:
        return out
    for pos in np.unique(positions):
        d = table.get(target, {}).get(pos)
        if not d or not d["n"]:
            continue
        vals = np.asarray(d["values"], dtype=float)
        counts = np.asarray(d["counts"], dtype=float)
        tail = np.concatenate([np.cumsum(counts[::-1])[::-1], [0.0]])  # tail[i] = sum(counts[i:])
        mask = positions == pos
        idx = np.searchsorted(vals, tt[mask], side="right")  # first value strictly > t
        out[mask] = tail[idx] / d["n"]
    return out


def notused_mean(table: NotUsedTable | None, target: str, positions: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions)
    out = np.zeros(positions.shape, dtype=float)
    if not table:
        return out
    for pos in np.unique(positions):
        d = table.get(target, {}).get(pos)
        if not d or not d["n"]:
            continue
        out[positions == pos] = float(np.dot(d["values"], d["counts"]) / d["n"])
    return out


def compose_over(p_active: np.ndarray, p_used: np.ndarray, surv_used: np.ndarray, surv_notused: np.ndarray) -> np.ndarray:
    """Raw (pre-calibration) composed ``P(X > t)``."""
    return p_active * (p_used * surv_used + (1.0 - p_used) * surv_notused)


def compose_mean(p_active: np.ndarray, p_used: np.ndarray, mean_used: np.ndarray, mean_notused: np.ndarray) -> np.ndarray:
    """Unconditional ``E[X]``."""
    return p_active * (p_used * mean_used + (1.0 - p_used) * mean_notused)


def composed_over_for_frame(
    df: pl.DataFrame, target: str, t, surv_used: np.ndarray, table: NotUsedTable | None
) -> np.ndarray:
    """Convenience wrapper for a frame carrying ``p_active``, ``p_used_given_active``
    and ``position``."""
    return compose_over(
        df["p_active"].to_numpy(),
        df["p_used_given_active"].to_numpy(),
        surv_used,
        notused_survival(table, target, df["position"].to_numpy(), t),
    )
