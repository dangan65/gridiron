"""A rough touchdown estimate from red-zone usage — **UNVALIDATED**.

The calibrated model projects rushing yards, receiving yards and receptions only.
Fantasy scoring also pays for touchdowns, so start/sit needs *some* number for them.
This is that number, and it is deliberately simple:

    E[rush TDs + rec TDs | he plays] = b0 + b1 x rz20_touches_L3 + b2 x rz10_touches_L3

fit by least squares per position on completed games from seasons before the one being
projected. It has had **no calibration test, no walk-forward evaluation and no
acceptance protocol** (D-0050). Every surface that shows it labels it unvalidated, and
it never feeds the calibrated probabilities.
"""

from __future__ import annotations

import duckdb
import numpy as np
import polars as pl

LABEL = "TD estimate (unvalidated: simple red-zone regression, never calibration-tested)"

_SQL = """
SELECT f.position, f.rz20_touches_L3 AS rz20, f.rz10_touches_L3 AS rz10,
       COALESCE(ps.rushing_tds, 0) + COALESCE(ps.receiving_tds, 0) AS tds
FROM features f
JOIN player_stats ps
  ON ps.player_id = f.player_id AND ps.season = f.season AND ps.week = f.week
 AND ps.season_type = 'REG'
WHERE f.season < ? AND f.position IN ('QB', 'RB', 'WR', 'TE')
  AND COALESCE(ps.targets, 0) + COALESCE(ps.carries, 0) > 0
"""


def fit(con: duckdb.DuckDBPyConnection, before_season: int) -> dict[str, tuple[float, float, float]]:
    """Coefficients ``(b0, b1, b2)`` per position, from players who touched the ball."""
    df = con.execute(_SQL, [before_season]).pl()
    out: dict[str, tuple[float, float, float]] = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = df.filter(pl.col("position") == pos)
        if sub.height < 200:
            continue
        X = np.column_stack([np.ones(sub.height), sub["rz20"].fill_null(0.0).to_numpy(),
                             sub["rz10"].fill_null(0.0).to_numpy()])
        coef, *_ = np.linalg.lstsq(X, sub["tds"].to_numpy().astype(float), rcond=None)
        out[pos] = (float(coef[0]), float(coef[1]), float(coef[2]))
    return out


def estimate(coefs: dict[str, tuple[float, float, float]], df: pl.DataFrame) -> np.ndarray:
    """Expected touchdowns if he plays, floored at 0; 0 for an unknown position."""
    out = np.zeros(df.height)
    pos = df["position"].to_list()
    rz20 = df["rz20_touches_L3"].fill_null(0.0).to_numpy()
    rz10 = df["rz10_touches_L3"].fill_null(0.0).to_numpy()
    for i, p in enumerate(pos):
        if p in coefs:
            b0, b1, b2 = coefs[p]
            out[i] = max(0.0, b0 + b1 * rz20[i] + b2 * rz10[i])
    return out
