"""Stage one: ``P(active and used) = p_active x p_used_given_active``, consumed
verbatim from Phase 2's ``signals`` table via the ``features`` table's Family 4
columns. This module composes; it does not re-derive either probability.

## History — the pooled fallback this module used to carry, and why it's gone

The first Phase 4 pass found ``p_used_given_active`` null for 24.6% of ``features``
rows and filled the null with a pooled measured rate (0.3482). That finding was
correct in its existence but wrong in its sizing: the nullness turned out to be
**exactly** the "did this player play" label (100% null for `was_active=0`, 0% null
for `was_active=1`), which the orchestrator traced to a missing position filter in
``signals/usage.py``'s training population (offensive linemen, fullbacks and some
special-teams rows were leaking in) compounding a population gap. Both are now fixed
upstream in Phase 2 — verified independently here: nullness is now **96 rows out of
84,649 (0.11%)**, exactly the same 96 rows (2020 wk4, 2020 wk5, 2022 wk17 — the
documented COVID postponements and the suspended game) that already carry a null
``p_active``. Filling that gap with a fallback rate was, in retrospect, assigning
~35% usage probability to players who structurally don't play, which inflates
``P(active and used)`` and therefore every downstream `P(over)` on exactly the
marginal players this project's edge is supposed to concentrate on. The pooled
fallback is deleted, not just unreachable — there is no longer a population it needs
to cover.

## Current behavior

``p_active`` and ``p_used_given_active`` are multiplied directly. A null in either
propagates to a null ``p_active_used``, exactly the same treatment for both columns
now that their null sets coincide exactly (the 96-row schedule-anomaly set). No
fallback, no guess — a row with no signal produces no price, not a price built on an
assumption dressed as a rate.
"""

from __future__ import annotations

import polars as pl


def compute_active_used_prob(df: pl.DataFrame) -> pl.DataFrame:
    """Adds ``p_active_used = p_active * p_used_given_active``. Null propagates from
    either input — no fallback. As of the Phase 2 fix, both columns are null on
    exactly the same 96-row schedule-anomaly set (2020 wk4/wk5, 2022 wk17), so a
    caller with real signal coverage never actually hits this."""
    return df.with_columns((pl.col("p_active") * pl.col("p_used_given_active")).alias("p_active_used"))
