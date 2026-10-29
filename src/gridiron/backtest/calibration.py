"""Phase 5 core: independent season-granular walk-forward over the composed
probability, dense threshold calibration, interval coverage, segment breakouts, and a
fresh leakage audit — adversarial to Phases 2-4, not a re-print of their own numbers.

## Why this refits rather than reads ``models/train_diagnostics.json``

Phase 4's walk-forward already retrains per season and reports MAE/RMSE and a
threshold *spot check*. Reading its diagnostics file back would mean Phase 5's "gate"
is the builder grading its own homework with a nicer table. This module refits the
same way (season-granular, matching production cadence — see ``models/train.py``'s own
justification, repeated here because retraining differently would describe a system
nobody runs) but stores the **full predicted quantile grid / NB mean** per row instead
of a handful of spot thresholds, so every downstream number (dense threshold grid,
interval coverage, segment breakouts) is computed post-hoc from one honest walk-forward
pass rather than re-fit per question.

## Walk-forward discipline

Train on every season strictly before the one being scored; predict the *entire* test
season's population, not just the rows that turned out ``used`` — this is what makes
"unconditional" in the composed-probability requirement literal. Season 2016 has no
strictly-earlier season and is excluded from scoring, same boundary Phase 2 and Phase 4
both hit (D-0019). Seasons 2017-2025 are scored: nine seasons, satisfying the ">= 8
seasons walk-forward" DoD.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import polars as pl
import scipy.stats as st

from gridiron.models import baseline as bl
from gridiron.models import calibrate as calib
from gridiron.models import compose
from gridiron.models import dataset as ds
from gridiron.models import distribution as dist_mod
from gridiron.models import quantile as qm
from gridiron.models import receptions as rc
from gridiron.models import stage1
from gridiron.signals.availability import wilson_ci

logger = logging.getLogger("gridiron.backtest.calibration")

YARDS_TARGETS = ("rushing_yards", "receiving_yards")
ALL_TARGETS = ("rushing_yards", "receiving_yards", "receptions")

# Dense threshold grids — "the book posts 45.5, not p50." Shared with training's
# calibrator pool (calibrate.CALIBRATION_THRESHOLDS), so the gate and production fit
# their calibrators from the same thresholds (AUDIT.md H3).
THRESHOLD_GRIDS: dict[str, tuple[float, ...]] = calib.CALIBRATION_THRESHOLDS

#: ``P(X > t | active, not used)`` tables, one per scored season, each fit on that
#: fold's training seasons only (``run_dense_walk_forward``). Module state because the
#: composed survival is evaluated at arbitrary ``t`` (bisection for interval coverage)
#: by many functions; a season with no table contributes a zero term.
_NOTUSED_BY_SEASON: dict[int, compose.NotUsedTable] = {}

# Position groupings reported per target — **imported from models/calibrate.py, not
# hand-maintained here.** This used to be a parallel, hand-written dict; it is now
# derived from the exact same ``calibration_groups_for``/``position_group_for`` the
# production ``Predictor`` uses, so the gate's grouping cannot silently drift from
# production's (the divergence-detection requirement the orchestrator asked for starts here, at
# the definition, not just at a spot-check test). ``ALL_POSITIONS`` covers every row
# the features table can contain; membership within a group is whatever
# ``calib.position_group_for`` says it is, including ``OTHER``.
ALL_POSITIONS = ("QB", "RB", "WR", "TE")


def _group_membership(target: str) -> dict[str, tuple[str, ...]]:
    """{group_name: (positions,)} for a target, built from calib.py's own group
    definitions rather than a second, hand-maintained copy."""
    groups: dict[str, list[str]] = {g: [] for g in calib.calibration_groups_for(target)}
    for pos in ALL_POSITIONS:
        groups[calib.position_group_for(target, pos)].append(pos)
    return {g: tuple(v) for g, v in groups.items() if v}


POSITION_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {t: _group_membership(t) for t in ALL_TARGETS}
# The groups Phase 5's original finding actually had power/evidence on (D-0032,
# D-0033/D-0020-adjacent) — OTHER is explicitly excluded here even where calib.py's
# selection process fits it a real (non-identity) calibrator anyway; see the
# "degenerate calibrator" audit below for why that gap matters.
HEADLINE_GROUPS: dict[str, tuple[str, ...]] = {
    "rushing_yards": ("QB", "RB"),
    "receiving_yards": ("WR", "TE", "RB"),
    "receptions": ("WR", "TE", "RB"),
}

WEEK_BUCKETS = [("wk1-4 (early)", range(1, 5)), ("wk5-9", range(5, 10)), ("wk10-13", range(10, 14)), ("wk14-18 (late)", range(14, 19))]


# --------------------------------------------------------------------------------
# Walk-forward fit, storing the full conditional distribution per row
# --------------------------------------------------------------------------------


def run_dense_walk_forward(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Returns one row per ``(season, week, player_id)`` scored (seasons with a
    strictly-earlier season available), carrying: the three raw targets, the naive
    baseline, ``p_active``/``p_used_given_active``/``p_active_used``, the full 9-point
    quantile grid for each yards target, and the NB mean + that season's fitted
    ``alpha`` for receptions. Nothing here is filtered to ``label_used`` — the scoring
    population is every row the availability model is eligible to score, exactly what
    the composed-probability contract prices."""
    lo, hi = ds.full_history_range(con)
    full_df = ds.load_modeling_frame(con, lo, hi).sort(["season", "week", "player_id"])  # chronological: B14
    full_df, feature_names = ds.encode_features(full_df)
    full_df = stage1.compute_active_used_prob(full_df)
    for target in ALL_TARGETS:
        full_df = bl.add_baseline_predictions(full_df, target)

    n_before = full_df.height
    full_df = full_df.filter(pl.col("p_active_used").is_not_null())
    n_dropped = n_before - full_df.height
    if n_dropped:
        logger.warning("dense walk-forward: dropped %d/%d rows with null p_active_used", n_dropped, n_before)

    seasons = sorted(full_df["season"].unique().to_list())
    out_frames: list[pl.DataFrame] = []
    _NOTUSED_BY_SEASON.clear()

    for i, test_season in enumerate(seasons):
        if i == 0:
            continue  # 2016 boundary, no strictly-earlier season — excluded from scoring
        train_seasons = seasons[:i]
        train_df = full_df.filter(pl.col("season").is_in(train_seasons))
        test_df = full_df.filter(pl.col("season") == test_season)
        train_used = train_df.filter(pl.col("label_used"))
        if train_used.height < 200:
            logger.warning("season %s: only %d 'used' training rows, skipping", test_season, train_used.height)
            continue

        X_test = test_df.select(feature_names).to_numpy().astype(float)
        cols: dict[str, np.ndarray | list] = {}
        _NOTUSED_BY_SEASON[int(test_season)] = compose.fit_notused_table(train_df)

        for target in YARDS_TARGETS:
            X_train = qm.build_design_matrix(train_used, feature_names)
            y_train = train_used[target].to_numpy()
            models = qm.fit_quantile_models(X_train, y_train, feature_names)
            grid = qm.predict_quantile_grid(models, X_test)  # (n, 9)
            cols[f"{target}__grid"] = list(grid)

        X_train_rec = train_used.select(feature_names).to_numpy().astype(float)
        y_train_rec = train_used["receptions"].to_numpy()
        nb_model = rc.fit_nb_model(X_train_rec, y_train_rec, feature_names)
        mu = nb_model.predict_mu(X_test)
        cols["receptions__mu"] = mu
        cols["receptions__alpha"] = np.full(X_test.shape[0], nb_model.alpha)

        season_out = test_df.select(
            [
                "season", "week", "player_id", "position", "touches", "label_used",
                "p_active", "p_used_given_active", "p_active_used",
                "rushing_yards", "receiving_yards", "receptions",
                "rushing_yards_baseline", "receiving_yards_baseline", "receptions_baseline",
            ]
        )
        season_out = season_out.with_columns(
            [
                pl.Series("rushing_yards__grid", cols["rushing_yards__grid"]),
                pl.Series("receiving_yards__grid", cols["receiving_yards__grid"]),
                pl.Series("receptions__mu", cols["receptions__mu"]),
                pl.Series("receptions__alpha", cols["receptions__alpha"]),
            ]
        )
        out_frames.append(season_out)
        logger.info("dense walk-forward: fit season %d (trained on %s)", test_season, train_seasons)

    return pl.concat(out_frames, how="vertical_relaxed")


# --------------------------------------------------------------------------------
# Composed survival / quantile machinery
# --------------------------------------------------------------------------------


def _nb_survival_from_mu(mu: np.ndarray, alpha: np.ndarray, t) -> np.ndarray:
    r = 1.0 / alpha
    p = r / (r + mu)
    k = np.floor(np.broadcast_to(np.asarray(t, dtype=float), mu.shape))
    return st.nbinom.sf(k, r, p)


def _notused_term(df: pl.DataFrame, target: str, t=None, mean: bool = False) -> np.ndarray:
    out = np.zeros(df.height, dtype=float)
    seasons = df["season"].to_numpy()
    positions = df["position"].to_numpy()
    tt = None if t is None else np.broadcast_to(np.asarray(t, dtype=float), (df.height,))
    for season in np.unique(seasons):
        m = seasons == season
        table = _NOTUSED_BY_SEASON.get(int(season))
        if mean:
            out[m] = compose.notused_mean(table, target, positions[m])
        else:
            out[m] = compose.notused_survival(table, target, positions[m], tt[m])
    return out


def composed_survival(df: pl.DataFrame, target: str, t) -> np.ndarray:
    """Vectorized **raw** composed ``P(X > t)`` for every row of ``df`` — the pre-
    calibration quantity, through ``compose.compose_over`` (the same function training
    and ``Predictor`` use). Reported alongside the calibrated quantity so a reader can
    see what the calibration layer contributes."""
    if target == "receptions":
        mu = df["receptions__mu"].to_numpy()
        alpha = df["receptions__alpha"].to_numpy()
        surv = _nb_survival_from_mu(mu, alpha, t)
    else:
        grid = np.stack(df[f"{target}__grid"].to_list())
        surv = qm.yards_survival(grid, t)
    return compose.compose_over(
        df["p_active"].to_numpy(), df["p_used_given_active"].to_numpy(), surv, _notused_term(df, target, t)
    )


def composed_survival_calibrated(
    df: pl.DataFrame, target: str, t, calibrators_by_season: dict[int, dict[str, dict[str, dict]]]
) -> np.ndarray:
    """The **production** quantity: raw composed survival run through a position-group,
    season-specific calibrator, via the exact same ``calib.position_group_for`` /
    ``calib.apply_calibrator`` functions ``Predictor._apply_calibration`` calls — not a
    reimplementation of that logic, the same functions, imported. This is what makes
    ``verify_production_calibration_wiring`` below a real check rather than two
    independently-written pieces of code that could quietly drift apart.

    ``calibrators_by_season[season][target][group]`` must already be walk-forward-safe
    (fit only on seasons strictly before ``season`` — see
    ``fit_walk_forward_calibrators``). This function applies whatever it is given
    without re-checking that; the safety property lives in how the calibrators were
    built, not in this application step."""
    raw = composed_survival(df, target, t)
    seasons = df["season"].to_numpy()
    positions = df["position"].to_numpy()
    pos_groups = np.array([calib.position_group_for(target, p) for p in positions])
    out = raw.copy()
    for season in np.unique(seasons):
        season_mask = seasons == season
        season_cals = calibrators_by_season.get(int(season), {}).get(target, {})
        for group in np.unique(pos_groups[season_mask]):
            mask = season_mask & (pos_groups == group)
            cal_dict = season_cals.get(group, calib.IDENTITY_CALIBRATOR)
            out[mask] = calib.apply_calibrator(cal_dict, raw[mask])
    return out


def fit_walk_forward_calibrators(df: pl.DataFrame) -> dict[int, dict[str, dict[str, dict]]]:
    """Walk-forward-safe, per-season, per-(target, position-group) calibrators of the
    composed ``P(X > t)`` — independently re-derived here, not read from
    ``train_diagnostics.json``'s ``calibrator_selection_history`` (which records only
    *which* method won each season, not the fitted calibrator object itself — the
    actual reusable calibrator is never persisted per-season, only the final full-pool
    production one is). Uses ``models/calibrate.py``'s own ``select_and_fit`` /
    ``apply_calibrator`` — the exact production calibration code — applied to a pool
    this module builds itself from its own dense-grid raw survival values, never from
    Phase 4's own computed numbers.

    For season S: the pool for (target, group) is every ``(raw p_over, label_over)``
    pair from **every threshold in this module's dense grid**, every row, of every
    season strictly before S. Same discipline as ``train.py``'s own pool construction
    (min_n=300 floor, identity below it, never trained on the season it scores) but a
    richer pool (this module's 17/7-point dense grid vs. train.py's 4-5 spot
    thresholds) — same method, more data, not a different method.
    """
    seasons = sorted(df["season"].unique().to_list())
    pool: dict[str, dict[str, list[tuple[float, int]]]] = {
        t: {g: [] for g in calib.calibration_groups_for(t)} for t in ALL_TARGETS
    }
    calibrators_by_season: dict[int, dict[str, dict[str, dict]]] = {}

    for season in seasons:
        season_df = df.filter(pl.col("season") == season)

        season_calibrators: dict[str, dict[str, dict]] = {t: {} for t in ALL_TARGETS}
        for target in ALL_TARGETS:
            for group in calib.calibration_groups_for(target):
                group_pool = pool[target][group]
                if len(group_pool) >= 300:
                    arr = np.array(group_pool)
                    cal_fit, _diag = calib.select_and_fit(arr[:, 0], arr[:, 1], min_n=300)
                else:
                    cal_fit = dict(calib.IDENTITY_CALIBRATOR)
                season_calibrators[target][group] = cal_fit
        calibrators_by_season[season] = season_calibrators

        # Accumulate this season's own (raw_p, label) pairs into the pool — available
        # to the NEXT scored season, never to this one.
        positions = season_df["position"].to_numpy()
        for target in ALL_TARGETS:
            pos_groups = np.array([calib.position_group_for(target, p) for p in positions])
            for t in THRESHOLD_GRIDS[target]:
                p_raw = composed_survival(season_df, target, t)
                label = (season_df[target].to_numpy() > t).astype(int)
                for group in calib.calibration_groups_for(target):
                    mask = pos_groups == group
                    if mask.any():
                        pool[target][group].extend(zip(p_raw[mask].tolist(), label[mask].tolist(), strict=True))

    # The pool after every scored season — what production's calibrator should be fit
    # on (train.fit_production_calibrators does the same from its own walk-forward).
    # Not used for scoring (it has seen every season); used only to check that the
    # served calibrators are the ones this gate validates the method of.
    final: dict[str, dict[str, dict]] = {t: {} for t in ALL_TARGETS}
    for target in ALL_TARGETS:
        for group in calib.calibration_groups_for(target):
            group_pool = pool[target][group]
            if len(group_pool) >= 300:
                arr = np.array(group_pool)
                final[target][group], _ = calib.select_and_fit(arr[:, 0], arr[:, 1], min_n=300)
            else:
                final[target][group] = dict(calib.IDENTITY_CALIBRATOR)
    calibrators_by_season[FINAL_POOL] = final  # type: ignore[index]

    return calibrators_by_season


#: Key in ``fit_walk_forward_calibrators``' result holding the full-pool calibrators.
FINAL_POOL = "final_pool"


def production_calibrator_agreement(gate_final: dict, production: dict) -> dict:
    """Does production serve the calibrators this gate's method produces? Compares each
    (target, group) on a dense probe: same method, and max |diff| of the maps. Replaces
    reliance on the wiring check, which only confirms ``Predictor`` applies whatever it
    loads (AUDIT.md H3)."""
    probe = np.linspace(0.0, 1.0, 201)
    rows = []
    for target in ALL_TARGETS:
        for group in calib.calibration_groups_for(target):
            g = gate_final.get(target, {}).get(group, calib.IDENTITY_CALIBRATOR)
            pcal = production.get(target, {}).get(group, calib.IDENTITY_CALIBRATOR)
            diff = float(np.max(np.abs(calib.apply_calibrator(g, probe) - calib.apply_calibrator(pcal, probe))))
            rows.append({
                "target": target, "position_group": group,
                "gate_method": g.get("method"), "production_method": pcal.get("method"),
                "max_abs_diff": diff,
            })
    worst = max((r["max_abs_diff"] for r in rows), default=0.0)
    same_methods = all(r["gate_method"] == r["production_method"] for r in rows)
    return {"rows": rows, "max_abs_diff": worst, "same_methods": same_methods,
            "agree": same_methods and worst <= 0.02}


def detect_degenerate_calibrators(
    calibrators: dict[str, dict[str, dict]], probe: np.ndarray | None = None, span_floor: float = 0.05
) -> list[dict]:
    """Flags any non-identity calibrator whose output barely varies across a wide,
    representative range of raw input probabilities — the exact shape of a calibrator
    that has collapsed toward the pool's base rate rather than learned a real
    correction (a heavily class-imbalanced pool can make this look like a *winning*
    per-bin-MAE score; see the finding this produced on ``rushing_yards``/``OTHER``).
    Not a leakage check — a sanity check on the calibrator's own shape, run on
    whatever calibrator dict is passed in (production manifest or this module's own
    walk-forward-fit ones)."""
    if probe is None:
        probe = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    flags = []
    for target, groups in calibrators.items():
        for group, cal_dict in groups.items():
            if cal_dict.get("method") == "identity":
                continue
            out = calib.apply_calibrator(cal_dict, probe)
            span = float(out.max() - out.min())
            if span < span_floor:
                flags.append(
                    {
                        "target": target, "position_group": group, "method": cal_dict["method"],
                        "probe_input_range": [float(probe.min()), float(probe.max())],
                        "probe_output_range": [float(out.min()), float(out.max())],
                        "output_span": span,
                    }
                )
    return flags


def verify_production_calibration_wiring(con: duckdb.DuckDBPyConnection, n_sample: int = 4000) -> dict:
    """A **plumbing** test, not evidence about calibration: loads the deployed
    ``Predictor`` and checks that ``predict_over`` equals its own raw composed
    probability run through the manifest calibrators by position group, with the
    ``UNPRICED`` slices blanked. It confirms ``Predictor`` applies what it loads. It
    cannot tell whether what it loads is what this gate validated — that is
    ``production_calibrator_agreement`` (AUDIT.md H3)."""
    predictor = dist_mod.Predictor.load()
    max_season = con.execute("SELECT MAX(season) FROM features").fetchone()[0]
    sample = con.sql(
        f"SELECT * FROM features WHERE season = {max_season} ORDER BY week, player_id LIMIT {n_sample}"
    ).pl()

    spot_thresholds = {"rushing_yards": 19.5, "receiving_yards": 19.5, "receptions": 1.5}
    results = {}
    for target, threshold in spot_thresholds.items():
        encoded, p_raw = predictor.raw_over(sample, target, threshold)
        positions = encoded["position"].to_numpy()
        pos_groups = np.array([calib.position_group_for(target, p) for p in positions])
        target_calibrators = predictor.calibrators.get(target, {})
        p_manual = p_raw.copy()
        for group in np.unique(pos_groups):
            mask = pos_groups == group
            p_manual[mask] = calib.apply_calibrator(target_calibrators.get(group, calib.IDENTITY_CALIBRATOR), p_raw[mask])
        unpriced = dist_mod.unpriced_mask(target, positions, threshold)
        p_production = predictor.predict_over(sample, target, threshold)
        priced = ~unpriced
        max_abs_diff = float(np.max(np.abs(p_manual[priced] - p_production[priced]))) if priced.any() else 0.0
        results[target] = {
            "season_sampled": int(max_season),
            "n": sample.height,
            "threshold": threshold,
            "max_abs_diff_vs_manual_recompute": max_abs_diff,
            "unpriced_rows_blank": bool(np.all(np.isnan(p_production[unpriced]))),
            "n_unpriced": int(unpriced.sum()),
            "match": max_abs_diff < 1e-9 and bool(np.all(np.isnan(p_production[unpriced]))),
            "declared_calibrators": {g: c.get("method") for g, c in target_calibrators.items()},
        }
    return results


def _composed_quantile(
    df: pl.DataFrame, target: str, target_survival: float, hi: float, survival_fn=composed_survival, iters: int = 40
) -> np.ndarray:
    """Bisects a composed survival function (``survival_fn`` — raw by default, or
    ``composed_survival_calibrated`` bound via ``functools.partial``) to find ``t``
    with ``P(X > t) = target_survival`` per row. Used for interval-coverage's p10/p90,
    not for pricing."""
    n = df.height
    lo_arr = np.zeros(n)
    hi_arr = np.full(n, hi)
    for _ in range(iters):
        mid = (lo_arr + hi_arr) / 2
        surv_mid = survival_fn(df, target, mid)
        go_right = surv_mid > target_survival
        lo_arr = np.where(go_right, mid, lo_arr)
        hi_arr = np.where(go_right, hi_arr, mid)
    t = (lo_arr + hi_arr) / 2
    surv0 = survival_fn(df, target, np.zeros(n))
    t = np.where(surv0 <= target_survival, 0.0, t)
    return t


_QUANTILE_HI = {"rushing_yards": 400.0, "receiving_yards": 400.0, "receptions": 30.0}


def interval_coverage(df: pl.DataFrame, target: str, survival_fn=composed_survival) -> dict:
    """p10/p90 per row via bisection on the composed survival function, then empirical
    coverage of the actual outcome against that band. Reported pooled, and per
    position/season below by the caller — this function returns row-level p10/p90/hit
    so the caller can slice freely without re-bisecting.

    ## Why ``p10_is_zero`` is returned alongside ``hit``, not just the coverage number

    ``X >= 0`` always, and this population is heavily zero-inflated (a large share of
    rows have ``p_active_used`` well under 0.90, i.e. the model itself claims more than
    10% mass sits at or below zero *before any conditional shape is applied*). For
    every such row the bisection correctly returns ``p10 = 0`` (there is no positive
    threshold with 90% survival), and ``actual >= 0`` is then true by construction. A
    naive "does the p10-p90 band cover the outcome" check silently degrades into "is
    the outcome <= p90" for the whole population whenever this happens — which is a
    real, computable quantity, but it is testing the *90th percentile alone*, not an
    80% *central* interval, and will read close to 90% almost by arithmetic necessity
    even for an honestly-calibrated model. Reporting only the naive number would have
    been read as "the model's uncertainty band is wider than needed" when the real
    story is "the two-sided framing doesn't apply to most of this population." Both
    the naive number and the restricted-to-two-sided-rows number are computed so the
    caller can report both, correctly labeled."""
    hi = _QUANTILE_HI[target]
    p10 = _composed_quantile(df, target, 0.90, hi, survival_fn=survival_fn)
    p90 = _composed_quantile(df, target, 0.10, hi, survival_fn=survival_fn)
    actual = df[target].to_numpy()
    hit = (actual >= p10) & (actual <= p90)
    p10_is_zero = p10 <= 1e-9
    return {"p10": p10, "p90": p90, "hit": hit, "p10_is_zero": p10_is_zero}


# --------------------------------------------------------------------------------
# Reliability / threshold calibration
# --------------------------------------------------------------------------------


def _decile_table(p_over: np.ndarray, label_over: np.ndarray) -> list[dict]:
    df = pl.DataFrame({"p_over": p_over, "label_over": label_over})
    df = df.with_columns((pl.col("p_over") * 10).floor().clip(0, 9).cast(pl.Int32).alias("decile"))
    rows = []
    for decile, g in df.group_by("decile"):
        decile = decile[0] if isinstance(decile, tuple) else decile
        n = g.height
        k = int(g["label_over"].sum())
        lo_ci, hi_ci = wilson_ci(k, n)
        rows.append(
            {
                "decile": int(decile), "n": n, "predicted_mean": float(g["p_over"].mean()),
                "actual_rate": k / n, "ci_lo_95": lo_ci, "ci_hi_95": hi_ci, "gap": float(g["p_over"].mean()) - k / n,
            }
        )
    return sorted(rows, key=lambda r: r["decile"])


def threshold_calibration(df: pl.DataFrame, target: str, survival_fn=composed_survival) -> dict:
    """{position_group: {threshold: [decile rows]}} for every group in
    ``POSITION_GROUPS[target]``, across the target's dense grid. This is the primary
    evidence for the composed-probability contract, unconditional (every row of ``df``
    is in the "scored" population regardless of ``label_used``). ``survival_fn`` is
    ``composed_survival`` (raw) by default; pass ``composed_survival_calibrated``
    (bound to a ``calibrators_by_season``) to score what production actually serves."""
    groups = POSITION_GROUPS[target]
    out: dict[str, dict[float, list[dict]]] = {}
    for group_name, positions in groups.items():
        g_df = df.filter(pl.col("position").is_in(list(positions)))
        if g_df.height == 0:
            continue
        out[group_name] = {}
        for t in THRESHOLD_GRIDS[target]:
            p_over = survival_fn(g_df, target, t)
            label_over = (g_df[target].to_numpy() > t).astype(int)
            out[group_name][t] = _decile_table(p_over, label_over)
    return out


def worst_calibration_cells(threshold_cal: dict, target: str, min_n: int = 100) -> list[dict]:
    """Flattened, sorted by |gap| descending, n >= min_n — "where in t is the model
    least honest," the phase brief's explicit ask, computed rather than eyeballed."""
    rows = []
    for group_name, by_t in threshold_cal.items():
        for t, deciles in by_t.items():
            for d in deciles:
                if d["n"] >= min_n:
                    rows.append({"target": target, "position_group": group_name, "threshold": t, **d})
    return sorted(rows, key=lambda r: abs(r["gap"]), reverse=True)


# --------------------------------------------------------------------------------
# MAE / RMSE vs. naive baseline
# --------------------------------------------------------------------------------


def point_estimate(df: pl.DataFrame, target: str) -> np.ndarray:
    if target == "receptions":
        cond_mean = df["receptions__mu"].to_numpy()
    else:
        grid = np.stack(df[f"{target}__grid"].to_list())
        cond_mean = qm.yards_mean(grid)
    return compose.compose_mean(
        df["p_active"].to_numpy(), df["p_used_given_active"].to_numpy(), cond_mean,
        _notused_term(df, target, mean=True),
    )


def mae_rmse_table(df: pl.DataFrame, target: str, group_cols: list[str]) -> pl.DataFrame:
    pred = point_estimate(df, target)
    actual = df[target].to_numpy()
    baseline = df[f"{target}_baseline"].to_numpy()
    scored = df.select(group_cols).with_columns(
        [
            pl.Series("abs_err_model", np.abs(actual - pred)),
            pl.Series("sq_err_model", (actual - pred) ** 2),
            pl.Series("abs_err_baseline", np.abs(actual - baseline)),
            pl.Series("sq_err_baseline", (actual - baseline) ** 2),
        ]
    )
    agg = scored.group_by(group_cols).agg(
        [
            pl.len().alias("n"),
            pl.col("abs_err_model").mean().alias("mae_model"),
            pl.col("sq_err_model").mean().sqrt().alias("rmse_model"),
            pl.col("abs_err_baseline").mean().alias("mae_baseline"),
            pl.col("sq_err_baseline").mean().sqrt().alias("rmse_baseline"),
        ]
    )
    return agg.sort(group_cols)


# --------------------------------------------------------------------------------
# P(active) calibrated separately (reuses the `signals` table's own walk-forward
# output — independently re-derived from raw player_stats/snap_counts here, not
# trusted from the stored p_active column's own claim about itself).
# --------------------------------------------------------------------------------

_ACTIVE_LABEL_SQL = """
WITH xwalk AS (SELECT gsis_id, pfr_id FROM players WHERE pfr_id IS NOT NULL),
sc AS (
    SELECT x.gsis_id, s.season, s.week,
           MAX(CASE WHEN s.offense_snaps > 0 THEN 1 ELSE 0 END) AS label_active
    FROM snap_counts s
    JOIN xwalk x ON x.pfr_id = s.pfr_player_id
    GROUP BY x.gsis_id, s.season, s.week
)
SELECT
    a.season, a.week, a.player_id, f.position, a.p_active,
    COALESCE(sc.label_active, 0) AS label_active
FROM signals a
JOIN features f ON f.season = a.season AND f.week = a.week AND f.player_id = a.player_id
LEFT JOIN sc ON sc.gsis_id = a.player_id AND sc.season = a.season AND sc.week = a.week
WHERE a.signal_type = 'availability' AND a.season >= 2017
"""


def active_calibration(con: duckdb.DuckDBPyConnection) -> dict:
    """P(active) reliability, independently re-derived: the ground-truth label is
    recomputed here directly from ``snap_counts`` (not read back from anything Phase 2
    already computed), joined to the ``signals`` table's ``p_active`` and the
    ``features`` table only for ``position``. Split QB vs RB/WR/TE per D-0019/D-0020."""
    df = con.sql(_ACTIVE_LABEL_SQL).pl()
    groups = {"QB": ("QB",), "RB_WR_TE": ("RB", "WR", "TE")}
    out: dict[str, list[dict]] = {}
    for name, positions in groups.items():
        g = df.filter(pl.col("position").is_in(list(positions)))
        out[name] = _decile_table(g["p_active"].to_numpy(), g["label_active"].to_numpy())
    overall_brier = float(np.mean((df["p_active"].to_numpy() - df["label_active"].to_numpy()) ** 2))
    return {"by_group": out, "n": df.height, "brier_pooled_informational_only": overall_brier}


# --------------------------------------------------------------------------------
# Leakage audit — re-run fresh, adversarial to Phase 3's own D-0022 self-check
# --------------------------------------------------------------------------------


def leakage_audit(con: duckdb.DuckDBPyConnection) -> dict:
    checks: dict[str, dict] = {}

    # 1. Off-by-one re-derivation: target_share_L1 rebuilt independently from the full
    # rostered population (rosters_weekly ACT/INA, REG, QB/RB/WR/TE — the same
    # population opportunity.py uses), zero-filling target_share for a rostered week
    # with no player_stats row (a genuine 0 per opportunity.py's own documented rule,
    # not a missing observation — 26,929 such rows exist, and a first draft of this
    # check that skipped straight to player_stats rows without that zero-fill produced
    # a spurious 12.5% "mismatch" rate purely from mis-modeling the population, not
    # from any real off-by-one — recorded here as a caution about this check's own
    # construction, not the pipeline's). Compared row-by-row against the features
    # table's own column — a fresh instance of D-0022's check, not a re-read of it.
    raw = con.sql(
        """
        WITH population AS (
            SELECT DISTINCT season, week, gsis_id AS player_id
            FROM rosters_weekly
            WHERE position IN ('QB','RB','WR','TE') AND game_type = 'REG' AND status IN ('ACT','INA')
        )
        SELECT p.player_id, p.season, p.week, COALESCE(ps.target_share, 0.0) AS target_share
        FROM population p
        LEFT JOIN player_stats ps
            ON ps.player_id = p.player_id AND ps.season = p.season AND ps.week = p.week AND ps.season_type = 'REG'
        """
    ).pl().sort(["season", "week", "player_id"])  # chronological: B14
    raw = raw.with_columns((pl.col("season") * 100 + pl.col("week")).alias("game_order"))
    raw = raw.with_columns(pl.col("target_share").shift(1).over("player_id").alias("reconstructed_L1"))
    feat = con.sql("SELECT player_id, season, week, target_share_L1 FROM features").pl()
    cmp = feat.join(raw.select(["player_id", "season", "week", "reconstructed_L1"]), on=["player_id", "season", "week"], how="left")
    cmp = cmp.with_columns((pl.col("target_share_L1") - pl.col("reconstructed_L1")).abs().alias("diff"))
    mismatches = cmp.filter((pl.col("diff") > 1e-6) | (pl.col("target_share_L1").is_null() != pl.col("reconstructed_L1").is_null()))
    checks["target_share_L1_reconstruction"] = {
        "n_rows": cmp.height, "n_mismatches": mismatches.height,
        "note": "feature-table window vs a fresh shift(1) reconstruction from the same rostered "
                "population, zero-filled for a stat-less rostered week. Non-zero count expected at "
                "the ~1-in-8,000 rate D-0025 documents (features table's '_L1 = most recent prior "
                "row in population', not calendar N-1); anything far above that rate is a live "
                "off-by-one, not a population-definition mismatch.",
    }

    # 2. observed_at < kickoff, every signals row, re-checked directly (not trusted from
    # safe_observed_at's own docstring claim).
    kickoff_violation = con.sql(
        """
        WITH kickoffs AS (
            SELECT season, week, home_team AS team,
                   (CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00')) AT TIME ZONE 'America/New_York' AS kickoff
            FROM schedules
            UNION ALL
            SELECT season, week, away_team AS team,
                   (CAST(gameday AS DATE) + COALESCE(TRY_CAST(gametime AS TIME), TIME '13:00:00')) AT TIME ZONE 'America/New_York' AS kickoff
            FROM schedules
        )
        SELECT COUNT(*) AS n_violations
        FROM signals s
        JOIN rosters_weekly r ON r.gsis_id = s.player_id AND r.season = s.season AND r.week = s.week
        JOIN kickoffs k ON k.season = s.season AND k.week = s.week AND k.team = r.team
        WHERE s.observed_at >= k.kickoff
        """
    ).fetchone()[0]
    checks["observed_at_before_kickoff"] = {"n_violations": int(kickoff_violation), "note": "signals joined to each row's own team kickoff; any observed_at >= kickoff is a violation."}

    # 3. p_used_given_active missingness vs. outcome (D-0027's exact regression test,
    # re-run on the current signals table, not assumed fixed).
    null_check = con.sql(
        """
        SELECT
            CASE WHEN f.touches_proxy > 0 THEN 'played' ELSE 'did_not_play' END AS played,
            COUNT(*) AS n,
            SUM(CASE WHEN f.p_used_given_active IS NULL THEN 1 ELSE 0 END) AS n_null
        FROM (
            SELECT feat.*, COALESCE(ps.targets,0) + COALESCE(ps.carries,0) AS touches_proxy
            FROM features feat
            LEFT JOIN player_stats ps ON ps.player_id = feat.player_id AND ps.season = feat.season
                AND ps.week = feat.week AND ps.season_type = 'REG'
        ) f
        GROUP BY 1
        """
    ).pl()
    checks["p_used_given_active_nullness_vs_outcome"] = null_check.to_dicts()

    # 4. Same-week correlation smell test, re-run fresh on the current feature set
    # (D-0022's numbers, recomputed rather than cited).
    numeric_cols = list(ds.NUMERIC_FEATURES)
    corr_df = con.sql(
        f"""
        SELECT {', '.join(numeric_cols)},
               COALESCE(ps.rushing_yards,0) + COALESCE(ps.receiving_yards,0) AS same_week_outcome
        FROM features f
        LEFT JOIN player_stats ps ON ps.player_id = f.player_id AND ps.season = f.season
            AND ps.week = f.week AND ps.season_type = 'REG'
        """
    ).pl()
    corrs = []
    y = corr_df["same_week_outcome"].to_numpy()
    for c in numeric_cols:
        x = corr_df[c].to_numpy()
        mask = ~np.isnan(x)
        if mask.sum() < 100:
            continue
        r = float(np.corrcoef(x[mask], y[mask])[0, 1])
        corrs.append({"feature": c, "same_week_corr": r})
    corrs.sort(key=lambda r: abs(r["same_week_corr"]), reverse=True)
    checks["same_week_correlation_smell_test"] = corrs[:10]

    # 5. opp_pos_rank_L4 — confirm it never uses a game not yet played (spot check:
    # week-4 rank for a defense must be built from <= 3 prior games).
    opp_rank_check = con.sql(
        """
        SELECT season, week, opponent_team, position, opp_pos_rank_L4
        FROM features
        WHERE week = 4 AND opp_pos_rank_L4 IS NOT NULL
        LIMIT 5
        """
    ).pl()
    checks["opp_pos_rank_L4_week4_spot_check"] = {
        "note": "week-4 rows with a non-null rank exist only because a trailing L4 window with "
                "min 1-3 prior games is allowed by construction (ROWS BETWEEN 4 PRECEDING AND 1 "
                "PRECEDING) — informational, not a pass/fail.",
        "sample": opp_rank_check.head(5).to_dicts(),
    }

    return checks


# --------------------------------------------------------------------------------
# Segment breakouts — pre-registered: position, week-of-season, projection magnitude.
# Anything beyond these three is exploratory and must be labeled as such by the
# caller/report, per the ~96-cell / alpha=0.05 / ~5-false-positives discipline.
# --------------------------------------------------------------------------------


def segment_by_week_bucket(df: pl.DataFrame, target: str) -> list[dict]:
    pred = point_estimate(df, target)
    actual = df[target].to_numpy()
    baseline = df[f"{target}_baseline"].to_numpy()
    rows = []
    for label, week_range in WEEK_BUCKETS:
        mask = df["week"].to_numpy()
        sel = np.isin(mask, list(week_range))
        if sel.sum() == 0:
            continue
        rows.append(
            {
                "week_bucket": label, "n": int(sel.sum()),
                "mae_model": float(np.mean(np.abs(actual[sel] - pred[sel]))),
                "mae_baseline": float(np.mean(np.abs(actual[sel] - baseline[sel]))),
            }
        )
    return rows


def segment_by_magnitude(df: pl.DataFrame, target: str) -> list[dict]:
    """Terciles of the model's own predicted composed mean — "great aggregate, awful
    on low-volume players" is the specific failure mode this exists to catch (skill
    doc, common failure modes)."""
    pred = point_estimate(df, target)
    actual = df[target].to_numpy()
    baseline = df[f"{target}_baseline"].to_numpy()
    edges = np.quantile(pred, [1 / 3, 2 / 3])
    bucket = np.digitize(pred, edges)  # 0=low, 1=mid, 2=high
    labels = ["low projection (bottom third)", "mid projection", "high projection (top third)"]
    rows = []
    for b, label in enumerate(labels):
        sel = bucket == b
        if sel.sum() == 0:
            continue
        rows.append(
            {
                "magnitude_bucket": label, "n": int(sel.sum()),
                "pred_range": [float(pred[sel].min()), float(pred[sel].max())],
                "mae_model": float(np.mean(np.abs(actual[sel] - pred[sel]))),
                "mae_baseline": float(np.mean(np.abs(actual[sel] - baseline[sel]))),
            }
        )
    return rows


def segment_by_position(df: pl.DataFrame, target: str) -> list[dict]:
    pred = point_estimate(df, target)
    actual = df[target].to_numpy()
    baseline = df[f"{target}_baseline"].to_numpy()
    scored = df.select(["position"]).with_columns(
        [
            pl.Series("abs_err_model", np.abs(actual - pred)),
            pl.Series("abs_err_baseline", np.abs(actual - baseline)),
        ]
    )
    agg = scored.group_by("position").agg(
        [pl.len().alias("n"), pl.col("abs_err_model").mean().alias("mae_model"), pl.col("abs_err_baseline").mean().alias("mae_baseline")]
    )
    return agg.sort("position").to_dicts()


# --------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------


def _score_target(df: pl.DataFrame, target: str, survival_fn) -> dict:
    """The headline-metric block (interval coverage, dense threshold calibration,
    worst cells) for one target, computed with whichever survival function is passed
    — ``composed_survival`` (raw) or ``composed_survival_calibrated`` bound to a
    walk-forward-safe ``calibrators_by_season``. Called twice per target by
    ``score_dense_walk_forward`` so raw and calibrated are always reported side by
    side, never one without the other."""
    cov = interval_coverage(df, target, survival_fn=survival_fn)
    hit = cov["hit"]
    p10_zero = cov["p10_is_zero"]
    cov_lo, cov_hi = wilson_ci(int(hit.sum()), len(hit))

    # Two-sided-only subset: rows where p10 > 0, i.e. the band is genuinely central
    # rather than degenerating to "is actual <= p90" — see interval_coverage's
    # docstring. This is the honest test of the 80% central claim; the pooled number
    # is reported too but is not, by itself, that test whenever p10_is_zero is common.
    two_sided_mask = ~p10_zero
    n_two_sided = int(two_sided_mask.sum())
    if n_two_sided > 0:
        k_two_sided = int(hit[two_sided_mask].sum())
        ts_lo, ts_hi = wilson_ci(k_two_sided, n_two_sided)
        two_sided_coverage = {
            "n": n_two_sided, "coverage": k_two_sided / n_two_sided,
            "ci_lo_95": ts_lo, "ci_hi_95": ts_hi,
            "frac_of_population": n_two_sided / len(hit),
        }
    else:
        two_sided_coverage = {"n": 0, "coverage": float("nan"), "ci_lo_95": float("nan"), "ci_hi_95": float("nan"), "frac_of_population": 0.0}

    pos_series = df["position"].to_numpy()
    coverage_by_position = []
    for grp_name, positions in POSITION_GROUPS[target].items():
        sel = np.isin(pos_series, positions)
        if sel.sum() == 0:
            continue
        k, n = int(hit[sel].sum()), int(sel.sum())
        lo_ci, hi_ci = wilson_ci(k, n)
        frac_p10_zero = float(p10_zero[sel].mean())
        coverage_by_position.append({"position_group": grp_name, "n": n, "coverage": k / n, "ci_lo_95": lo_ci, "ci_hi_95": hi_ci, "frac_p10_zero": frac_p10_zero})

    threshold_cal = threshold_calibration(df, target, survival_fn=survival_fn)
    worst_cells = worst_calibration_cells(threshold_cal, target)

    return {
        "interval_coverage_pooled": {
            "n": len(hit), "coverage": float(hit.mean()), "ci_lo_95": cov_lo, "ci_hi_95": cov_hi,
            "target_coverage": 0.80, "frac_p10_zero": float(p10_zero.mean()),
        },
        "interval_coverage_two_sided_subset": two_sided_coverage,
        "interval_coverage_by_position": coverage_by_position,
        "threshold_calibration": threshold_cal,
        "worst_calibration_cells": worst_cells[:15],
    }


def score_dense_walk_forward(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> dict:
    """Everything past the walk-forward fit itself — split out from ``run_full_report``
    so the (expensive, ~170-booster) fit and the (cheap, pure post-processing) scoring
    can be run separately, e.g. to iterate on the scoring/reporting logic without
    re-fitting. ``run_full_report`` is the production entry point and always does both.

    ## Raw vs. calibrated — why both, always

    orchestrator ruling, 2026-09-21: the gate must score the same probabilities
    ``Predictor.predict_over`` actually serves, i.e. run through the position-group
    walk-forward calibrator Phase 4 added on top of the composed ``P(X > t)``. Scoring
    only the raw composed probability (this module's original Phase 5 pass) measures a
    quantity production no longer serves, and a bug in the calibration layer itself
    would be invisible to a raw-only gate. So: every headline metric is computed twice,
    once raw (``composed_survival``) and once calibrated
    (``composed_survival_calibrated``, using this module's own walk-forward-safe
    per-season calibrators from ``fit_walk_forward_calibrators`` — never the
    production calibrator, which is fit on the full pool and would be leakage here).
    MAE/RMSE and the position/week/magnitude segment breakouts are **not** recomputed
    calibrated — calibration is a transform of ``P(X > t)``, it has no effect on the
    point estimate ``E[X]`` those metrics are built from, so recomputing them would
    just reproduce the raw numbers under a different label."""
    seasons_scored = sorted(df["season"].unique().to_list())

    result: dict = {"seasons_scored": seasons_scored, "n_rows_scored": df.height, "targets": {}}

    logger.info("Phase 5: fitting walk-forward-safe calibrators (independent re-derivation of the calibration layer)")
    calibrators_by_season = fit_walk_forward_calibrators(df)

    def calibrated_survival_fn(d: pl.DataFrame, t: str, thr) -> np.ndarray:
        return composed_survival_calibrated(d, t, thr, calibrators_by_season)

    for target in ALL_TARGETS:
        logger.info("Phase 5: scoring %s (raw + calibrated)", target)
        raw_block = _score_target(df, target, composed_survival)
        calibrated_block = _score_target(df, target, calibrated_survival_fn)

        mae_by_season = mae_rmse_table(df, target, ["season"]).to_dicts()
        mae_pooled_df = mae_rmse_table(df.with_columns(pl.lit("pooled").alias("_k")), target, ["_k"])
        mae_pooled = mae_pooled_df.to_dicts()[0] if mae_pooled_df.height else {}

        result["targets"][target] = {
            "raw": raw_block,
            "calibrated": calibrated_block,
            # unaffected by calibration (see docstring) — reported once, not duplicated
            "mae_rmse_by_season": mae_by_season,
            "mae_rmse_pooled": mae_pooled,
            "segment_by_position": segment_by_position(df, target),
            "segment_by_week_bucket": segment_by_week_bucket(df, target),
            "segment_by_magnitude": segment_by_magnitude(df, target),
        }

    logger.info("Phase 5: degenerate-calibrator audit (walk-forward-fit and production)")
    final_walk_forward_calibrators = calibrators_by_season.get(seasons_scored[-1], {}) if seasons_scored else {}
    gate_final_pool = calibrators_by_season.get(FINAL_POOL, {})
    if dist_mod.MANIFEST_PATH.exists():
        predictor = dist_mod.Predictor.load()
        production_calibrators = predictor.calibrators
        result["production_calibrator_agreement"] = production_calibrator_agreement(gate_final_pool, production_calibrators)
        try:
            wiring_check = verify_production_calibration_wiring(con)
        except Exception as exc:  # noqa: BLE001 — a wiring-check failure is itself a finding, not a crash
            wiring_check = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        production_calibrators = {}
        wiring_check = {"error": "no trained artifacts at models/ — run 'gridiron train' first"}
        result["production_calibrator_agreement"] = {"error": "no trained artifacts", "agree": False}

    result["degenerate_calibrator_audit"] = {
        "walk_forward_final_season": detect_degenerate_calibrators(final_walk_forward_calibrators),
        "production_manifest": detect_degenerate_calibrators(production_calibrators),
    }

    logger.info("Phase 5: production calibration wiring check")
    result["production_wiring_check"] = wiring_check

    logger.info("Phase 5: P(active) calibration (independent re-derivation)")
    result["p_active_calibration"] = active_calibration(con)

    logger.info("Phase 5: leakage audit")
    result["leakage_audit"] = leakage_audit(con)

    return result


def run_full_report(con: duckdb.DuckDBPyConnection) -> dict:
    """Production entry point: fits the walk-forward (season-granular, retrains per
    season, ~170 LightGBM boosters) and scores it. See ``score_dense_walk_forward``
    for the scoring logic on its own."""
    logger.info("Phase 5: running independent dense walk-forward (season-granular, retrains per season)")
    df = run_dense_walk_forward(con)
    return score_dense_walk_forward(con, df)
