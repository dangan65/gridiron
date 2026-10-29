"""Per-player detail: track record, usage, why the projection, and a summary.

## What the track record grades (AUDIT.md M1/E2/E4/E8, 2026-10-15)

Two sources, never mixed, always labelled:

- **Forward log** (preferred) — ``data/derived/forward_log.parquet``, appended by
  ``gridiron report`` for every player whose game had not kicked off when the board was
  built. This is what the *served* model said before the game: the genuine forward test.
- **Walk-forward backtest** (fallback) — ``data/derived/oos_predictions.parquet``,
  written by ``gridiron train``: what a fit on strictly earlier seasons said. Honest out
  of sample, but a different model from the one serving the board, and retroactive.

The prediction graded is ``E[X | he plays]`` (``active_pred``), against the realized
outcome read live from the warehouse, for weeks he recorded a stat line. A week he did
not play is not a miss. Before 2026-10-15 the panel graded ``E[X | 3+ touches]`` against
every week including low-usage ones (43% of 2026 rows), and averaged the miss across
targets with different units (yards and catches), understating WR misses ~2.6x.

## Why the summary is generated, not written by a model

PROJECT.md forbids paid or hosted LLM calls in the pipeline and requires it to work
without a local model. The summary is assembled from the same numbers shown beside it —
deterministic, reproducible, and incapable of inventing a detail.
"""

from __future__ import annotations

import html

import numpy as np
import polars as pl

_TARGET_LABEL = {
    "receiving_yards": "Rec yds",
    "rushing_yards": "Rush yds",
    "receptions": "Rec",
}


def _esc(x: object) -> str:
    return html.escape(str(x))


#: Columns the track record cannot be built without. ``active_pred`` (E[X | he plays])
#: is preferred; files written before 2026-10-15 carry only ``cond_pred``.
_REQUIRED_OOS_COLUMNS = {"season", "week", "player_id", "target"}
_PRED_COLUMNS = ("active_pred", "cond_pred")


class OOSSchemaError(RuntimeError):
    """The out-of-sample file exists but is missing columns the panel needs."""


def load_oos(path) -> pl.DataFrame:
    """Out-of-sample predictions, or an empty frame when training hasn't written them.

    A **missing file** is fine — the panel says there is no track record yet. A file that
    exists but lacks required columns **raises**, because the first version of this
    returned an empty frame in that case and the board rendered 453 empty track-record
    tables with no error anywhere. `player_id` had simply never been written. Silence is
    the failure mode this project keeps producing; an exception is cheaper than a page
    that looks fine and says nothing.
    """
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(path)
    if df.height == 0:
        return df
    missing = _REQUIRED_OOS_COLUMNS - set(df.columns)
    if not any(c in df.columns for c in _PRED_COLUMNS):
        missing = missing | {"active_pred"}
    if missing:
        raise OOSSchemaError(
            f"{path} is missing {sorted(missing)} — re-run `gridiron train` to rewrite it. "
            f"Present: {sorted(df.columns)}"
        )
    return df


def track_record(
    oos: pl.DataFrame,
    player_id: str,
    season: int,
    played_weeks: set[int] | None = None,
    live_actuals: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Rows ``(target, week, pred, actual)`` for this player's **completed** games.

    ``played_weeks`` drops games not yet final. The outcome always comes from
    ``live_actuals`` (read fresh from the warehouse); the stored ``actual`` in an
    artifact is never used — it was frozen at write time, and with no live outcomes the
    answer is "no record", not the frozen value (the d22a0e8 bug, re-opened by an empty
    frame — AUDIT.md E4). A week with no stat line (inactive) is dropped, not scored.
    """
    if oos.height == 0 or live_actuals is None or live_actuals.height == 0:
        return pl.DataFrame()
    pred_col = next(c for c in _PRED_COLUMNS if c in oos.columns)
    out = oos.filter((pl.col("player_id") == player_id) & (pl.col("season") == season))
    if played_weeks is not None:
        out = out.filter(pl.col("week").is_in(sorted(played_weeks)))
    out = (
        out.select(["player_id", "week", "target", pl.col(pred_col).alias("pred")])
        .join(live_actuals, on=["player_id", "week", "target"], how="inner")
    )
    return out.sort(["target", "week"])


def load_live_actuals(con, season: int) -> pl.DataFrame:
    """Realized outcomes for the season, long-form, read fresh from the warehouse."""
    wide = con.execute(
        """
        SELECT player_id, week,
               COALESCE(rushing_yards, 0.0)   AS rushing_yards,
               COALESCE(receiving_yards, 0.0) AS receiving_yards,
               COALESCE(receptions, 0.0)      AS receptions
        FROM player_stats WHERE season = ? AND season_type = 'REG'
        """,
        [season],
    ).pl()
    if wide.height == 0:
        return pl.DataFrame()
    return wide.unpivot(
        index=["player_id", "week"],
        on=["rushing_yards", "receiving_yards", "receptions"],
        variable_name="target",
        value_name="actual",
    ).with_columns(pl.col("actual").cast(pl.Float64))


def _trend_arrow(delta: float | None) -> str:
    if delta is None or np.isnan(delta):
        return ""
    if delta > 0.03:
        return " <span style='color:#1a7a1a'>&#9650;</span>"
    if delta < -0.03:
        return " <span style='color:#b30000'>&#9660;</span>"
    return " <span style='color:#999'>&#9644;</span>"


def usage_summary(row: dict) -> str:
    """Key usage numbers with a trend marker on the 1-vs-3-week delta.

    The delta is the signal: a 62% snap share means one thing rising and another
    falling, which is why every share feature in this project ships with its delta.
    """
    def pct(v):
        return "—" if v is None else f"{float(v) * 100:.0f}%"

    bits = [
        f"<b>Snap share</b> {pct(row.get('snap_share_L3'))}{_trend_arrow(row.get('snap_share_d3'))}",
        f"<b>Target share</b> {pct(row.get('target_share_L3'))}{_trend_arrow(row.get('target_share_d3'))}",
        f"<b>Carry share</b> {pct(row.get('carry_share_L3'))}{_trend_arrow(row.get('carry_share_d3'))}",
        f"<b>P(active)</b> {pct(row.get('p_active'))}",
        f"<b>P(used | active)</b> {pct(row.get('p_used_given_active'))}",
    ]
    rz = row.get("rz20_touches_L3")
    if rz is not None:
        bits.append(f"<b>Red-zone touches</b> {float(rz):.1f}/gm")
    return " &nbsp;·&nbsp; ".join(bits)


def generate_summary(row: dict, record: pl.DataFrame) -> str:
    """A plain-language read assembled from the numbers on the panel.

    Every clause is traceable to a displayed value. Nothing here is inferred beyond
    thresholding a number, which is the point: a sentence that cannot be checked against
    the table above it has no business on the page.
    """
    name = row.get("display_name") or "This player"
    parts: list[str] = []

    p_act = row.get("p_active")
    p_use = row.get("p_used_given_active")
    if p_act is not None and p_use is not None:
        if float(p_act) > 0.9 and float(p_use) > 0.7:
            parts.append("Expected to play and to be used.")
        elif float(p_act) > 0.9:
            parts.append(
                f"Expected to play, but usage is uncertain "
                f"({float(p_use) * 100:.0f}% chance of a meaningful role)."
            )
        else:
            parts.append(f"Availability is the main question ({float(p_act) * 100:.0f}% to play).")

    d = row.get("target_share_d3")
    if d is not None and not np.isnan(float(d)):
        if float(d) > 0.03:
            parts.append(f"Target share is trending up ({float(d) * 100:+.0f}pts vs his 3-week rate).")
        elif float(d) < -0.03:
            parts.append(f"Target share is trending down ({float(d) * 100:+.0f}pts vs his 3-week rate).")

    dc = row.get("carry_share_d3")
    if dc is not None and not np.isnan(float(dc)) and abs(float(dc)) > 0.05:
        direction = "up" if float(dc) > 0 else "down"
        parts.append(f"Carry share trending {direction} ({float(dc) * 100:+.0f}pts).")

    status = row.get("report_status")
    if status in ("Out", "Doubtful", "Questionable"):
        parts.append(f"Listed <b>{_esc(status)}</b> on the injury report.")

    if record.height:
        n_weeks = record["week"].n_unique()
        per_target = (
            record.with_columns((pl.col("pred") - pl.col("actual")).abs().alias("_err"))
            .group_by("target").agg(pl.col("_err").mean())
            .sort("target")
        )
        misses = ", ".join(
            f"{_TARGET_LABEL.get(r['target'], r['target'])} {r['_err']:.1f}"
            for r in per_target.iter_rows(named=True)
        )
        parts.append(f"Across {n_weeks} graded week(s), average miss if he plays: {misses}.")
    else:
        parts.append("No graded weeks yet this season.")

    return f"<b>{_esc(name)}.</b> " + " ".join(parts)


def render_track_record(record: pl.DataFrame) -> str:
    if record.height == 0:
        return (
            "<p class='muted'>No graded weeks yet. This table fills in as games finish — "
            "it only ever shows predictions made <i>before</i> the game.</p>"
        )
    rows = []
    for r in record.iter_rows(named=True):
        pred, actual = float(r["pred"]), float(r["actual"])
        err = actual - pred
        cls = "gap-ok" if abs(err) <= max(0.15 * max(pred, 1), 1) else "gap-warn"
        rows.append(
            f"<tr><td class='left'>{_esc(_TARGET_LABEL.get(r['target'], r['target']))}</td>"
            f"<td>{int(r['week'])}</td><td>{pred:.1f}</td><td>{actual:.1f}</td>"
            f"<td class='{cls}'>{err:+.1f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Target</th><th>Wk</th><th>If he plays</th>"
        "<th>Actual</th><th>Error</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_drivers(drivers: list[dict] | None) -> str:
    """Top SHAP contributions — the legible reason behind the number."""
    if not drivers:
        return ""
    # `explain_row` returns `shap_value`, not `shap`. Reading the wrong key with a
    # default of 0 rendered every driver as "+0.0" — a panel full of confident zeros.
    ranked = sorted(drivers, key=lambda d: -abs(float(d.get("shap_value", 0.0))))
    lis = "".join(
        f"<li>{_esc(d.get('feature'))} "
        f"<span class='src'>{float(d.get('shap_value', 0.0)):+.2f}</span></li>"
        for d in ranked[:6]
    )
    return f"<b>Why this projection</b><ul class='newslist'>{lis}</ul>"
