"""Per-player detail: track record, usage, why the projection, and a summary.

## Why the track record is out-of-sample only

The panel shows what the model said **before** each game, from a fit that never saw that
season — read from ``data/derived/oos_predictions.parquet``, written by ``gridiron
train``. Using the current model's own numbers for weeks it trained on would be
self-marking, and those rows would flatter it by construction while reading exactly like
a track record. So the table is sparse early in a season and grows a row every week.

This is PROJECT.md's rule applied per player: a tool asking you to depart from a number
should show how often that has worked.

## Why the summary is generated, not written by a model

PROJECT.md forbids paid or hosted LLM calls in the pipeline and requires it to work
without a local model. The summary is therefore assembled from the same numbers shown
beside it — deterministic, reproducible, and incapable of inventing a detail. Where
Ollama is available it may rephrase; it may never add a fact.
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


#: Columns the track record cannot be built without.
_REQUIRED_OOS_COLUMNS = {"season", "week", "player_id", "target", "cond_pred", "actual"}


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
    """Out-of-sample rows for this player, **restricted to games actually played**.

    ``played_weeks`` is not optional in spirit. Without it the table happily shows an
    unplayed week as ``projected 84.5, actual 0.0, error -84.5`` — which reads as a
    catastrophic miss when the game has simply not kicked off, and drags the summary's
    average error with it. An upcoming week has no outcome; it is not a zero.
    """
    if oos.height == 0:
        return pl.DataFrame()
    out = oos.filter((pl.col("player_id") == player_id) & (pl.col("season") == season))
    if played_weeks is not None:
        out = out.filter(pl.col("week").is_in(sorted(played_weeks)))

    # The stored `actual` is frozen at train time, so a game that finished afterwards is
    # recorded as 0.0 — indistinguishable from a genuine zero. Measured 2026-09-28: 531
    # of 981 week-3 rows (54.1%) carried a placeholder zero against a real outcome, and
    # Justin Jefferson's panel read "projected 77.4, actual 0.0, error -77.4" for a game
    # in which he caught 2 for 32.
    #
    # The prediction is the precious frozen artifact -- it is the out-of-sample evidence.
    # The outcome is a fact sitting in the warehouse and must be read live, never trusted
    # from a snapshot. Re-joining here makes the panel correct regardless of when the
    # model was last trained, which matters because nothing chains train to report.
    if live_actuals is not None and live_actuals.height:
        out = (
            out.drop("actual")
            .join(live_actuals, on=["player_id", "week", "target"], how="left")
            .drop_nulls(subset=["actual"])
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
        errs = (record["cond_pred"] - record["actual"]).abs()
        parts.append(
            f"Across {record.height} out-of-sample week(s) the model has missed by "
            f"{errs.mean():.1f} on average."
        )
    else:
        parts.append("No out-of-sample track record yet this season.")

    return f"<b>{_esc(name)}.</b> " + " ".join(parts)


def render_track_record(record: pl.DataFrame) -> str:
    if record.height == 0:
        return (
            "<p class='muted'>No out-of-sample weeks yet. This table fills in as the "
            "season runs — it only ever shows weeks the model predicted <i>before</i> "
            "the game, from a fit that never saw them.</p>"
        )
    rows = []
    for r in record.iter_rows(named=True):
        pred, actual = float(r["cond_pred"]), float(r["actual"])
        err = actual - pred
        cls = "gap-ok" if abs(err) <= max(0.15 * max(pred, 1), 1) else "gap-warn"
        rows.append(
            f"<tr><td class='left'>{_esc(_TARGET_LABEL.get(r['target'], r['target']))}</td>"
            f"<td>{int(r['week'])}</td><td>{pred:.1f}</td><td>{actual:.1f}</td>"
            f"<td class='{cls}'>{err:+.1f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Target</th><th>Wk</th><th>Projected</th>"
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
