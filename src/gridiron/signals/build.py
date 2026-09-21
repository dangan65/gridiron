"""Orchestrates every signal type into one Parquet-backed ``signals`` archive.

Season-scoped signal types (``availability``, ``usage_given_active``,
``beneficiary``) are written one file per season at
``data/derived/signals/{season}.parquet``, matching the warehouse's existing
season-partition convention. Every row's ``signal_id`` is a deterministic hash of its
natural key (see ``schema.signal_id``), so re-running the build for a season overwrites
that season's file with identical content rather than accumulating duplicates —
idempotent the same way ``ingest.nflverse`` is.

``role_change`` is live-only (D-0006's sibling ruling — RSS has no history) and has no
season/week to partition on; it is written once to
``data/derived/signals/role_change_live.parquet``, rebuilt in full from the current news
archive on every run.

If Ollama is unavailable, role-change building degrades to rules-only and says so in
the summary; if it fails outright for any other reason, the whole run still completes
with the season-scoped signal types populated — a broken live-only source never blocks
the backtestable core of this phase.
"""

from __future__ import annotations

import logging

import polars as pl

from gridiron.ingest import warehouse as warehouse_mod
from gridiron.paths import SIGNALS_DIR
from gridiron.signals import availability, beneficiary, role_change, usage
from gridiron.signals.schema import empty_frame

logger = logging.getLogger("gridiron.signals.build")


def build_signals(seasons: list[int], con=None) -> dict:
    own_con = con is None
    if own_con:
        con = warehouse_mod.open_warehouse()

    try:
        avail_rows, avail_reliability, avail_measured = availability.build_availability_rows(con, seasons)
        usage_rows, usage_reliability, usage_measured = usage.build_usage_rows(con, seasons)
        beneficiary_rows = beneficiary.build_beneficiary_rows(con, seasons)

        try:
            role_rows, role_summary = role_change.build_role_change_rows(con)
        except Exception as exc:  # noqa: BLE001 — a broken live-only source never blocks the core
            logger.warning("role_change build failed, continuing without it: %s", exc)
            role_rows = empty_frame()
            role_summary = {"error": str(exc)}

        season_scoped = pl.concat([avail_rows, usage_rows, beneficiary_rows], how="vertical_relaxed")

        SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
        per_season_counts: dict[int, int] = {}
        for s in seasons:
            season_df = season_scoped.filter(pl.col("season") == s)
            path = SIGNALS_DIR / f"{s}.parquet"
            season_df.write_parquet(path)
            per_season_counts[s] = season_df.height

        role_path = SIGNALS_DIR / "role_change_live.parquet"
        role_rows.write_parquet(role_path)

        warehouse_mod.register_views(con)

        return {
            "seasons": seasons,
            "per_season_row_counts": per_season_counts,
            "availability": {
                "n_rows": avail_rows.height,
                # split by position group (QB vs RB/WR/TE) — pooling concealed a
                # 32pp miss in a QB bin during the orchestrator's independent review; every
                # reliability curve from this phase is reported split, never pooled.
                "reliability_raw": {g: df.to_dicts() for g, df in avail_reliability["raw"].items()},
                "reliability_calibrated": {g: df.to_dicts() for g, df in avail_reliability["calibrated"].items()},
                "calibration_choice": avail_reliability["calibration_choice"],
                "calibration_diagnostics": avail_reliability["calibration_diagnostics"],
                "measured_active_rate_by_status": avail_measured.to_dicts(),
            },
            "usage_given_active": {
                "n_rows": usage_rows.height,
                # full-population scoring (2026-09-21 fix), split by position group.
                "reliability": {g: df.to_dicts() for g, df in usage_reliability.items()},
                "measured_used_rate": usage_measured.to_dicts(),
            },
            "beneficiary": {"n_rows": beneficiary_rows.height},
            "role_change": {"n_rows": role_rows.height, **role_summary},
        }
    finally:
        if own_con:
            con.close()
