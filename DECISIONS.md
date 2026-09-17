# DECISIONS

Every ruling the orchestrator makes that a later reader could otherwise mistake for an accident.

Two kinds of entry live here:

- **Design rulings** — a choice between defensible options, recorded with the reason.
- **Overrides** — the orchestrator accepting, modifying, or rejecting a agent finding. Overrides
  of a *leakage* or *calibration* finding additionally carry into the generated report
  as a caveat, so results are never later read as clean when they are not.

Format: `D-NNNN`, newest at the bottom. Nothing is edited after the fact; a reversal is
a new entry that names the one it supersedes.

---

## D-0001 — Phase 0 writes no pipeline code

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** design ruling

Phase 0's deliverable is `contracts/observed_schemas.md` and nothing else. The
dispatched agent was instructed to use throwaway scripts for the pulls and to build no
loader module, though it may cache raw pulls to `data/raw/` as Parquet so Phase 1 does
not re-download ten seasons of play-by-play.

**Why:** Four claims in this repo's first draft were false, and each cost a phase to
discover. Code written before measurement encodes the assumption it was meant to test.
Separating the measurement pass from the build pass means the contracts are authored
from observation, and Phase 1 has something to be checked against.

---

## D-0002 — `fastapi` and `uvicorn` are leftovers, pending removal

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** design ruling

`pyproject.toml` lists `fastapi` and `uvicorn[standard]` as runtime dependencies. This
contradicts PROJECT.md, which states the project is CLI-only and that the server surface
was retired to `attic/`. They are unused.

**Ruling:** remove both. Deferred rather than done immediately because `uv run`
re-syncs the project environment, and a sync that drops packages while a agent is
executing in that venv could fail its run mid-pull. Removal happens at the Phase 0
close, once no agent is active.

---

## D-0003 — Contracts are authored from what Phase 0 observed, not from PROJECT.md

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** design ruling

`contracts/features.md`, `contracts/signals.md` and `contracts/lines.md` are written by
The orchestrator after `contracts/observed_schemas.md` returns, and they cite the observed values.
Where a PROJECT.md claim and a measured value disagree, the measured value wins and
PROJECT.md is corrected in the same pass, with the old claim recorded here.

**Why:** PROJECT.md's data table carries numbers from a pull dated 2026-09-17. Treating
those as inputs to the contracts rather than as claims to re-verify is how the previous
draft's false assertions propagated. The whole point of the phase is that the contract
descends from a measurement.

---

## D-0004 — Depth-chart position is excluded from the model (F1, high)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted with modification

**Finding:** `load_depth_charts` silently unions historical rows with a live tracker
feed. Verified independently by the orchestrator: 886,389 rows, **554,215 (62.5%) with null
`season`/`week`/`club_code`**, and the season-tagged historical portion **ends at 2024 —
zero 2025 rows**. The agent recommended either special-casing the live block or dropping
depth charts.

**Ruling: drop it from the model entirely**, which is stronger than either option
offered. Depth-chart position does not enter the feature table and is not a backtestable
signal. Role is inferred from *measured usage* — snap share, target share, carry share,
and their deltas — which is historically complete across 2016–2025.

**Why the stronger form:** the gap is not staleness, it is structural. The season we are
projecting has no historical depth-chart rows at all, so a feature built on it would be
trained on 2016–2024 and then unavailable at inference — the exact shape of failure where
a model reports calibration earned on inputs it will not have. The live block may
annotate the weekly report for a human reader, labeled live-only, on the same footing as
practice trajectory.

---

## D-0005 — Route participation is not buildable as specified (F2, high)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted

**Finding:** `participation.route` is a play-level field — the charted route of the pass
play's *target* — not a per-player "ran a route" flag. Verified independently by the orchestrator:
478,989 rows, zero duplicates on `(nflverse_game_id, play_id)`, one scalar `route` per
play, and `offense_players` is a flat 11-man list with no per-player route information.

**Ruling.** PLAN.md's Phase 3 plan lists "route participation" as a Tier-1
opportunity feature. It is not available from this source and the plan is corrected:

1. `route` is usable for route-*tree* features joined to the receiver, not as a
   participation rate.
2. An `offense_players`-on-dropbacks proxy is permitted as a secondary feature only, and
   must be named `pass_play_onfield_share` — never `route_share`. It cannot distinguish
   a blocking back from a split-wide receiver and the name must not imply it can.
3. `target_share` and `air_yards_share` — native to `load_player_stats`, complete
   2016–2025 — carry the load route share was meant to carry.
4. `load_ftn_charting` (2022+) is deferred to Phase 3 for evaluation. If it yields true
   route participation, it is a 2022+ feature and forces an era split. With only a few
   thousand meaningful player-weeks per season, **the default is not to split**; revisit
   only with a measured reason.

**Separately accepted:** the null→empty-string sentinel swap at 2022/2023 is an encoding
change, not data becoming available (null+empty "uninformative" is 61–64% before and
57.5–58.4% after; real-route rate moves ~37%→~42%). Any cross-era computation normalizes
`""` → null first.

---

## D-0006 — Live-only signals are excluded from all backtest claims (F3 context)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** design ruling

Phase 0 confirmed by measurement that `load_injuries` carries one row per
`(season, week, gsis_id)` (4 exceptions in 55,556) with the final Friday designation,
and that `date_modified` clusters in a ~10-minute batch-write window per team-week. **No
Wed→Thu→Fri trajectory is reconstructible.**

Trajectory and role-change signals may be built for live use, flagged
`backtestable = false`, and are excluded from every calibration number and every
backtest claim. They may inform what a human reads; they may not inform a number
presented as validated.

---

## D-0007 — Wind is never imputed; missingness is a feature (F4, medium)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted, scope widened

**Finding:** genuine outdoor-game wind missingness is **46.0% in 2022 and 20.6% in
2023**, against ~1–5% elsewhere. PROJECT.md cites only the 2024 figure (5 gaps in 187
outdoor games), which is the good case quoted as if typical. The agent recommended
documenting per-season.

**Ruling:** documenting is necessary but not sufficient. Wind is carried with a
mandatory `wind_is_missing` companion indicator and is **never filled**. Imputing 0
tells the model "calm" on days that may have been the windiest of the season, and wind is
the weather variable that actually moves passing production — so the naive fill is not
merely lossy, it is anti-correlated with the truth on exactly the games that matter.

---

## D-0008 — Silent-empty vs. raising loaders (F5, low)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted

PROJECT.md's "`load_snap_counts` starts ~2013, returns 0 rows not an error for earlier
seasons" is imprecise. Measured: **2012 returns `(0, 16)` silently; 2009–2011 raise
`ValueError`.** The failure mode differs by year.

No code impact beyond what was already required: Phase 1 asserts expected row counts per
season and an empty result raises rather than producing an empty table. Recorded because
the distinction matters to anyone reading the assertion later.

---

## D-0009 — Explicit dtype casts at view registration (F6, medium)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted

`injuries.season`/`week` are `Float64`; `ff_opportunity.season` is `String`; every other
table uses `Int32`. Phase 1 casts explicitly at the warehouse view layer.

**Why it earns an entry:** a dtype mismatch on a join key does not error, it returns
zero rows. The availability join is `injuries` → feature table; if it silently empties,
`p_active` goes uniform, the zero spike stops being explained, and every aggregate metric
still looks plausible. Implicit coercion is not acceptable on this particular join.

---

## D-0010 — Crosswalk assertions, including one the agent did not report (F7, low)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted, plus the orchestrator addition

**Accepted:** `rosters.gsis_id` has 15.7% of unique IDs absent from `load_players`,
concentrated in `status='CUT'` players who never recorded a stat. Immaterial —
`player_stats.player_id` crosswalks at 100%. No action.

**The orchestrator addition, found in review and not in the agent's report:** `load_snap_counts`
keys on **`pfr_player_id`, not `gsis_id`.** It resolves through `players.pfr_id` at
**99.92%** — 116 unmatched rows of 101,426 with offensive snaps.

Phase 1 **asserts that rate and fails loudly if it degrades.** Snap share is a Tier-1
feature; a silent join drop there would hollow out the model while every aggregate
metric continued to look healthy. This is the failure class the whole project is built
to avoid, and it was one unasserted join away.

---

## D-0011 — Schedules odds nulls (F8, low)

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** override — accepted

PROJECT.md's "0.0% null 2016–2025" is true for `spread_line` and `total_line` but not for
moneylines and odds: one 2017 game (`2017_04_CHI_GB`) has all four null. Immaterial —
environment features use spread and total only, and Phase 6 de-vigs posted *prop* prices,
not schedule odds. Corrected in PROJECT.md for accuracy.

---

## D-0012 — Phase 0 is closed; Phase 1 is not started

**Date:** 2026-09-17 · **Phase:** 0 · **Type:** design ruling

All eight findings ruled. Contracts authored from observed values. Six false or
imprecise claims corrected in PROJECT.md, each recorded above or in the correction block
there.

Per the kickoff instruction, the orchestrator **holds here** rather than continuing into
Phase 1. No leakage or calibration finding was overridden in this phase, so no caveat
propagates into a downstream report.
