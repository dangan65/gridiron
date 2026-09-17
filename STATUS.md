# STATUS

Single source of truth for where the build is. The orchestrator maintains this; agents do not
edit it.

**Last updated:** 2026-09-17

---

## Current phase

**Phase 0 — Ground truth and contracts. COMPLETE.** Holding here per the kickoff
instruction. Phase 1 is not started.

---

## Phase ledger

| Phase | Name | State | Gate |
|---|---|---|---|
| 0 | Ground truth + contracts | **complete** | schemas observed, 4 questions answered with evidence |
| 1 | Ingest + warehouse | **next** | `make ingest-history` idempotent over 2016–2025 |
| 2 | Availability model | not started | calibrated `P(active)` + reliability curve |
| 3 | Features | not started | every column passes the as-of-kickoff test |
| 4 | Distributional models | not started | `P(X > t)` at arbitrary `t`, all three targets |
| 5 | **Calibration gate** | not started | reliability + coverage, 8+ seasons walk-forward |
| 6 | Lines + de-vig + EV | not started | ranked EV table from a pasted week |
| 7 | Report + weekly loop | not started | `make weekly` idempotent, `reports/week.html` |

Phase 5 is a hard gate. Nothing downstream of it runs on an uncalibrated model.

---

## Phase 0 — Definition of Done

PLAN.md requires: `contracts/observed_schemas.md` with real column names,
dtypes and per-season coverage from a real pull; all four questions answered with
evidence; then the orchestrator authors the three contracts and creates STATUS.md and DECISIONS.md.

| Requirement | State |
|---|---|
| `contracts/observed_schemas.md` from a live pull | **done** — 934 lines, 12 loaders verified via `inspect` |
| Q1 per-season coverage spans | **done** — 2012 silent-empty, 2009–2011 raise |
| Q2 route encoding change | **done** — sentinel swap, and the field is play-level |
| Q3 injuries timestamp semantics | **done** — no trajectory reconstructible |
| Q4 zero-inflation per position/target | **done** — 22.61% WR/TE zero spike confirmed |
| `contracts/features.md` | **done** — authored by the orchestrator from observed values |
| `contracts/signals.md` | **done** |
| `contracts/lines.md` | **done** |
| `STATUS.md`, `DECISIONS.md` | **done** |
| All findings ruled | **done** — 8 findings, D-0004 … D-0011 |

**Independently re-verified by the orchestrator** rather than accepted on report: the play-level
structure of `participation.route`, the depth-chart 62.5%/ends-2024 split, the 22.61%
zero spike, and the 1.245 pooled var/mean ratio. One issue was found in review that the
agent did not report — see D-0010.

---

## What Phase 0 changed about the plan

Three of these invalidate work the original plan assumed was straightforward:

1. **Route participation is not buildable** from `load_participation` — the field is
   play-level. PLAN.md lists it as a Tier-1 opportunity feature; it is replaced
   by `target_share` / `air_yards_share`. (D-0005)
2. **Depth charts are excluded entirely** — the historical series ends at 2024, so the
   season being projected has no rows. (D-0004)
3. **Wind cannot be imputed** — 46.0% of 2022 outdoor games lack genuine wind. (D-0007)
4. `load_snap_counts` keys on `pfr_player_id`; the crosswalk needs a **hard assertion**
   in Phase 1, not an assumption. (D-0010)
5. Dtype mismatches on `injuries.season` would **silently empty** the availability join.
   Explicit casts required. (D-0009)

---

## Environment — verified 2026-09-17

| Component | Version |
|---|---|
| Python | 3.12.13 |
| nflreadpy | 0.1.5 |
| polars | 1.44.2 |
| duckdb | 1.5.5 |
| lightgbm | 4.7.0 |
| libomp | installed (brew) — LightGBM imports cleanly |

Core stack imports clean after the `fastapi`/`uvicorn` removal.

---

## Repo state

- `src/gridiron/` still does not exist. First code lands in Phase 1; the hatchling wheel
  build has nothing to package until then, so `uv sync` is not run against the project
  package yet.
- Raw pulls cached to `data/raw/nflverse/` (169 MB, gitignored) — 10 seasons of pbp plus
  every other table. **Phase 1 should reuse this cache rather than re-downloading.**
- `fastapi`/`uvicorn` removed from `pyproject.toml` (D-0002). Empty root `infra/`
  removed.

---

## Carried into Phase 1

- Reuse the `data/raw/nflverse/` cache; do not re-pull 10 seasons of play-by-play.
- Assert per-season row counts; an empty result raises rather than producing an empty
  table.
- Assert the `pfr_player_id` → `gsis_id` crosswalk at ~99.92% and fail loudly on
  degradation.
- Cast `injuries.season`/`week` and `ff_opportunity.season` explicitly at view
  registration.
- `load_schedules` defaults to `seasons=True` (all seasons), unlike every other loader's
  `None` (current season only). Pass seasons explicitly.

## Open, unresolved

- `load_ftn_charting` (2022+) is unevaluated. If it carries true per-player route
  participation, it is a 2022+ feature that would force an era split in training. Default
  ruling is not to split. Phase 3 decides with a measurement. (D-0005)
