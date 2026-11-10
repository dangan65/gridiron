# STATUS

Single source of truth for where the build is. The orchestrator maintains this; agents do not
edit it.

**Last updated:** 2026-11-10

---

## Current phase

**Serving a weekly board on a schedule.** Phases 0-5 are built. The scope changed on
2026-09-22: Phase 6 (lines/de-vig/EV) is cancelled and Phase 7 was reshaped into the
projections board, which is built and serving. Work since then has been the 2026-10-14
audit and its remediation (`AUDIT.md`, D-0055/D-0056), the read-only fantasy league views
(D-0051), and moving the board onto scheduled CI (D-0057).

**The gate is current relative to the models it describes.**
`reports/calibration.html` (2026-10-16 09:20) postdates `models/manifest.json`
(2026-10-15 15:09), so its verdict describes the models actually served. Qualified pass
over **10 walk-forward seasons (2017-2026)**, 78,552 rows scored: production wiring
reproduces `Predictor.predict_over` exactly (max |diff| = 0.0), calibrator agreement is
exact, the degenerate-calibrator audit is clean, and every leakage check passes.
`make test`: **237 passed, 2 skipped**.

**Two staleness facts, stated rather than hidden:**

- The served models are **trained through 2026 week 5** (`trained_through: [2026, 5]`).
  The season is past that now, so they are projecting weeks they were not fitted through.
  The scheduled board never retrains (D-0057) — only `make build` does, locally.
- `provenance.git_dirty` is **true** on the current manifest, so the served artifacts are
  not reproducible from any single commit. A retrain from a clean tree would fix this and
  is the one outstanding reproducibility defect.

**Binding caveats.** TE receptions below `t=2.5` is not served, enforced in code
(D-0036). Two-sided interval coverage is **73.6% [72.6, 74.5] / 76.0% [75.2, 76.7] / 78.4% [77.5, 79.2]** (95% CI; rushing / receiving /
receptions) against an 80% target, so a p10-p90 band must never be presented as an 80%
interval. Quote the measured number, never the target.

---

## Phase ledger

| Phase | Name | State | Gate |
|---|---|---|---|
| 0 | Ground truth + contracts | complete (`6e6c56b`) | schemas observed, 4 questions answered with evidence |
| 1 | Ingest + warehouse | **complete** | `make ingest-history` idempotent over 2016–2025 |
| 2 | Availability model | **complete** | calibrated `P(active)` + reliability curve |
| 3 | Features | **complete** | every column passes the as-of-kickoff test |
| 4 | Distributional models | **complete** | `P(X > t)` at arbitrary `t`, all three targets |
| 5 | **Calibration gate** | **passed (qualified), current** | re-run after the audit remediation (D-0056), report dated 2026-10-16; 10 seasons |
| 6 | ~~Lines + de-vig + EV~~ | **cancelled** | user does not want posted lines or EV (2026-09-22) |
| 7 | Weekly projection report | **complete** | projections board (`reports/week.html`), no EV — replaced the cancelled EV board |
| — | Read-only fantasy views | **complete** | ESPN private league + waivers, credentials never committed (D-0051) |
| — | Scheduled board on CI | **complete** | GitHub Actions, Wed/Fri/Sun; serves validated models, never retrains (D-0057) |
| — | CSC478 cloud layer (`cloud/`) | **built, verified on local k3d; not yet run on FABRIC** | three services plus a metrics sidecar on Kubernetes; serves an uncalibrated baseline, not these models (D-0058, D-0059, D-0061, D-0062) |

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

## Phase 1 — Definition of Done

| Requirement | State |
|---|---|
| `make ingest-history` populates DuckDB 2016–2025 end to end | **done** — 12 views |
| Re-running produces identical row counts | **done** — verified by the orchestrator, two runs diffed |
| Empty result raises, never silently empty | **done** — `EmptyResultError` triggered directly |
| Per-table per-season row counts reported | **done** |

**Verified independently by the orchestrator, not accepted on report:** idempotency (two `make
ingest-history` runs, counts pulled from DuckDB and diffed — identical, second run 1.5s);
`EmptyResultError` raised on an undocumented empty and correctly *not* raised for
`snap_counts` 2012; `CrosswalkError` raised when the crosswalk is sabotaged; dtype casts
present on the join keys; 33/33 tests pass.

Warehouse row totals, cross-checked against Phase 0's independent measurements:

| view | rows | view | rows |
|---|---|---|---|
| `player_stats` | 182,255 | `participation` | 478,989 |
| `pbp` | 484,254 | `injuries` | 55,556 |
| `snap_counts` | 253,106 | `schedules` | 2,761 |
| `rosters_weekly` | 466,283 | `rosters` | 31,005 |
| `ff_opportunity` | 58,304 | `players` | 24,824 |
| `depth_charts_historical` | 332,174 | `depth_charts_live` | 554,215 |

Measured crosswalk rate **99.89%**, floor 99.5% (D-0014). Depth charts are split into
two views that are never joined (D-0004); the historical one has zero 2025 rows by
design.

**One correction made in review:** `ff_opportunity.week` was not cast despite the module
docstring claiming every join key was (D-0017).

---

## Phase 2 — Definition of Done

| Requirement | State |
|---|---|
| Calibrated `P(active)` per `(season, week, player_id)` | **done** — 84,649 rows |
| Reliability curve, close to diagonal | **done** — see below; sent back once to get there |
| Active rate per designation with n and CI | **done** |
| Beneficiary rows, three work types kept separate | **done** — carries 2,855 / targets 4,507 / redzone 4,007 |
| Leakage assertions passing | **done** — 0 violations, verified independently |
| Prior tests still pass | **done** — 54/54 |

**Phase 2 was returned once.** The first submission carried a systematic, directional
over-prediction of `P(active)` across the 0.2–0.6 band in RB/WR/TE (~6,300 rows, worst
bin off by 20.8pp) that a pooled-decile view concealed. Root cause was the 2016 boundary
season's flat prior plus a permanently-null trailing feature for players who had never
taken a snap. Full account in D-0018 / D-0019.

Calibration after the fix, verified independently by the orchestrator over 2017–2025 on bins with
n > 300:

| group | max \|predicted − actual\| before | after |
|---|---|---|
| QB | 0.320 | **0.028** |
| RB/WR/TE | 0.208 | **0.115** |

Measured active rate per designation (pooled, 95% CI):

| `report_status` | n | active rate | 95% CI |
|---|---|---|---|
| NoReport | 77,163 | 79.09% | [78.80, 79.38] |
| Questionable | 4,248 | **64.62%** | [63.17, 66.04] |
| Doubtful | 497 | 1.21% | [0.55, 2.61] |
| Out | 2,739 | **0.07%** | [0.02, 0.27] |

`Questionable` is calibrated from history, not assigned. `Out` is measured, not assumed
zero — 2 genuine reversals in 2,739.

**Open residual (D-0020):** RB/WR/TE bin 0.6 under-predicts by ~11.5pp (n=1,469). The
sign flipped from the original defect, so it now deflates `P(over)` rather than inflating
it. **Named explicitly in the Phase 5 "where this is weakest" section — not permitted to
disappear into a pooled number.**

---

## Phase 3 — Definition of Done

| Requirement | State |
|---|---|
| Feature table keyed `(season, week, player_id)` | **done** — 84,649 rows, ~8,000–8,700/season |
| Every column passes the as-of-kickoff test | **done** — verified independently by the orchestrator |
| Leakage assertion per feature | **done** — 23 new tests |
| Every contract column built or reported | **done** — 5 reported, all ruled D-0023/D-0024 |
| Availability features as first-class inputs | **done** |
| Prior tests still pass | **done** — 78/78 |

**The orchestrator verified leakage independently** rather than relying on the agent's own
assertions. Two checks: a direct reconstruction of `target_share_L1` from raw
`player_stats` (**49,605 of 49,611 exact matches**, the six explained by D-0025), and a
same-week contamination smell test across all 39 numeric features — top correlation
**0.621**, nothing near suspicious, and Tier-1 opportunity features dominating the
ordering exactly as `projection-methodology` predicts. Genuine football signal is diffuse;
this is diffuse.

**D-0021 closed.** The beneficiary causal control was tractable and it mattered: 19.3% of
`carries` pairs had controlled uplift ≤ 0 and were dropped. Beneficiary rows 11,369 →
9,108. A fifth of those rows were false positives.

**Known coverage, not bugs:** `ypc_L3_dev` 66–71% null and `td_per_rz_touch_L3_dev` 54–60%
null (most player-weeks genuinely have no trailing carries or red-zone touches);
`wind`/`temp` peak at 64.8% null in 2022 (domes plus the documented 46% genuine gap);
`opp_pos_rank_L4` 15% null in 2016 falling to ~0% by 2024.

---

## Phase 4 — Definition of Done

| Requirement | State |
|---|---|
| Trained artifacts in `models/`, inference from CLI | **done** — 19 boosters + manifest |
| `P(X > t)` at arbitrary `t`, all three targets | **done** — verified monotone by the orchestrator across 0.5→199.5 |
| Feature importances + Tier-1 read | **done** — Tier-1 dominates |
| Performance vs naive baseline, per season and pooled | **done** — see the two tables below; the honest read is the serve-population one |
| Prior tests still pass | **done** — 97/97 |

Measured **on the fit population** (`E[X | used]`, players with 3+ touches) — the
flattering framing, kept for the record:

| target | model MAE | baseline MAE | improvement |
|---|---|---|---|
| rushing_yards | 5.090 | 5.761 | 11.7% |
| receiving_yards | 10.533 | 12.352 | 14.7% |
| receptions | 0.824 | 0.984 | 16.2% |

Measured **on the serve population** (unconditional `E[X]`, every row the board actually
prices, n=78,552) — the number that counts, from the current
`reports/calibration_summary.json`:

| target | model MAE | baseline MAE | delta | read |
|---|---|---|---|---|
| rushing_yards | 5.7562 | 5.7477 | **+0.0085** | **a tie, not a win** — 0.15% of the baseline |
| receiving_yards | 12.0588 | 12.3515 | -0.2927 | real improvement, 2.4% |
| receptions | 0.9595 | 0.9835 | -0.0240 | real improvement, 2.4% |

**Rushing yards does not beat the naive baseline on the population it is served to.**
The fit-population table above says 11.7%; the serve-population table says zero. Both
are correctly computed — they are different quantities on different populations, and
quoting only the first is precisely the error D-0049 was written about (E4 scored +0.101
on the fit population and -0.411 on the serve population). The distributional claim
(`P(X > t)` calibration) is the deliverable and stands on its own; the point-estimate
claim for rushing yards does not.

**Phase 4 was retrained once**, after the orchestrator found in review that `p_used_given_active`'s
missingness was a perfect encoding of the outcome (D-0027). Phase 2 was reopened and
fixed; Phase 4 retrained against corrected inputs and the pooled-fill fallback was
deleted. Effect on a real marginal player: `P(receiving_yards > 9.5)` fell from ≈0.16 to
**0.054**, a 3.0x correction. Stars were unaffected, which is the right signature.

**Two residuals carried into the Phase 5 gate, both named for the "where this is weakest"
section:**

- **QB rushing yards at t=19.5 under-predicts by 11–14pp** across deciles 3–6 (D-0032).
  Invisible until the position split was applied. Material: 359 QB-weeks with ≥3 carries
  in 2025, 54% going over. `rushing_yards` is split QB vs RB for all Phase 5 reporting.
- **Receptions at t=1.5 under-predicts by ~7pp** and is established as a stage-two
  distribution-shape property, not an availability artifact (D-0033).

---

## Phase 5 — the gate. PASSED, qualified

`reports/calibration.html` (self-contained, opens with no server). Originally 9
walk-forward seasons and 112 tests; **re-run after the audit over 10 seasons
(2017-2026), now 237 tests passing** (D-0056). The figures in this section are the
original run — the current numbers are under "Current phase" above.

**Verdict: the composed probability is honest enough to publish as a calibrated
probability**, for every target and position except TE receptions below `t=2.5`, which is
not served. (The original wording said "honest enough to compute EV on"; EV is cancelled
scope as of D-0048 and the phrase is corrected here, not preserved.)

| check | result |
|---|---|
| Production wiring | **PASSED** — gate reproduces `Predictor.predict_over` exactly, max \|diff\| = 0.0 |
| Off-by-one re-derivation | 0 mismatches / 84,649 rows |
| `observed_at < kickoff` | 0 violations |
| Nullness-encodes-outcome (D-0027) | 0.29% / 0.00% |
| Same-week correlation | max 0.530 (alarm at 0.75) |
| Degenerate calibrators | 0 flags, after D-0034 |
| vs. naive baseline | receiving + receptions beat it; **rushing yards ties it** on the serve population (see Phase 4) |

**Interval coverage — the headline weakness.** Two-sided, against an 80% target:
rushing 73.0% [72.1, 74.0], receiving 76.6% [75.8, 77.3], receptions 77.6% [76.7, 78.4].
Calibration improved threshold honesty and made coverage worse. **Phases 6–7 must not
present a p10–p90 band as an 80% interval** — quote the measured number.

The naive pooled coverage figure (~90%) is not a valid test and is never quoted as one:
85–91% of rows have `p10 = 0` by construction, collapsing it into a one-sided p90 test.

**Four defects found, all but one in the instruments rather than the model:** a gate
scoring a path production did not serve; a calibrator that had stopped responding to its
input (D-0034); a report asserting a conclusion its own data no longer supported
(D-0037); and TE receptions, the one genuine model miscalibration, excluded in code
rather than tuned away (D-0036).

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

- `src/gridiron/` is the package: `ingest/`, `signals/`, `features/`, `models/`,
  `backtest/`, `report/`, `fantasy/`, and the `typer` CLI. (This section previously said
  "`src/gridiron/` still does not exist" — a Phase 0 statement left uncorrected for six
  weeks.)
- Raw nflverse pulls cached to `data/raw/nflverse/` (gitignored, re-pullable). On CI it
  rides in `actions/cache` for the same reason.
- Durable state lives on the **`board-state`** branch, not `main`: `models/`, the
  append-only `forward_log.parquet`, `oos_predictions.parquet`, the news and rankings
  archives, and the latest `reports/week.html`. `main`'s `.gitignore` excludes `data/`
  and `models/` on purpose (D-0057).
- `fastapi`/`uvicorn` removed from `pyproject.toml` (D-0002); the retired dashboard and
  local-domain surface are in `attic/`.

---

## Carried forward (Phase 6 itself is cancelled — D-0048)

- `p_active` is the deliverable, and it must be **calibrated with a reliability curve**,
  not assigned. `Questionable` is the bucket that carries the information.
- Build from `report_status`, which is historically complete. Practice trajectory is
  **not** reconstructible (D-0006) — if built, it is `backtestable = false` and excluded
  from every backtest claim.
- Beneficiary rows are emitted per work type: **carries, targets, and red-zone
  separately**, never collapsed. They go to three different players more often than not.
- `player_stats` is REG+POST combined; filter `season_type` if regular season only is
  wanted (D-0016).
- Depth charts are unavailable as history — role comes from measured usage (D-0004).

## Open, unresolved

- `load_ftn_charting` (2022+) is unevaluated. If it carries true per-player route
  participation, it is a 2022+ feature that would force an era split in training. Default
  ruling is not to split. Phase 3 decides with a measurement. (D-0005)
