# Orchestration Plan

> **Historical plan.** Phases 0-5 are built; **Phases 6-7 as written below are cancelled
> (D-0048)** — no posted lines, no de-vig, no EV. The weekly projections board and
> `gridiron weekly` replaced Phase 7. Read `STATUS.md` for the current state; do not
> build from the Phase 6-7 sections.

The orchestrator works these phases in order. Each lists the agents to dispatch and the Definition
of Done that the orchestrator verifies before moving on.

Targets: **rushing yards, receiving yards, receptions.** Output: ranked EV against
hand-entered posted lines. No dashboard, no API, no stake sizing.

The shape of the plan follows one measured fact: **22.7% of WR/TE player-weeks are
exactly zero receiving yards.** That spike is an availability problem, not a yardage
problem, so availability gets its own phase and its own model before any distribution
work begins.

---

## Phase 0 — Ground truth and contracts

**Agents:** `data-ingest` (solo)

Library APIs drift and guessing wastes later phases. Before anything is designed, one
agent establishes what the data actually looks like.

Tasks:
- Confirm every loader this project needs exists with the assumed signature.
- Pull 2016–2025 and dump schema + 5 sample rows per table to
  `contracts/observed_schemas.md`.
- Resolve these four specific questions, each of which already burned the last draft
  of this plan:
  1. **Per-season coverage spans.** Which seasons does each table actually cover?
     `load_snap_counts` returns **0 rows and no error** before ~2013.
  2. **The `route` encoding change.** 63.8% null in 2022, 0% in 2023+. Determine
     whether this is missing data or a null-vs-zero encoding shift, and write the rule.
  3. **Timestamp semantics on `load_injuries`.** Confirm it is one row per player-week
     carrying the final designation, and that `date_modified` is the file time. Any
     day-level or trajectory feature depends on this and must be declared live-only.
  4. **Zero-inflation rates per position and per target**, so Phase 2 sizes the
     availability problem from measurement rather than assumption.
- Report which fields are missing or unreliable. That report shapes Phase 3.

**DoD:** `contracts/observed_schemas.md` exists with real column names, dtypes, and
per-season coverage from a real pull, and all four questions above are answered with
evidence. The orchestrator then authors `contracts/features.md`, `contracts/signals.md`, and
`contracts/lines.md`, and creates `STATUS.md` and `DECISIONS.md`.

---

## Phase 1 — Ingestion and warehouse

**Agents:** `data-ingest` (solo)

Builds:
- `ingest/nflverse.py` — idempotent, cached-to-Parquet loaders for every table in
  Phase 0, keyed and upserted on natural keys
- `ingest/news.py` — RSS/public-feed pulls of injury designations into a raw text
  store with `source`, `url`, `published_at`, `fetched_at`. **Parses only.**
- DuckDB loader registering all of the above as views over the Parquet cache

Explicitly **not** built: no odds API, no ESPN endpoint (403, verified), no forecast
weather. Historical weather comes from play-by-play.

**DoD:** `make ingest-history` populates the DuckDB file for 2016–2025 end to end,
re-running is idempotent (row counts identical), and an empty result raises rather
than silently producing an empty table.

---

## Phase 2 — The availability model

**Agents:** `signal-analyst` (solo)

This phase exists because of the zero spike. It answers one question per player-week:
**will he play, and will he be used?**

- `P(active)` — from `report_status` (Out / Doubtful / Questionable), roster status,
  and depth-chart position. `report_status` is the one injury field that *is* fully
  available historically, which is why the pipeline points here rather than at
  practice trajectory.
- `P(meaningful usage | active)` — a player can be active and see two snaps.
- **Beneficiary mapping** — when a starter is out, who absorbs the carries, the
  targets, and the red-zone work. Frequently three different players. Emit explicit
  rows; the feature table cannot infer this.

Trajectory features (DNP→Limited→Full) are **live-only by ruling**: the historical
archive does not contain them. If built, they are flagged as unvalidatable and excluded
from backtest claims.

**DoD:** A calibrated `P(active)` per `(season, week, player_id)` — reliability curve
included, because this probability multiplies through every downstream price. Beneficiary
rows land in the `signals` table per `contracts/signals.md`.

---

## Phase 3 — Features

**Agents:** `feature-engineer` (solo, blocked on Phases 1–2)

Three families, in this priority order:

1. **Opportunity** — snap share, route participation, target share, carry share,
   red-zone touches inside-20 and inside-10 (derived from `pbp.yardline_100`, **not**
   from `load_ff_opportunity`, which has no red-zone columns), air yards, aDOT.
   Trailing windows at 1wk/3wk/season plus **deltas**, since the delta is the signal.
2. **Efficiency** — YPC, YPT, YAC, catch rate, each as a deviation from the player's
   own rolling baseline, so regression candidates surface automatically.
3. **Environment** — implied team total derived properly from spread and total, pace,
   opponent positional rank (weighted low, near-meaningless before ~week 6), and
   weather with wind above all.

Plus the availability features from Phase 2 as first-class inputs.

**The non-negotiable rule:** every feature computable strictly from information
available before kickoff. Rolling windows end at week N−1 when predicting week N.
Signals join on `observed_at < kickoff`, enforced in the join, not by convention.
Write a leakage assertion test per feature.

**DoD:** A feature table keyed `(season, week, player_id)` where every column passes
the as-of-kickoff test, documented in `contracts/features.md` with definition, source,
window, and the as-of rule that makes it legal.

---

## Phase 4 — Distributional models

**Agents:** `projection-modeler` (solo)

Not point estimates, and not three quantiles. The book posts 45.5, so the deliverable
is `P(X > t)` for arbitrary `t`.

Two stages per target, composed:

```
P(X > t)  =  P(active and used) x P(X > t | used)
```

- **Rushing and receiving yards** — the conditional distribution from either a dense
  quantile grid (LightGBM quantile objective at ~9–19 points) or a fitted parametric
  family per player-week. Whichever is chosen, it must support arbitrary thresholds.
- **Receptions** — **negative binomial**, not Poisson. Measured var/mean = 1.32 among
  players with 3+ targets; Poisson understates the tails and manufactures phantom edge
  on overs.

**Guardrails:**
- Time-ordered splits only. A shuffled split invalidates the entire project.
- Small n — a few thousand meaningful player-weeks per season. Prefer regularized,
  shallow models. Deep architectures will overfit invisibly.
- Report against the dumb baseline: trailing 3-week average adjusted for opponent.
  Tying it is a finding, not a failure to hide.
- Every prediction ships with per-feature attribution (SHAP or equivalent).
- If Tier-1 opportunity features do not dominate importance, say so rather than tuning
  around it — and suspect leakage before celebrating.

**DoD:** Trained artifacts in `models/`, inference callable from the CLI, and
`P(X > t)` queryable at arbitrary thresholds for all three targets.

---

## Phase 5 — Calibration: the gate

**Agents:** `backtest-validator` (solo, adversarial)

**Nothing downstream of this phase is permitted to run on an uncalibrated model.** EV
is a function of the model's probability; if that probability is dishonest, every edge
computed from it is fiction with a confident number attached.

Walk-forward only: train through week N, predict week N+1, roll forward, never shuffle.
Retrain at the cadence production will actually use.

Required:
1. **Reliability curves** per target across deciles — predicted vs. actual.
2. **Interval coverage** — does the p10–p90 band contain 80% of outcomes? If it holds
   60%, every downstream edge is overstated by a knowable amount. Report it.
3. **Calibration of `P(active)`** separately, since it multiplies through everything.
4. MAE/RMSE per target vs. the naive baseline, per season and pooled.
5. Segment breakouts by position, week-of-season, and projection magnitude.
6. **A "where this is weakest" section.** Mandatory and specific.
7. **An "open findings" section** listing anything the orchestrator overrode.

**Leakage audit** — go looking for these specifically:
- Rolling windows that include the target week (the off-by-one; most common by far)
- Season aggregates computed over the full season and joined to early weeks
- Any feature derived from the target week's box score, however indirect
- Injury signals with `observed_at` after kickoff, or backfilled from retrospective
  sources
- Depth-chart snapshots that are current rather than as-of
- Opponent-strength features using games not yet played

Smell test: if one feature's importance looks implausibly high, assume leakage until
proven otherwise. Genuine football signal is diffuse.

**Statistical discipline, binding:**
- Every rate carries a confidence interval. A bare rate is not a result.
- The pooled number is the number. Sub-slices are hypotheses.
- ~96 slice-cells at alpha=0.05 yields ~5 false positives from noise alone. Pre-register
  which slices matter; correct the rest or label them exploratory.

**DoD:** `reports/calibration.html` with reliability curves and coverage across at
least eight seasons walk-forward. The orchestrator rules on every finding; overrides logged in
`DECISIONS.md` and surfaced in the report.

---

## Phase 6 — Lines and EV  *(CANCELLED, D-0048 — do not build)*

**Agents:** `data-ingest` (parser) — blocked on Phase 5 passing

- `lines/parse.py` — reads a pasted props table from `data/lines/inbox/`, normalizes
  player names to `player_id`, stamps `book` and `fetched_at`, appends to an immutable
  archive. Tolerant of format drift; unparseable rows are reported, never dropped
  silently.
- `lines/devig.py` — American odds → implied probability → de-vigged fair probability.
  Record the hold, since it is the hurdle being cleared.
- `lines/ev.py` — `EV = p_model x payout − (1 − p_model)`, ranked.

**Ranking is by EV, not by divergence.** A three-yard disagreement on a −400 line is
worthless; a small one on +150 can be excellent. The original plan's
`|model − consensus|` ranking is the wrong quantity and is not used.

**DoD:** A pasted week of lines produces a ranked EV table with model probability,
de-vigged market probability, hold, and edge per row. Every line archived with book
and timestamp.

---

## Phase 7 — Report and the weekly loop  *(CANCELLED as written, D-0048 — replaced by the projections board and `gridiron weekly`)*

**Agents:** `data-ingest` + `signal-analyst`

- `gridiron weekly` runs the chain: ingest → signals → features → infer → (lines if
  present) → report. Idempotent, logs to `data/logs/`.
- `reports/week.html` — the EV board, the availability flags that drove it, per-player
  feature attribution, and the model's own calibration record shown next to its current
  claims. A tool asking you to depart from a posted line should show how often that has
  worked.
- **A bet log**, appended whether or not a bet is placed, so the forward test is not
  biased toward weeks that looked good in advance.
- Cron: Tue (post-game data settles), Fri (final injury reports), Sun AM (inactives).

**DoD:** One command, idempotent, and a generated report that opens in a browser with
no server running.

---

## Dependency graph

```
Phase 0  (ground truth + contracts)
   │
Phase 1  (ingest + warehouse)
   │
Phase 2  (availability model — P(active), beneficiaries)
   │
Phase 3  (features)
   │
Phase 4  (distributional models)
   │
Phase 5  (CALIBRATION GATE) ────── fails? stop. do not build Phase 6.
   │
Phase 6  (lines + de-vig + EV)
   │
Phase 7  (report + weekly loop)
```

Serial throughout. The parallelism in the previous draft came from the dashboard and
local-domain tracks, which no longer exist.

## Standing instructions for every agent

- **The orchestrator decides everything.** You have no veto, no block, no gate. Report findings
  with a severity and a recommendation; the orchestrator rules.
- **No keys, no accounts, no paid anything.** If you want a source that needs a signup,
  report it as a finding instead of scaffolding a credential slot.
- Return a **summary plus diff**, not a transcript. the orchestrator's context is the bottleneck.
- If you need a schema change, request it. Do not edit `contracts/`.
- If you assumed something, say so under an "Assumptions" heading.
- **Verify library signatures against a live pull.** Do not write against remembered
  APIs. Record what you verified. Four claims in the previous draft of this repo were
  false and cost a phase each to find.
- If a library's real API differs from what this repo's docs assume, fix the code and
  flag the doc — do not silently work around it.
