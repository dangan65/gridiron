# DECISIONS

Every ruling the orchestrator makes that a later reader could otherwise mistake for an accident.

Two kinds of entry live here:

- **Design rulings** — a choice between defensible options, recorded with the reason.
- **Overrides** — the orchestrator accepting, modifying, or rejecting an agent finding. Overrides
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
re-syncs the project environment, and a sync that drops packages while an agent is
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

---

## D-0013 — Cache layout restructure accepted; prune wired but not run (P1-F1, low)

**Date:** 2026-09-17 · **Phase:** 1 · **Type:** override — accepted, with an addition

Phase 1 restructured the raw cache from Phase 0's `{table}.parquet` (one file, all
seasons) to `{table}/{season}.parquet`, migrating from the legacy files rather than
re-downloading. Phase 0's own Assumptions section authorized this; its cache was
explicitly a scratch artifact, not a deliverable. **Accepted.**

Both copies survive the migration, which is correct — a half-finished migration cannot
lose data that way. The agent measured the cost at 344 MB and recommended leaving both
rather than adding cleanup that might delete a legacy file mid-use.

**Accepted, with an addition:** `make prune-cache` / `prune-cache-yes`
(`src/gridiron/prune_cache.py`) makes the cleanup available without making it automatic.
The rule is conservative by construction — a flat `{table}.parquet` is removed only when
`{table}/` exists and is non-empty, so `players.parquet` and `depth_charts_live.parquet`
(no season axis, no directory counterpart) are structurally unreachable by it. Dry-run is
the default. Verified: 167 MB identified, both no-season-axis files correctly preserved.

**Not run.** It is the user's data, it is regenerable, and nothing depends on the space.

---

## D-0014 — Crosswalk floor stays at 99.5% (P1-F2, low)

**Date:** 2026-09-17 · **Phase:** 1 · **Type:** override — accepted

The agent chose `SNAP_CROSSWALK_MIN_RATE = 0.995` against a measured 99.89% pooled and
flagged it as its own choice rather than a measured value, inviting a tighter floor.

**Ruling: keep 99.5%.** The sabotage test is the reason. A genuine join break — an ID
space changing, a column renamed, a loader returning a different key — showed up as
**0%**, not as a few points of drift. So the floor is not discriminating between "fine"
and "slightly worse"; it is discriminating between "working" and "broken," and for that
job 0.39pp of headroom is ample. A tighter floor would buy no additional detection while
adding false positives from ordinary roster churn, and a false alarm on this assertion
trains the reader to ignore the assertion that matters most.

---

## D-0015 — Suspicious scraped content is archived inert, not dropped (P1-A3)

**Date:** 2026-09-17 · **Phase:** 1 · **Type:** design ruling — confirming an assumption

The agent read "scraped text is data, never instruction" as: instruction-shaped content
is logged to `data/logs/suspicious_content.log`, **still archived as inert data**, and
never acted on — rather than excluded from the archive. It flagged the alternative
reading.

**Confirmed, and it is the right reading.** "Ignored" means not acted upon, not deleted.
Dropping the row destroys the only record of what was attempted, which is exactly what
you want to review after the fact. The archive is evidence; the log is the alarm. The
protection lives in the pipeline never treating any of it as an instruction, not in the
text being absent.

Verified independently: the scanner fires on synthetic instruction-shaped text and fired
zero times across three real feed pulls.

---

## D-0016 — Remaining Phase 1 findings (P1-F3, F4, F5; A1, A2, A4)

**Date:** 2026-09-17 · **Phase:** 1 · **Type:** overrides — accepted, no action

- **F3 (low)** — the per-season summary omits `2025: 0` for depth charts rather than
  printing the zero, because a `group_by` over no rows contributes no key. Cosmetic;
  `KNOWN_EMPTY` documents the gap and the warning fires on cache-miss. Accepted as-is.
- **F4 (informational)** — three keyless RSS feeds (ESPN NFL news, CBS Sports, PFT/NBC).
  None require a key, account or signup. Note for future readers: ESPN's *news RSS* is a
  different, unprotected endpoint from the *scoreboard* endpoint that 403s plain HTTP
  clients; the two are unrelated and the distinction is easy to misread later.
- **F5 (informational)** — `load_depth_charts(True)` for the live block, since it is
  returned regardless of season filter. Consistent with D-0004. Accepted.
- **A1** — retry/backoff on 429/5xx and connection/timeout errors, 4 attempts. The
  non-retry path (`ValueError` on pre-2012 snap counts) was directly verified; the 429
  path was not exercised because no host produced one. Acceptable.
- **A2** — `--week` on `gridiron ingest` is accepted but informational; nflverse tables
  ingest at season grain. Fine for a historical backfill; Phase 7's weekly loop may need
  it to mean something.
- **A4** — `player_stats` counts are REG+POST combined (182,255 for 2016–2025), matching
  Phase 0. Downstream phases that want regular season only must filter `season_type`
  explicitly. Recorded because a silent REG/POST mismatch would be easy to introduce.

---

## D-0017 — `ff_opportunity.week` cast added in review (The orchestrator)

**Date:** 2026-09-17 · **Phase:** 1 · **Type:** the orchestrator correction

`warehouse.py` states in its own module docstring that "every join key this warehouse
exposes is cast to INTEGER explicitly" (D-0009). It was not true of
`ff_opportunity.week`, which remained `DOUBLE`.

Not a live bug — DuckDB casts implicitly across that comparison and all week values are
integral, so the join returns rows today. Fixed anyway, because the gap was between the
code and its own documented contract, and D-0009 exists precisely because a reader who
trusts that sentence would not think to check. Row count unchanged at 58,304; 33 tests
still pass.

---

## D-0018 — Phase 2 sent back: `P(active)` was not calibrated (orchestrator finding)

**Date:** 2026-09-17 · **Phase:** 2 · **Type:** orchestrator finding — work returned

The agent reported a miscalibration honestly rather than concealing it, and diagnosed it
as one decile, n=162, backup QBs. **The diagnosis was incomplete and the pooled decile
view is what concealed the rest.** the orchestrator rebuilt the reliability curve independently,
splitting by position group and reconstructing the label from
`snap_counts.offense_snaps > 0` via the `players.pfr_id` crosswalk.

Measured, RB/WR/TE — the positions carrying all three prop targets:

| bin | n | predicted | actual | error |
|---|---|---|---|---|
| 0.2 | 1,913 | 0.239 | 0.143 | −9.6pp |
| 0.3 | 765 | 0.321 | 0.192 | −12.9pp |
| 0.5 | 1,029 | 0.574 | 0.366 | −20.8pp |
| 0.6 | 2,567 | 0.655 | 0.577 | −7.8pp |

~6,300 rows biased the same direction, plus QB bin 0.8 over-predicted by 32pp
(n=1,405).

**Why this was disqualifying rather than merely imperfect.** The bias was *directional*.
Over-stating `P(active)` inflates `P(over)` on exactly the uncertain players someone
would scan for edge, so it does not average out — it tilts the entire board toward overs.
And because `P(active)` multiplies through every downstream price, shipping it would have
placed a systematic tilt underneath everything Phases 4–6 compute, where it would have
been very hard to attribute. Structurally the same failure PROJECT.md warns about for a
Poisson receptions assumption, reached by a different route.

**Ruling: returned for a fix**, with the requirement that every reliability curve from
here on is reported split by position group. Pooled deciles hid a 20-point miss once and
will not be accepted as the headline view again.

---

## D-0019 — Phase 2 accepted on re-review; the fix was root-cause

**Date:** 2026-09-17 · **Phase:** 2 · **Type:** acceptance

The returned work fixed the construction rather than smoothing the output, which is the
outcome worth recording.

**Root cause, traced:** 92% of the bad QB bin was the 2016 boundary season — the one
season with no strictly-earlier season to walk forward from — where the fallback assigned
a single flat 0.80 prior to every NoReport QB, collapsing a clear QB1 and a third-string
emergency arm into one bin. Worse, the agent found the defect was not confined to week 1:
a player who has **never** recorded an offensive snap carries a permanently-null trailing
feature for his entire career until he plays once, and that subpopulation's true active
rate in 2016 was **8.8%** (n=784) against the flat 0.80 guess. A week-1-only fix would
not have touched it.

**Fixes accepted:** week-granular walk-forward within the boundary season; QB and
RB/WR/TE as separate models end to end; post-hoc calibration fit strictly on pooled raw
out-of-sample predictions from seasons *before* the scored season.

**One change adopted that the orchestrator did not ask for and endorses:** the calibrator selection
metric moved from pooled Brier score to per-bin mean absolute calibration error. Pooled
Brier is dominated by the bin holding 70–85% of rows (near-certain actives) and can
select a calibrator that improves the aggregate while degrading the 0.2–0.8 range — which
is the only range that carries pricing information. Correct reasoning, and it generalizes:
**Phase 5 should not report a pooled scalar as evidence of calibration either.**

**Verified independently by the orchestrator, 2017–2025** (excluding the structurally uncalibratable
2016 boundary), on bins with n > 300:

| group | max \|predicted − actual\| before | after |
|---|---|---|
| QB | 0.320 | **0.028** |
| RB/WR/TE | 0.208 | **0.115** |

Leakage re-audited after the rewrite against each player's own game kickoff: **0
violations**, 0 null `observed_at`. 54/54 tests pass, including a new adversarial test
that plants a reversed relationship in a synthetic season and proves the calibrator
cannot have been fit on the season it scores.

**Accepted with one residual carried forward**, below.

---

## D-0020 — Open residual: RB/WR/TE bin 0.6 under-predicts by ~11.5pp

**Date:** 2026-09-17 · **Phase:** 2 · **Type:** open finding, carried to Phase 5

`RB/WR/TE` bin 0.6 measures predicted 0.647 against actual 0.762 (n=1,469, 2017–2025).
Every other bin with n > 300 in both groups is within ~4pp.

Accepted for now, for two reasons. The sign flipped: the residual now **under**-predicts,
which deflates `P(over)` rather than inflating it — the conservative direction for a tool
whose failure mode is manufacturing phantom edge on overs. And Phase 5 is the real gate,
where this gets re-tested walk-forward rather than taken on Phase 2's word.

**Binding:** this residual is named explicitly in the Phase 5 "where this is weakest"
section. It is not permitted to disappear into a pooled number.

---

## D-0021 — Remaining Phase 2 findings

**Date:** 2026-09-17 · **Phase:** 2 · **Type:** overrides

- **Definition of "active" (the phase's most consequential choice).** No `was_active`
  column exists; the label is constructed. Accepted: `snap_counts.offense_snaps > 0`.
  The agent measured all three candidates and the reasoning is right — a player who
  dresses for special teams only produces a deterministic zero, identical to a scratch,
  so folding him into "active" would corrupt the active/used separation the two-stage
  design exists to preserve. Candidate A (any `player_stats` row) is worse than merely
  different: a player who takes real offensive snaps and is never targeted generates no
  row at all, so it *understates* availability. Label is used only as a calibration
  target, never as a predictive input — verified.
- **Beneficiary rows have no causal control (medium).** Accepted as a real limitation.
  The method cannot separate "the starter's absence caused this" from "this player had a
  good week." The agent's own example is candid — a WR being out barely predicts a
  same-game RB carry bump on football logic. Confidence is shrunk by pair recurrence,
  which is honest about repetition but silent about causation. **Carried as a caveat that
  follows the feature downstream**; before it informs pricing, Phase 3 or 5 adds a control
  comparing the same players' shares in the absent player's *active* games.
- **13 injury timestamps postdate their own kickoff; 90 rows have no kickoff at all**
  (low). Found by direct audit, not assumed. Defensive handling accepted —
  `safe_observed_at()` discards any report timestamp not strictly before kickoff.
  The 90 are 2020 COVID postponements and the suspended 2022 CIN@BUF game.
- **`rosters_weekly.status` is population-definition only, never predictive** (low).
  Correct and important: 0 of 7,674 INA rows have any snap-count row, so it correlates
  1:1 with the outcome being predicted. Using it as a feature would be leakage wearing a
  roster's clothing. Narrower than the phase brief's wording; the agent was right to
  narrow it.
- **`role_change` rows carry null `season`/`week`** (low). Accepted. RSS items do not map
  onto a game week without inventing structure the archive cannot support, and the type is
  `backtestable = false` regardless. The orchestrator owns the contract; the agent correctly declined
  to build a week-inference heuristic unilaterally. `contracts/signals.md` is updated to
  record the three `role_change` fields and this grain exception.
- **Ollama absent** (informational). Degradation verified: rules-only at capped
  confidence, never raises. Matches the PROJECT.md requirement that the pipeline keep
  working without a local model.

---

## D-0022 — Phase 3 accepted; leakage verified independently

**Date:** 2026-09-17 · **Phase:** 3 · **Type:** acceptance

Feature table built at `(season, week, player_id)`, 84,649 rows, ~8,000–8,700 per season.
78/78 tests pass.

**The orchestrator verified the as-of-kickoff property independently**, not from the agent's own
assertions — an assertion suite written by the author of the windows can share the
author's blind spot.

1. **Direct reconstruction.** `target_share_L1` was rebuilt from raw `player_stats` by an
   independent lag and compared row by row: **49,605 of 49,611 exact matches.** The six
   disagreements were run to ground and are not leakage (D-0025).
2. **Contamination smell test**, per PROJECT.md's rule that implausibly high importance
   should be assumed to be leakage until proven otherwise. Correlation of every numeric
   feature against the *same-week* outcome, top of the list:

   | feature | corr |
   |---|---|
   | `target_share_std` | 0.621 |
   | `wopr_L3` | 0.614 |
   | `target_share_L3` | 0.603 |
   | `air_yards_share_L3` | 0.567 |
   | `snap_share_L1` | 0.340 |

   Nothing above 0.75, and the ordering is Tier-1 opportunity features dominating exactly
   as `projection-methodology` predicts. **Genuine football signal is diffuse, and this is
   diffuse.** No leakage smell.

---

## D-0023 — `td_per_rz_touch_L3_dev` added to the contract (P3-F1, medium)

**Date:** 2026-09-17 · **Phase:** 3 · **Type:** override — accepted, contract amended

The agent noticed `contracts/features.md` omitted TD-per-red-zone-touch although both
`projection-methodology` and its own brief name it explicitly as "the classic trap," built
it in the same deviation form as its siblings, and reported the gap rather than either
silently dropping it or silently editing the contract.

**Correct on all three counts.** This was my omission when authoring the contract. Added.
Touchdown rate on red-zone work regresses hard; a player on a hot conversion streak
presents as a different player than he is, and carrying the feature in deviation form is
what lets the model regress it instead of extrapolating it.

---

## D-0024 — Minor contract amendments from Phase 3 (P3-F2…F5)

**Date:** 2026-09-17 · **Phase:** 3 · **Type:** overrides — accepted, contract amended

- **`carry_share_d3`, `air_yards_share_d3`** built beyond the contract's literal table.
  Accepted — the contract's own prose says every share feature ships with its 1-vs-3-week
  delta, and the table under-specified it. Table corrected.
- **`position`, `team`, `opponent_team`** added as context columns. Accepted;
  `opp_pos_rank_L4` is position-specific and unusable without them. Added to the identity
  section.
- **`spread_line` emitted team-relative** (positive = this row's team favored) rather than
  home-referenced. Accepted and now specified in the contract — the perspective was
  genuinely unspecified, it is what `implied_team_total` already assumes, and leaving it
  ambiguous is how a sign error survives to Phase 6.
- **Season-to-date baseline resets each season.** Accepted and specified. Roles change
  between seasons far more than within them, so a career baseline would measure the wrong
  thing.

---

## D-0025 — 86 player-weeks have no feature row (orchestrator finding, low)

**Date:** 2026-09-17 · **Phase:** 3 · **Type:** orchestrator finding — accepted as-is

Found while reconciling the six `target_share_L1` disagreements. The population filter is
`rosters_weekly.status IN ('ACT','INA')`, so players listed `RES` are excluded — but a
player can be activated off IR and play in the week the archive still lists him on it.
Measured: **86 of 61,975 player-weeks (0.14%)** recorded offensive snaps with no feature
row. Victor Cruz, NYG 2016 week 3, is the worked example.

**Accepted, not fixed.** The exclusion is right *ex ante*, which is the only tense that
matters: a player on injured reserve is genuinely not expected to play, and that is the
information available before kickoff. Fixing it using the fact that he did play would be
leakage — importing the outcome to correct the input.

**The real consequence is semantic and is now in the contract:** `_L1` means "the most
recent prior row in the population," not "week N−1." When a week is missing the window
reaches further back. Backward-looking, therefore conservative, never leakage — but not a
calendar lag, and code assuming otherwise will disagree with the table about once in
8,000 rows. All six original disagreements were this, and only this.

---

## D-0026 — D-0021 closed: the beneficiary causal control was tractable and it mattered

**Date:** 2026-09-17 · **Phase:** 3 · **Type:** acceptance — open finding closed

Phase 2 estimated beneficiary uplift as a teammate's this-game share against his own
trailing baseline when a starter sat, which could not separate "the absence caused this"
from "that player had a good week." Carried forward as D-0021.

**Now replaced with the control:** the beneficiary's mean actual share in the absent
player's *inactive* team-weeks minus his mean share in that same player's *active*
team-weeks, over all of history for the pairing. Pairs whose controlled uplift is ≤ 0 are
dropped outright. Confidence now reflects the control's own sample size rather than how
often the pair merely co-occurred.

**Measured effect: 417 of 2,159 `carries` pairs (19.3%) had controlled uplift ≤ 0 and were
dropped; total beneficiary rows fell 11,369 → 9,108 (19.9%).** Verified independently: 0
rows with non-positive uplift remain; carries 2,299, redzone 3,189, targets 3,620.

That is the false-positive class D-0021 predicted, caught rather than diluted — and a
fifth of the rows being wrong is a good argument for why the control was worth building
before any of this reached a price.

---

## D-0027 — `p_used_given_active` missingness *was* the label (orchestrator finding, blocker)

**Date:** 2026-09-21 · **Phase:** 2/4 · **Type:** orchestrator finding — Phase 2 reopened

Found in Phase 4 review. The Phase 4 agent reported the null rate as a medium finding
with the correct recommendation, but sized it by how many nulls had low `p_active`
rather than by what the nullness *correlated with*. The orchestrator measured that:

| player took an offensive snap | rows | null `p_used_given_active` |
|---|---|---|
| no | 20,866 | **20,866 (100%)** |
| yes | 63,783 | **0 (0%)** |

**The column's missingness was a perfect encoding of the outcome.** Phase 4 had filled
the nulls with a pooled 0.3482, which masks the channel for the consuming model but does
not close it — and the fill value was badly wrong: among the 4,888 null rows with
`p_active >= 0.3`, the marginal players this project claims its edge concentrates in, the
**realized usage rate is 0.0002**. Assigning 0.348 there inflates stage-1
`P(active and used)` and therefore `P(over)`. Phantom edge on overs, a third time,
through a third door.

**What settled it was the inference path, not the backtest.** At inference you do not
know whether a player will be active — that is what `p_active` is for. A usage signal
emitted only for players who turned out active cannot be emitted for the week you want to
price, so every live row would fall through to the constant. Production was broken, not
just history.

**The orchestrator owns the ambiguity.** `contracts/signals.md` said "P(meaningful usage | active)",
which does invite emitting it only for active players. The contract is amended in the
same pass. The agent's original construction was a defensible reading of what was
written.

---

## D-0028 — Fix accepted; conditional calibration was sound all along

**Date:** 2026-09-21 · **Phase:** 2 · **Type:** acceptance

`usage_given_active` now scores the full availability-eligible population from trailing
features, with no dependence on whether the player ended up active.

**Verified independently by the orchestrator:**

- Nullness vs outcome: **0.46% / 0.0%**, down from 100%/0%. The 96 residual nulls are
  exactly the three already-documented schedule anomalies — 2020 wk4 and wk5 (COVID
  postponements) and 2022 wk17 (the suspended CIN@BUF game) — and are introduced by the
  Phase 3 feature join, not by the signal.
- **Conditional calibration, on rows that did play:** max |predicted − actual| **0.072**
  (QB) and **0.068** (RB/WR/TE) on bins with n > 300. Tight.

**A reasoning point from the agent that the orchestrator accepts and is recording because it will
otherwise be re-litigated in Phase 5.** The *full-population* `p_used` reliability curve
looks badly miscalibrated in every low bin — QB bin 0.2 shows predicted 0.260 against
actual 0.015 across 6,819 rows. That is not a defect. 93.6% of that bin is players who
never played, whose usage is trivially zero; restricted to the ones who did play, the same
bin reads 0.240 against a 0.270 prediction. **A conditional probability scored against an
unconditional outcome must look miscalibrated in the low bins by construction.** The
composed `P(active) x P(used|active) x P(X > t | used)` is the quantity whose calibration
matters for pricing, and that is Phase 5's job.

---

## D-0029 — The usage training population had no position filter (agent finding, medium)

**Date:** 2026-09-21 · **Phase:** 2 · **Type:** override — accepted

Found by the agent while rebuilding. The original `usage_given_active` training
population applied **no position filter** — offensive linemen, fullbacks and some
special-teams rows were included, 101,310 rows against the correct 63,783 for QB/RB/WR/TE.

**Consequence: the 34.82% pooled `P(used|active)` recorded at the close of Phase 2 was
contaminated** and should not be cited. Corrected figures, which reconcile exactly:

| quantity | value | 95% CI |
|---|---|---|
| `P(active)` pooled | 75.35% | — |
| `P(used \| active)`, correctly filtered | **55.28%** | [54.90, 55.67] |
| `P(used)` full population | **41.66%** | [41.33, 41.99] |

`75.35% x 55.28% = 41.65%`.

Worth noting the agent flagged this itself rather than letting the before/after comparison
look tidier than it was — the 34.82% → 41.66% move had two causes at once, and only one of
them was the fix it had been asked to make.

---

## D-0030 — Negative result recorded rather than discarded

**Date:** 2026-09-21 · **Phase:** 2 · **Type:** informational

The agent tried adding a `no_trailing` indicator to the usage design matrix, mirroring the
fix that mattered a great deal in `availability.py`. Measured: QB bin-MAE improved
0.083 → 0.075, but RB/WR/TE — much the larger group — degraded 0.050 → 0.091, likely
because the flag is collinear with trailing features already filled to 0.0 on those rows.
Reverted, and documented as a negative result in the code rather than silently dropped.

Recorded here because a future reader would reasonably expect that fix to transfer between
the two models, and the fact that it does not is worth more than the code it would have
taken.

---

## D-0031 — Phase 4 accepted after retrain on corrected stage-1 inputs

**Date:** 2026-09-21 · **Phase:** 4 · **Type:** acceptance

Retrained from scratch against the fixed `signals`/`features` tables; stale artifacts
deleted, not reused. 97/97 tests pass.

**The pooled 0.3482 fallback is gone**, not merely bypassed — `compute_active_used_prob`
now multiplies the two factors and lets a null in either propagate, with the two null
sets now coinciding exactly. Verified by the orchestrator: no reachable fallback path remains in
`src/` or `tests/`, only a docstring recording why it existed.

**The fix's effect, on a real marginal player.** Ihmir Smith-Marsette, WR, 2024 wk18:
`p_active = 0.606`, corrected `p_used_given_active = 0.115`. Old composed stage-1 was
`0.606 x 0.3482 = 0.211`; corrected is `0.606 x 0.115 = 0.070` — a **3.0x
overstatement**. `P(receiving_yards > 9.5)` falls from ≈0.16 to **0.054**, verified
independently by the orchestrator through the CLI. Stars barely moved (Jefferson 0.8497 → 0.8491),
which is exactly right: the defect lived in marginal players, and so does the correction.

Retrained performance, all 9 walk-forward seasons still beating the naive baseline
individually for every target:

| target | model MAE | baseline MAE | improvement | (before) |
|---|---|---|---|---|
| rushing_yards | 5.090 | 5.761 | 11.7% | (11.4%) |
| receiving_yards | 10.533 | 12.352 | 14.7% | (13.9%) |
| receptions | 0.824 | 0.984 | 16.2% | (15.4%) |

SHAP rankings and the NB `alpha` are **bit-for-bit identical** to the first run, which is
the right result and worth stating: stage two is fit on `label_used` from raw
`player_stats` and never touched the defective signal. An agent reporting movement there
would have been reporting noise or a mistake.

---

## D-0032 — QB rushing yards is its own calibration slice (agent finding, medium)

**Date:** 2026-09-21 · **Phase:** 4 · **Type:** override — accepted, elevated

**Surfaced only because D-0019's position-split rule was applied to the threshold spot
check.** In the pooled-position view reported on the first pass, this was invisible.

QB rushing yards at `t = 19.5` is substantially under-predicted:

| decile | predicted | actual | gap | n |
|---|---|---|---|---|
| 3 | 0.348 | 0.461 | +11.3pp | 636 |
| 4 | 0.447 | 0.590 | +14.3pp | 368 |
| 5 | 0.547 | 0.677 | +13.0pp | 260 |
| 6 | 0.646 | 0.784 | +13.8pp | 153 |

Roughly 4–5x the RB/WR/TE gap at the same threshold.

**The orchestrator verified the slice is material, not a rounding error.** QB-weeks with ≥3 carries:
354 (2022) → 359 (2025), with the over-19.5 rate rising 52.3% → 54.0%. Median rushing
yards for a QB with ≥5 carries is 33.0, p90 is 66.0. Mobile-QB rushing is a staple posted
market and the population is growing, so this is precisely where a book would offer a line
and precisely where the model is least honest.

**Ruling: `rushing_yards` is split into QB and RB slices for all Phase 5 calibration
reporting.** Folding them together hides a 13pp miss inside a population where the other
group is within 2pp. The direction is the safe one — under-stating `P(over)` — but a
13–14pp gap on hundreds of rows per decile is not noise, and Phase 5 reports it by name.

**Second time the position-split rule has paid for itself.** It caught the Phase 2
`P(active)` defect and now this. Pooled views are not accepted as the headline in this
project.

---

## D-0033 — Low-threshold under-prediction is a stage-two property (agent finding)

**Date:** 2026-09-21 · **Phase:** 4 · **Type:** override — accepted, routed to Phase 5

The mild under-prediction at the lowest threshold per target was re-measured after the
stage-1 fix, since low thresholds are where stage 1 dominates the composed probability and
the residual could plausibly have moved either way.

**Receptions at `t = 1.5` barely moved** (decile 4: +7.3pp → +7.0pp), which together with
`alpha` being bit-identical establishes it as a **stage-two conditional-distribution
property, not an availability artifact.** Phase 5 should treat it as a question about the
shape of the receptions NB at low counts, not about the availability signal.

**Rushing at `t = 19.5` genuinely tightened** in the middle deciles (decile 5: +4.8pp →
+2.1pp). The agent noted honestly that this comparison is not perfectly clean — the
"before" was pooled across positions and the "after" is RB/WR/TE-only — and reported it as
measured rather than inferring a tidier story. Correct handling.

Both are carried into the Phase 5 "where this is weakest" section by name.

---

## D-0034 — A calibrator had stopped being a function of its input (orchestrator finding, high)

**Date:** 2026-09-22 · **Phase:** 5 · **Type:** orchestrator finding — fixed by the orchestrator directly

Found by the Phase 5 gate after the orchestrator required it to check for degenerate calibrators,
and reproduced independently by probing every production calibrator with a sweep of raw
inputs:

| target / group | method | output range | span |
|---|---|---|---|
| rushing_yards / QB | isotonic | 0.0023 → 1.0000 | 0.998 |
| rushing_yards / RB | isotonic | 0.0143 → 0.9286 | 0.914 |
| **rushing_yards / OTHER** | **platt** | **0.0020 → 0.0023** | **0.0003** |
| receiving_yards / TE | isotonic | 0.0011 → 0.9185 | 0.917 |
| (seven others) | | | ~0.90 |

**Mechanism.** The fitted Platt had slope **+0.152** and intercept **−6.19** — a positive
slope, so the existing monotonicity guard passed it, but parked so deep in the sigmoid's
saturated tail that `sigmoid(-6.19) = 0.00205` and `sigmoid(-6.04) = 0.00238`. The entire
input range collapsed onto a 0.0003-wide band. It was not correcting the signal, it was
replacing it with a constant.

**Why the selection metric could not catch it.** Per-bin MAE *rewards* a constant
predictor on a group whose base rate is genuinely near zero: predict 0.2% everywhere and
you are right almost always, because almost nothing happens. The metric cannot
distinguish "well calibrated" from "has stopped responding to its input." Responsiveness
needed its own test, and this is a general lesson about calibration metrics, not a quirk
of this group.

**Consequence had it shipped.** A WR with a real chance of clearing a rushing line would
have been flattened to the same 0.2% as one with no chance, showing enormous fictional
edge against a posted under.

**Fix — `is_degenerate` in `src/gridiron/models/calibrate.py`.** A candidate is rejected
when its output span over the observed input range (p01→p99, so one stray row cannot make
a collapsed map look responsive) falls below `max(0.01, 0.10 x input_span)`. Applied both
during fold selection and again on the full-pool refit, since a map can survive selection
and collapse on refit. **Fallback is identity: a calibrator that destroys the signal is
strictly worse than no calibrator.**

**Threshold justified, not invented.** Compression is not itself a fault — narrowing an
overconfident model's range is what calibration is *for*. The fault is compressing until
no pricing distinction survives, so the test is relative to the input's own range (a
calibrator may not discard more than 90% of it), with an absolute floor for groups whose
raw probabilities are already tightly packed.

**Result after retraining — surgical, which is the right signature:**

| group | before | after |
|---|---|---|
| `rushing_yards / OTHER` | platt (degenerate) | **identity** |
| all nine other groups | unchanged | unchanged |

Pinned by three tests, including one carrying the exact production `(a, b)` pair and one
constructing the near-zero-base-rate pool where Platt saturates and per-bin MAE rewards
it. 112 tests pass.

---

## D-0035 — "Safe direction" is not a defence in a two-way market (orchestrator ruling)

**Date:** 2026-09-22 · **Phase:** 4/5 · **Type:** design ruling — binding on all reporting

Both the Phase 4 findings and the Phase 5 report described under-prediction as "the safe
direction — deflates `P(over)`, does not manufacture edge." **Half true, and the false
half is the one that costs money.**

These are two-way markets and `P(under) = 1 − P(over)`. A model predicting
`P(over) = 0.448` when the truth is 0.645 is simultaneously predicting `P(under) = 0.552`
when the truth is 0.355. Against a posted under it shows large apparent edge that is
entirely fictional, and acting on it loses exactly as fast as phantom edge on overs.

**There is no safe direction in a two-way market — only the side the error is on.**

Binding: no calibration finding in this project is qualified as "conservative" or "safe"
again. A gap is reported as a gap, with the side it falls on named. The ruling exists
because "safe direction" reasoning was on track to justify leaving a 20-point gap in
place.

---

## D-0036 — TE receptions at low thresholds is excluded from pricing, in code

**Date:** 2026-09-22 · **Phase:** 5 · **Type:** ruling — binding on Phase 6

TE receptions at `t = 1.5` remains materially miscalibrated after position-aware
calibration. Measured raw by the orchestrator, then re-measured post-calibration by Phase 4:

| decile | raw gap | calibrated gap | n |
|---|---|---|---|
| 0.2 | −16.2pp | −13.0pp | 1,625 |
| 0.3 | −17.2pp | −13.5pp | 1,153 |
| 0.4 | −19.7pp | **−14.0pp** | 979 |
| 0.5 | −17.8pp | −12.2pp | 817 |
| 0.6 | −14.7pp | −8.5pp | 808 |

Calibration removed roughly a third of the gap and stalled. WR and RB both sit within a
few points on the same target; this is specific to TE.

**Ruling: Phase 6 computes no EV for TE receptions below `t = 2.5`, enforced
programmatically, not as a documentation caveat.**

Three reasons for the strong form.

1. **PROJECT.md's rule applied literally.** "No EV number gets computed on top of an
   uncalibrated model." A 12–14pp gap across the belly of the distribution is
   uncalibrated. The rule does not have a clause for "uncalibrated but only a bit."
2. **Per D-0035, this is not a safe-direction miss.** It under-states `P(over)` by
   14 points, which over-states `P(under)` by 14 points. On a posted TE receptions under
   at 1.5, the model would report large edge that does not exist. That is the single most
   likely way this project loses money in its first live week.
3. **A caveat in a document gets lost; a guard in code does not.** This project has
   already produced three defects that survived because the check that would have caught
   them lived somewhere other than the code path.

**Not tuned away, deliberately.** The Phase 4 agent was told explicitly not to keep
tuning at it, and declined to ship a more elaborate calibrator without the scrutiny the
current one received. A calibrator tuned until the backtest looks good is overfitting
with extra steps. The honest position is that this slice is not priceable yet and is
excluded until a fix is built and independently verified.

**Hypothesis on file for whoever fixes it**, from the Phase 4 agent and not yet proven:
one scalar map per position group is fitted across all five receptions thresholds
(1.5–5.5), so if the same raw probability carries a different true bias depending on
which threshold produced it, a single map cannot separate the two corrections. TE
receptions at low thresholds plausibly mixes a blocking-TE-who-catches-one population
with a receiving-TE population. The suggested remedy — isotonic fitted per threshold, with
a running max down the threshold axis to preserve monotonicity in `t` — is recorded but
carries a proof obligation nobody has discharged.

---

## D-0037 — The report asserted a conclusion its own data no longer supported

**Date:** 2026-09-22 · **Phase:** 5 · **Type:** orchestrator finding — fixed by the orchestrator directly

After D-0034's guard was applied and the models retrained, `rushing_yards / OTHER` fell
back to `identity` and the degenerate-calibrator audit came back **clean** — verified by
running the gate's own `detect_degenerate_calibrators` against the production manifest: no
flags.

The regenerated report nonetheless still read:

> One exclusion... carries a **degenerate production calibrator** (none)... **Do not price
> a WR/TE rushing-yards prop from this model until this is fixed.**

The exclusion paragraph in `findings.py` was **hardcoded**, not derived from the audit
result. The individual finding below it was properly conditional; the verdict at the top
was not. The giveaway was the method rendering as "(none)" — the template interpolating an
empty flag list and carrying on regardless.

**Why this earns an entry rather than a quiet fix.** The report is the artifact a human
reads to decide what is safe to price. One that confidently states a stale conclusion is
the same class of defect as a gate that measures a path production does not serve
(D-0027's sibling): the instrument disagreeing with the thing it measures. Had the flag
gone the other way — audit dirty, narrative clean — it would have read as a green light
over a real defect.

**Fix:** the verdict's lead and its exclusion paragraph are now derived from
`prod_flags`. With flags, it names them and says do not price that combination. Without,
it reports the audit as clean and explains what the check is for, so the absence of a
finding is legible as a check that ran rather than a check that was omitted.

The standing caveats (D-0035's no-safe-direction rule, D-0036's coded TE exclusion) are
now rendered from the rulings rather than narrated ad hoc, so the report and
`DECISIONS.md` cannot drift apart.

**Rule going forward: a generated report states conclusions computed from its own data.**
Narrative asserted alongside the data instead of derived from it is a defect, however
accurate it happens to be on the day it is written.

---

## D-0038 — Phase 5 PASSES, qualified. Phase 6 is unblocked with two binding constraints

**Date:** 2026-09-22 · **Phase:** 5 · **Type:** gate ruling

**Verdict: qualified pass.** The composed probability
`P(active) x P(used|active) x P(X > t | used)` — the quantity that becomes a price, and
the thing nothing before this phase had tested as a unit — is honest enough to compute EV
on, for every target and position except the one excluded below.

**Evidence, all independently verified by the orchestrator rather than accepted on report:**

- **Production wiring: PASSED.** Recomputing raw survival from the real boosters and
  applying the manifest's declared calibrators reproduces `Predictor.predict_over`
  exactly, max |diff| = 0.0. The gate measures the path production serves.
- **Leakage audit: four checks, all clean.** Zero off-by-one mismatches on an independent
  re-derivation across 84,649 rows; zero `observed_at >= kickoff` violations against each
  player's own game; the D-0027 nullness regression holding at 0.29%/0.00%; same-week
  correlation topping at 0.530 against a 0.75 alarm line.
- **Degenerate-calibrator audit: clean**, zero flags, after D-0034.
- **Beats the naive baseline** in all 9 walk-forward seasons for all 3 targets.

### Binding constraint 1 — TE receptions below `t = 2.5` is not priced

Enforced in code, per D-0036. A 12–14pp gap is uncalibrated, and PROJECT.md's rule has no
clause for "uncalibrated but only a bit."

### Binding constraint 2 — the interval-coverage shortfall is the headline weakness

Two-sided coverage against an 80% target:

| target | raw | calibrated |
|---|---|---|
| rushing_yards | 77.2% [76.2, 78.2] | **73.0%** [72.1, 74.0] |
| receiving_yards | 78.1% [77.3, 78.9] | 76.6% [75.8, 77.3] |
| receptions | 78.2% [77.3, 79.1] | 77.6% [76.7, 78.4] |

**Calibration improved threshold honesty and made interval coverage worse**, most sharply
on rushing yards. That is a real trade, not an artifact: pushing mid-range probabilities
up to fix under-prediction narrows the implied p10–p90 band. The intervals are too narrow
— the model is overconfident about the *range* even where it is well behaved about
specific thresholds.

This is tolerable for the project's actual job, because a prop is priced at a posted
threshold and threshold calibration is what governs that number. It is **not** tolerable
as an unstated fact, because every CI is ~2–7pp short of nominal and anything downstream
quoting an interval inherits that. **Phase 6 and Phase 7 must not present a p10–p90 band
as an 80% interval.** Report it as the measured 73–78%, per target.

Also binding, from the same methodology finding: the **naive pooled coverage number
(~90%) is not a valid test** and is never to be quoted as one. 85–91% of rows have
`p10 = 0` by construction, which collapses the check into a one-sided test of p90 alone.
The gate's own first draft made this mistake and caught it; the correction stands as
project policy.

### What Phase 5 actually found

Four defects, and **all four were in the validation and serving layer rather than in the
model**: a gate scoring a path production did not serve; a calibrator that had stopped
being a function of its input; a report asserting a conclusion its own data no longer
supported; and one genuine model-level miscalibration (TE), which is excluded rather than
tuned away.

That the adversarial pass found more wrong with the instruments than with the model is
weak evidence the model is sound, and strong evidence that running this phase as a
formality would have shipped three broken instruments and a confident green light.

**No market-beating claim is made or implied anywhere.** The line archive is empty. This
report establishes calibration only.

---

## D-0039 — The pipeline could not project an unplayed week (orchestrator finding, blocker)

**Date:** 2026-09-22 · **Phase:** 2/live · **Type:** orchestrator finding — fixed by the orchestrator directly

Found on the first attempt to project a real upcoming week (2026 week 3) rather than a
historical one. **Everything validated cleanly for five phases and none of it would have
worked on a Sunday.**

**Symptom.** Week 3 projections put Justin Jefferson at 0.8 receiving yards and Jahmyr
Gibbs at 0.4 rushing yards. Player *ordering* was correct — St. Brown, Jefferson, Lamb,
Gibbs, Henry, Taylor at the top — so the model knew exactly who the good players were and
priced them all at nearly zero. `p_active` was ~0.10 for all 501 players against ~0.98 in
weeks 1–2 of the same season.

**Cause.** `load_trailing_snap_share` built its row skeleton from `snap_counts`, which
only has a row for a game that has *been played*. For an unplayed week every player
simply fell out of the frame, took a null trailing snap share, and was scored by the
availability model as someone with no history at all.

**Why five phases of validation missed it.** Every backtest row is a played game, so the
row is always present. The defect is invisible in any test that scores history and
appears the instant you score a future week. This is the same failure family as D-0027 —
a pipeline that works because the outcome happens to be there — and it is the most
consequential instance of it, because it made the tool useless for its actual purpose
while every historical metric stayed healthy.

**Fix.** The row skeleton is now the roster population (`rosters_weekly`) left-joined to
`snap_counts`, so an unplayed week keeps its row and merely has no value yet. The
existing `shift(1)` then computes week N's trailing value from weeks < N, which is what
it should always have been doing.

**A semantic decision the fix forces.** A rostered player with no snap row for a week
that *has* been played took zero offensive snaps — his share is 0.0, not unknown. Nulls
are therefore filled with 0.0. Leaving them null would let the rolling mean skip them and
report a player who has missed two of his last three games at his played-games average,
overstating the very role the availability model exists to judge.

**This changes historical numbers, and that is correct, not collateral damage.** Pooled
`p_active` for 2026 weeks 1–2 moved 0.979 → 0.890 and 0.987 → 0.915. The new value is the
honest one. Models are retrained and the Phase 5 gate must be re-run; Phase 2's published
calibration figures are superseded by whatever the re-run measures.

**Result:** 2026 week 3 now scores `p_active` at 0.948 median with
`p_active_source = 'roster'` for all 501 players, against 0.102 and `'prior'` before.

**Standing lesson, worth more than the fix:** a backtest cannot detect a feature whose
*rows* depend on the outcome, only one whose *values* do. Any frame assembled from a
table that exists only post-game needs an explicit test that it still produces rows for
an unplayed week.

---

## D-0040 — Audit: every module checked for the D-0039 row-skeleton bug

**Date:** 2026-09-22 · **Phase:** live · **Type:** the orchestrator audit

After D-0039 turned up in two modules, every frame in the codebase built on a post-game
table was audited — structurally (16 `FROM player_stats` / `snap_counts` / `pbp` sites)
and empirically (every numeric feature's null rate and median on the unplayed week versus
the last played week, same players).

The empirical test is the one that generalizes and is worth keeping: **a feature whose
rows depend on the outcome shows up as a null spike on the unplayed week and is invisible
in every historical metric.**

| module | verdict |
|---|---|
| `signals/availability.py` — `load_trailing_snap_share` | **was broken**, fixed (D-0039) |
| `signals/usage.py` — `load_trailing_usage_shares` | **was broken in two places**, fixed (D-0039) |
| `features/environment.py` — `_OPP_RANK_SQL` | **was broken**, fixed here |
| `features/opportunity.py` | **clean** — already `FROM population LEFT JOIN ...` |
| `signals/beneficiary.py` | not this bug; a separate live gap, below |
| `availability.load_active_labels`, `usage.load_full_population_touches` | **correct as-is** — training labels, post-game by definition, never features |

**`features/environment.py`:** `pts_allowed` was built from `player_stats`, so a defense
had a row only for a week it had already played, and the trailing window had nothing to
attach to — `opp_pos_rank_L4` came back **100% null** for week 3. The skeleton is now the
schedule, which is known months ahead, left-joined to points allowed, which is not. Bye
weeks still correctly produce no row, because a team with no game has no schedule row.
Now 0% null, median rank 16.0.

**`features/opportunity.py` was right all along**, built `FROM population p LEFT JOIN`
every post-game table. Worth recording: the module carrying all the Tier-1 features had
the correct pattern from the start, while three others did not — so this was never a
project-wide misunderstanding, just an inconsistency nobody could see without projecting
a real future week.

**Weather (`wind`, `temp`) is 100% null on the unplayed week and that is correct, not a
bug.** Historical weather comes from play-by-play, and there is no forecast source by
design (Phase 1, deliberately). We genuinely do not know Sunday's wind on Tuesday, and
`wind_is_missing` (D-0007) is exactly the mandatory companion for it. **But see D-0041:**
its *meaning* shifts at inference, which is a real problem and is recorded separately.

---

## D-0041 — `wind_is_missing` means something different at inference than in training

**Date:** 2026-09-22 · **Phase:** live · **Type:** orchestrator finding, medium — open

In training, `wind_is_missing = True` overwhelmingly means **indoor**: Phase 0 measured
that of 103 games missing wind in 2024, 98 were domes or closed roofs. The model has
therefore learned that flag as approximately "dome, no weather effect."

At inference on an upcoming week it is `True` for **every** game, indoor and outdoor
alike, because no game has been played and weather comes from play-by-play. The feature
silently changes meaning between fit and serve — textbook train/serve skew.

The damage is bounded: `roof` and `is_indoor` come from `schedules` and *are* available
for a future game, so the model can still distinguish a dome from an open stadium through
those. But any weight the model placed on `wind_is_missing` itself is being applied
wrongly to every outdoor game we project.

**Not fixed. Options, for a later ruling:** drop `wind_is_missing` in favour of `roof`
alone, which carries the honest information and does not shift meaning; or add a
`weather_unknown` flag distinct from `wind_is_missing` so the two states are separable;
or accept it, given environment features are weighted low by design. Recorded now because
it is precisely the class of thing that is invisible until someone asks why an outdoor
game in a gale looks like a dome.

---

## D-0042 — Beneficiary signals cannot fire for an upcoming week

**Date:** 2026-09-22 · **Phase:** live · **Type:** orchestrator finding, medium — open

`beneficiary.py` triggers on `rosters_weekly.status == 'INA'` — the confirmed inactive
list, published about 90 minutes before kickoff. For an upcoming week nobody is INA yet,
so **zero beneficiary rows exist for 2026 week 3** (57 and 83 for the played weeks 1–2).

This is not the D-0039 row-skeleton bug. The historical archive is built correctly and the
module is explicit that `INA` is a historical label. But it means a signal PLAN.md
singled out as important — "carries, targets, and red-zone work go to three different
players more often than not" — contributes **nothing** to a live projection. If a starting
back is ruled Out on Friday, his work is not routed to anyone.

**The fix is small and the pieces already exist:** the uplift magnitudes are already
learned from history; only the *trigger* is retrospective. At inference it should fire on
`report_status == 'Out'` (and arguably `Doubtful`, at its measured 1.21% active rate),
which is available on the Friday report and is genuinely pre-kickoff. The historical
archive keeps using `INA` so the estimates stay ground-truth.

Deferred rather than done, because it changes signal semantics and deserves its own pass
with the same scrutiny the rest of this has had.

---

## D-0043 — Beneficiary trigger now fires on the injury report for unplayed weeks

**Date:** 2026-09-22 · **Phase:** live · **Type:** fix for D-0042

`beneficiary.py` triggered only on `rosters_weekly.status == 'INA'` — the confirmed
inactive list, published ~90 minutes before kickoff — so it produced **zero rows for an
upcoming week** and contributed nothing to a live projection.

**What the architecture allowed, and what it did not.** Candidate *discovery* compares a
teammate's realized share against his trailing baseline, so it is inherently
retrospective and stays that way. But `_control_uplift_and_confidence` already learns a
reusable table of `(absent, beneficiary, work_type) → uplift` from real absences, and
that is exactly what an upcoming week needs. **Only the trigger had to move forward; no
magnitude is invented.**

`forward_absent_events` fires on `report_status IN ('Out', 'Doubtful')`, available on the
Friday report. Treating those as absences is a measurement, not an assumption — Phase 2
measured **Out at 0.07% active and Doubtful at 1.21%**. **`Questionable` is excluded**:
at 64.6% active it is not an absence, and reassigning a starter's workload on a coin flip
would be worse than reassigning none.

**Confined to unplayed weeks, and this mattered.** The first version applied the forward
trigger everywhere and inflated the archive **9,264 → 25,275 rows**, because for a played
week it emitted every historically-learned pair regardless of whether that beneficiary
actually got the work. History must record what happened; the learned expectation is only
correct where no outcome exists. `_unplayed_weeks` (scheduled weeks with no snap-count
data) now gates it, and the archive is back to exactly 9,264 — unchanged, so no earlier
validation is invalidated.

Also fixed: the `absent_team` lookup filtered on `status = 'INA'`, which would have left
every forward row with a null team and therefore no kickoff. It only ever needed to answer
which team the player was on.

**Verified synthetically, not asserted.** The path **cannot** be exercised against real
data yet — 2026 week 3 still has no injury report published, so it correctly emits zero
rows today and will activate when the Friday report lands. Four tests pin the behaviour
instead: Out and Doubtful fire, Questionable does not, a reported-Out player with no
trailing role produces nothing, and no week carrying snap data is ever classified
unplayed. 26 signals tests pass.

**Honest limitation:** a player who has never previously missed a game has no learned
pairs, so his absence routes to nobody. That is the correct output when there is no
evidence, but it means the signal is weakest exactly for a season-ending injury to a
durable starter — the case where the workload shift is largest.

---

## D-0044 — The row-skeleton bug is now guarded by a test, not a memory

**Date:** 2026-09-23 · **Phase:** live · **Type:** design ruling

D-0039 was found by hand and fixed in three modules. A hand-found bug fixed by hand comes
back. `tests/test_live_projection.py` converts the audit into a standing guard:

| test | what it catches |
|---|---|
| `test_features_exist_for_an_unplayed_week` | the table has no rows at all for the week we want to predict |
| `test_no_feature_null_spikes_on_an_unplayed_week` | any feature populated when played, null when not — the D-0039 signature |
| `test_p_active_is_not_collapsed_on_an_unplayed_week` | the exact symptom: median `p_active` at 0.10 instead of ~0.95 |
| `test_projection_magnitudes_are_sane_on_an_unplayed_week` | end-to-end through the real `Predictor`; top receiver under 40 yards fails |

**The guard was verified to fail, not just to pass.** A test that has never failed proves
nothing. The bug was reproduced in a scratch database — trailing features nulled and
`p_active` forced to 0.10 for the unplayed week — and both detectors fired: a 100% null
spike, and the collapsed median. Only then was it trusted.

`wind` and `temp` are exempt and named as such: weather comes from play-by-play, this
project has no forecast source by design, and we genuinely do not know Sunday's wind on
Tuesday. Exempting them by name rather than loosening the threshold keeps the guard sharp
for everything else.

The tests skip loudly when the warehouse has no unplayed week, so they are honest
out-of-season rather than silently vacuous.

---

## D-0045 — `live-projection` skill added

**Date:** 2026-09-23 · **Phase:** live · **Type:** design ruling

The four existing skills — `nflverse-ingest`, `injury-signal-parsing`,
`projection-methodology`, `backtest-protocol` — cover acquiring data, parsing signals,
what drives a projection, and how to validate one. **None covers inference**, which is
where every defect of the last two days lived.

The live-projection skill note records the three rules that were learned
expensively:

1. **Rows from what is knowable, values from what happened.** Build on `rosters_weekly` or
   `schedules`, `LEFT JOIN` the post-game table. Includes the null-filling semantics and
   why the upcoming week's own null is harmless.
2. **Check the tense of every trigger.** A signal keyed on something published after the
   event cannot fire for the week you want. Move the trigger forward, never the
   magnitudes, and confine the forward path to unplayed weeks.
3. **A feature can change meaning between fit and serve** — `wind_is_missing` is "dome" in
   training and "not played yet" at inference (D-0041, still open).

It also carries the three checks to run before calling a projection usable, what is
legitimately unknowable and must not be imputed, and the fact that a projection built
before Friday has no availability signal at all.

**Why a skill rather than a comment:** agents read skills before working. These lessons
are invisible in the code they would otherwise touch — the wrong version of every one of
them looks completely ordinary.

---

## D-0046 — Four experiments, one accepted. The bar did not move.

**Date:** 2026-09-24 · **Phase:** improvement · **Type:** experiment results

Design spec `docs/specs/2026-09-24-conditional-accuracy-and-news-design.md`,
approach 2 of 3, approved in conversation.

**A0 — conditional projection. Shipped.** The board displayed
`E[X] = P(active and used) x E[X | used]`, an expectation averaged over worlds where the
player does not play, while a reader asks "what does he do on Sunday". Measured over
2022–2026 among players who went on to play, the unconditional figure ran **+8.40
receiving yards and +7.79 rushing yards low**; conditioning removes almost exactly that.
Not an accuracy gain — MAE unchanged — a correctness fix to which question is answered.

One thing the aggregate bias had hidden: on ATL@GB, Watson gains +6.8 yards from
conditioning while Tucker Kraft gains +24.3, both at `P(active) = 0.98`. The difference is
`p_used_given_active`, not availability. The old column was discounting a volatile-usage
tight end as though he might not play, and **conflating "will be inactive" with "might
have a quiet role" is exactly what a reader does not do when they see a low number.**

**E1 — expected target share. Rejected, twice over.** Its inputs come from
`participation`, which has **zero 2026 rows**; it cannot be computed for any week worth
projecting. Separately it is redundant: all nine candidate inputs are already model
features, so an explicit expected-share term is a *linear* recombination of what a
gradient-boosted model already combines non-linearly. Measured lift over trailing share
alone: **1.83%**.

**E2 — garbage-time stripping. Rejected on four tests.** −3.0% replacing the trailing
share, −0.15% added as a feature, −0.13% on a season-to-date window where sample size is
not binding. **Two of my own explanations were wrong and both were tested rather than
asserted:** garbage time is not persistent (team week-over-week **r = −0.018**), and the
longer window that should have rescued the sample-size argument made it slightly worse.
What remains is the plain reading — garbage-time production counts in the box score being
predicted, so excluding it from the input discards real information. The heuristic comes
from work measuring *true talent*, a different quantity from *what the box score will
say*.

**E3 — post-injury role suppression. Rejected.** Snap-share ratio 1.012 returning vs 1.005
control; target-share ratio 0.990 vs 0.974; bootstrap on the per-player difference
**+0.011, 95% CI [−0.053, +0.074]** — straddles zero and the point estimate is the wrong
sign. The industry claim compares a returning player to his healthy peak; against his own
trailing form there is no effect, and a genuinely limited player is inactive rather than
in this sample.

**E4 — early-season shrinkage. ACCEPTED, rushing yards only.** Slope of actual on
predicted in weeks 1–3: rushing **0.931** [0.885, 0.979], receptions 0.919 [0.869, 0.965],
receiving 0.999 [0.956, 1.038]. Only rushing cleared the MAE bar. **The direction reverses
by week 6** (slopes > 1), so this must never be applied season-wide — a blanket version
would degrade most of the year.

Receptions had the worst slope and still showed no MAE gain, which is worth recording:
**slope miscalibration and MAE are not the same quantity.** An 8% slope error on something
averaging ~3 with integer outcomes is a fraction of a reception, inside the noise. Only
MAE was the criterion.

---

## D-0047 — The frozen-design holdout is now mandatory for every experiment

**Date:** 2026-09-24 · **Phase:** improvement · **Type:** design ruling — binding

Walk-forward validation proves the **model** did not see the future. It does **not** prove
the **analyst** did not.

E4's design — "weeks 1–3", "slope shrinkage" — was selected after inspecting a diagnostic
computed across every season. That is researcher degrees of freedom, and walk-forward is
structurally blind to it, because the leakage sits in hypothesis selection rather than in
the fit.

**Ruling: every experiment must pass two tests.**

1. **Walk-forward** — model trains only on prior seasons; improvement's CI excludes zero
   after Bonferroni correction.
2. **Frozen-design holdout** — re-derive the design from seasons ≤ 2022 only, freeze every
   parameter, apply unchanged to 2023–2026. It must survive there.

E4 passed both:

| test | result |
|---|---|
| walk-forward | 9/9 seasons, +0.1096 MAE, 98.75% CI [+0.0367, +0.1829] |
| frozen holdout | 4/4 seasons, +0.1176, 98.75% CI [+0.0103, +0.2240] |

**The held-out interval is much wider and its lower bound sits near zero** (+0.010 against
+0.037). That gap *is* the cost of researcher degrees of freedom, appearing honestly
rather than being hidden — and it is the number a reader should weigh.

Step 1 of the holdout also confirmed the design would have been chosen identically from
pre-2023 data: rushing showed slope 0.913 [0.849, 0.988] on ≤2022, and receiving correctly
did **not** qualify (1.006 [0.945, 1.061]).

**Also binding from this round: check live-season input availability before building.**
E1 died on it. A feature that cannot be computed for the week you want to project is
worthless however well it backtests.

This project has repeatedly produced defects that survived because the check lived
somewhere other than the mistake. This is that pattern one level up, and the holdout is
the check placed where the mistake would be.

---

## D-0048 — Phases 6 and 7 as specified are cancelled (recording a decision made 2026-09-22)

**Date:** 2026-09-28 (backdated record) · **Type:** scope ruling

The user ruled on 2026-09-22 that this project produces **projections only** — no posted
lines, no de-vig, no expected value, no market comparison. Phase 6 is cancelled outright;
Phase 7's EV board is replaced by a projections board (`gridiron report`, shipping since
2026-09-23).

**Recorded six days late, which is itself the finding.** The audit found the cancellation
lived in three lines of STATUS.md and **nowhere else** — no DECISIONS entry among 47,
while PROJECT.md still tells every agent the output is "the de-vigged market
probability, and the edge between them", PLAN.md still specifies Phases 6–7,
README still advertises EV ranking, and `contracts/lines.md` opens by saying Phase 6
"does not start until the Phase 5 calibration gate passes" — a gate that has since passed,
making the contract read as an unblocked instruction.

In a codebase whose operating model is *"agents read the contracts first"*, that is the
defect most likely to cost someone an entire phase building a cancelled deliverable.

`contracts/lines.md` is **retained**, not deleted: its research on why no free prop-line
source exists is the reason nobody re-litigates it. It gets a cancellation banner instead.

---

## D-0049 — E4 is DISABLED. It was validated on a population it is not served to.

**Date:** 2026-09-28 · **Phase:** improvement · **Type:** reversal of D-0046

**E4 made rushing projections worse in production, in every season tested.**

| population | n | MAE change | 95% CI | seasons improved |
|---|---|---|---|---|
| **validated on** (`actual > 0`) | 3,428 | **+0.1008** | [+0.0595, +0.1447] | **10/10** |
| **actually served** (all RB/QB, wks 1–3) | 6,326 | **−0.4113** | [−0.4366, −0.3874] | **0/10** |

Four times the magnitude, opposite sign. Verified independently by the orchestrator against the live
manifest parameters (`slope 0.9298, centre 30.05`).

**Mechanism.** `fit_all` filters to `actual > 0`, silently operationalising "played" as
"gained positive rushing yards". `Predictor._conditional_mean` applies the result to every
`rushing_yards` row in weeks 1–3, gated only on target and week — no position, usage, or
range gate. 58% of served rows are backups and committee backs with `touches < 3`, whose
raw prediction already averages **19.3 yards against 0.9 actual**. Shrinking pulls that
*toward* the 30.05 centre, worsening an over-prediction that was already the problem.

**Why both acceptance tests missed it.** Walk-forward and the frozen-design holdout are
different tests of the same thing: whether the *design* generalises across time. Neither
asked **which rows the code path touches**. I built a second test specifically to catch
what the first could not see (D-0047), and both looked in the same place.

**This is D-0047's own lesson, violated in the experiment whose write-up invokes it:**
*"this project has repeatedly produced defects that survived because the check lived
somewhere other than the mistake."*

**Ruling: `ELIGIBLE_TARGETS = ()`.** The module stays, with the measurements in its
docstring, because the finding is worth more than the feature. Two tests pin the disable.

**Re-enabling requires a third mandatory test, now added to the protocol: evaluate on the
population the code actually serves, not the population the parameters were fitted on.**
A feature validated on a filtered slice must be gated to that slice at inference, or
validated without it. E4 could return gated on `touches >= 3` — but only after that test
exists and passes.

---

## D-0050 — Acceptance protocol: three tests, not two

**Date:** 2026-09-28 · **Type:** design ruling — binding

| # | test | catches |
|---|---|---|
| 1 | **Walk-forward** | the model seeing the future |
| 2 | **Frozen-design holdout** | the *analyst* seeing the future (D-0047) |
| 3 | **Serve-population evaluation** | the *evaluation* seeing a different population than production (D-0049) |

Test 3 states: **measure the change on exactly the rows the inference code path will
touch.** If a parameter is fitted on a filtered subset, either gate inference to that
subset or evaluate on the unfiltered one. A result that holds on the fit population and
reverses on the serve population is not a weaker result — it is the opposite result.

Three tests now exist because three distinct blind spots have each shipped a defect. Each
was added after the previous set proved insufficient, which is the honest reason to
believe a fourth will eventually be needed.

---

## D-0051 — The credentials rule meant "no paid vendors", not "no user logins"

**Date:** 2026-10-08 · **Type:** rule clarification by the user

PROJECT.md read: *"No API keys. No accounts. No signups. No quota'd free tiers. There is no
`.env` for credentials in this project."*

I read that as a blanket ban and **refused a fantasy-league integration on it**, telling
the user that connecting a private ESPN league would require session cookies and therefore
violate their own rule. The user corrected me: the rule was about **paid API/data keys,
tracking and hosting** — not about using their own fantasy login to read their own roster.

**Ruling, as clarified:**

- **Still forbidden:** paid data vendors, odds APIs, quota'd free tiers, hosted or billed
  services of any kind. Nothing about this project costs money or depends on a vendor
  relationship.
- **Permitted:** the user's own account credentials, for reading the user's own data.
  An ESPN session cookie is a login, not a data purchase.

**Handling rules, recorded because this is the project's first credential of any kind:**

- Credentials live in `.secrets/` (now gitignored and verified) or the environment. Never
  in the repo, a committed file, a Parquet cache, a log line, or a generated report.
- **An agent never asks the user to paste a credential into conversation** — the
  transcript is retained. The user writes the file themselves; `.secrets/README.md`
  explains how.
- A missing credential degrades to "that source is unavailable", never a crash and never
  a silent empty.

**Why this earns an entry rather than a quiet edit.** The wording cost a real refusal, and
it would have cost the same refusal every future session — the ban on credentials is one
of the first things PROJECT.md states and every agent reads it. The general lesson is
that a rule written as an absolute ("no accounts") to express a narrower intent ("nothing
paid") will be enforced as the absolute, by me and by every agent dispatched after me.

Feasibility, verified before asking:

| platform | works | note |
|---|---|---|
| Sleeper | yes, **no credential at all** | read API is public; `gsis_id` only 19.3% populated, so match on name+team — 439/469 = **93.6%** of our roster |
| ESPN private | yes, with `espn_s2` + `SWID` | now permitted under this ruling |
| Yahoo | yes, with OAuth | heavier setup; only if that is where the league lives |

---

## D-0052 — Beneficiary features leaked the outcome; rebuilt outcome-blind

**Date:** 2026-10-15 · **Phase:** audit remediation · **Type:** blocker fix — supersedes the
candidate-discovery method of D-0021/D-0026 and the separate forward path of D-0042/D-0043

**Finding (AUDIT.md A1).** A historical beneficiary row existed only if the beneficiary's
share **in the game being predicted** rose at least 3 points over his trailing baseline
(`compute_beneficiary_events`). So `beneficiary_carries/targets/rz` encoded the outcome:
among 33,607 player-weeks with zero touches, the features were nonzero 0.0% / 0.0% /
0.02% of the time, against 3.8% / 6.1% / 5.4% for players who touched the ball. The pair
magnitude was averaged over every season, future ones included. The gate scored those
features; live weeks used a different trigger (the injury report) on the learned table,
so serving fed the model a distribution it had only seen on outcome-confirmed rows.
D-0027 caught the same pattern encoded as null/not-null; this one hid as zero/nonzero.

**Ruling.** One code path for every week, played or not:

- **Trigger:** the absent player is designated Out or Doubtful on that week's report and
  has a genuine trailing role — what serving already used.
- **Candidates:** every teammate rostered that week, whatever he went on to do.
- **Magnitude:** the D-0021 control estimate for that pair, from weeks **strictly before**
  the one predicted (an as-of join that excludes the week itself). `INA` is used only as
  the label for past weeks.

Pinned by `test_beneficiary_estimate_never_sees_the_week_it_predicts`,
`test_beneficiary_feature_is_not_conditioned_on_the_beneficiary_playing`, and the
production-code poisoned-week test in `tests/test_leakage_invariance.py`. Beneficiary
rows fell from 9,108 (2016-25) to ~3,200 (2016-26): the old count included every
outcome-confirmed row. `rosters_weekly` carries no INA before 2019, so no pair can be
learned from 2016-18 and the features are zero there (AUDIT.md D6).

**Consequence:** every Phase 5 number before 2026-10-15 was scored on leaked features
and is superseded by the re-run recorded in D-0056.

---

## D-0053 — The composition gets its third term; one implementation; one calibrator pool

**Date:** 2026-10-15 · **Phase:** audit remediation · **Type:** design ruling

**Third term (AUDIT.md H4).** `P(X>t) = p_active·p_used·P(X>t|used)` gave probability 0
to any outcome from an active player with fewer than 3 touches. That is 16.0% of TE weeks
over 1.5 receptions and 15.3% of TE weeks over 19.5 receiving yards — the structural root
of the D-0033/D-0036 low-threshold under-prediction. Now:

```
P(X > t) = p_active × [ p_used × P(X>t | used) + (1 − p_used) × P(X>t | active, not used) ]
```

The not-used term is the empirical per-position distribution among active, not-used weeks,
fit per fold on training seasons only (full history for production, stored in the
manifest). "Active" is Phase 2's label (offense snaps > 0) or any touch.

**One implementation (H3).** The composition lived in three places (training, the gate,
`Predictor`). It now lives in `models/compose.py` and all three call it.

**One calibrator pool (H3).** Training fit production calibrators on 4-5 spot thresholds;
the gate fit its own on a 17/7-point grid, so the gate validated calibrators production
never served (`receiving_yards/RB`: gate isotonic, production identity). Both now use
`calibrate.CALIBRATION_THRESHOLDS`, and the gate compares its full-pool calibrators with
the manifest's (`production_calibrator_agreement`), replacing reliance on the
"max |diff| = 0.0" wiring check, which compared the code with itself.

**Certainty clip (B7).** A calibrator may not move a probability outside
`[min(raw, 0.01), max(raw, 0.99)]`: every isotonic map reached exactly 1.0.

**Reader-facing mean (F5).** The board's "If he plays" is now `E[X | active]`; it was
`E[X | 3+ touches]` under that label.

---

## D-0054 — D-0041 resolved: weather is not a model input

**Date:** 2026-10-15 · **Type:** ruling on D-0041 (open since 2026-09-22) and AUDIT.md A8

`wind`, `temp` and `wind_is_missing` are unknowable before kickoff (no forecast source, by
design), and "missing" meant "dome" in training but "not played yet" at serving. Dropping
only the flag (D-0041's first option) would leave the same skew in the raw `wind`/`temp`
NaNs, which LightGBM routes by the training-time meaning. So all three are removed from
the stage-two model inputs (`models/dataset.py`); they stay in the features table under
the contract. `is_indoor`, from the schedule, carries the honest part. Measured effect of
the skew before removal: receiving cond. mean |Δ| 0.39 yd mean, 1.34 yd p95.

Related: an upcoming game at a retractable-roof stadium had `roof = NULL`, so
`is_indoor = NULL` (19% of week-5 rows), a state training never saw. Such a game now takes
the stadium's modal recorded roof.

---

## D-0055 — Audit remediation: what else changed, and D-0036 is now enforced in code

**Date:** 2026-10-15 · **Type:** remediation record (AUDIT.md, 2026-10-14)

- **D-0036 enforced:** `Predictor.predict_over` returns NaN for TE receptions below 2.5
  (`distribution.UNPRICED`); the board renders it "excl.". Until today four documents
  said this was enforced in code and no code did it (H2).
- **Completed games only (H1):** `load_modeling_frame` joins to `schedules.result IS NOT
  NULL`. A missing box score is a 0 only once the game is over; unplayed games had been
  scored as zeros by the gate (≥505 week-4 rows on 2026-10-01) and fed into the
  production calibrator pool on every mid-week retrain. The `if True:` in `train.py` that
  sat under a comment claiming the filter is gone.
- **Playoff weeks (A2):** the usage and snap-share trailing windows are REG-only;
  playoff roster rows had entered as zero-usage weeks, deflating `p_used` by up to 18pp
  in weeks 1-3 for prior-season playoff teams.
- **Kickoffs are US/Eastern (A7):** they were labelled UTC, 4-5 hours early. A report row
  stamped at or after kickoff is now dropped, not re-timed with its designation kept.
- **Walk-forward calibration method (A9):** `P(active)`'s isotonic-vs-Platt choice for
  season S uses seasons before S only.
- **Live pipeline (H5/H6):** the current season is re-pulled on every ingest; `--refresh`
  re-pulls from the network rather than the Phase-0 snapshot; `report`/`weekly` default
  to the next unplayed week; the board shows per-team injury-report state and a
  data-as-of block, and says when a week has been played.
- **Track record (M1/E2/E4):** graded on `E[X | active]` per target, never on a frozen
  actual; a new append-only forward log records the served model's pre-kickoff numbers.
- **Credentials (E9):** httpx request logging pinned to WARNING; the CBS token travels in
  the query string and had been logged at INFO.
- **Tests:** the suite no longer writes to real `data/`, `models/` or `reports/` (a guard
  fails the run if it does) and makes no network call unless `--run-network`. Leakage
  and walk-forward tests now exercise production code, and were mutation-checked.
- **Scope:** the `lines`/`ev`/`backtest` stubs and Makefile targets are removed (D-0048).

---

## D-0056 — Phase 5 re-run after the remediation

**Date:** 2026-10-15 · **Type:** gate result — supersedes D-0038's figures

Re-run 2026-10-15 on the remediated pipeline (D-0052 to D-0055): signals, features and
models rebuilt from a fresh 2026 pull; models trained on completed games through 2026
week 5. 10 walk-forward seasons (2017-2026), n = 78,552 scored, completed games only.

**Verdict: qualified pass — and the first one on clean inputs.** Every earlier figure was
scored on leaked beneficiary features and on unplayed games counted as zeros.

| check | before (2026-10-01) | after |
|---|---|---|
| Served calibrators = gate's | not checked (pools differed; RB receiving served identity vs gate isotonic) | **agree, max \|diff\| 0.000** |
| Two-sided p10-p90 coverage, calibrated (target 80%) | 74.1 / 75.5 / 77.5% | **73.6 [72.6, 74.5] / 76.0 [75.2, 76.7] / 78.4 [77.5, 79.2]%** |
| TE receptions t=1.5, decile 4, calibrated gap | −11.3pp | **−6.4pp** |
| WR receptions t=1.5, decile 4 | −3.7pp | −1.6pp |
| TE receiving t=19.5, deciles 4-6 | −6.0 to −7.0pp | −5.9 to −7.3pp (unchanged) |
| QB rushing t=19.5, decile 5 | +5.1pp | **+10.4pp (worse; n=340)** |
| Degenerate-calibrator audit | clean | clean |

**Point accuracy fell, and that is the headline.** Pooled MAE improvement over the naive
baseline: rushing **+4.0% → −0.1%** (the model now loses to the baseline in 6 of 10
seasons), receiving **+7.9% → +2.4%**, receptions **+7.6% → +2.4%**. The likeliest
explanation is that most of the old margin came from the leaked beneficiary features
(D-0052), which told the model which players went on to get work. It is not isolated:
the same rebuild also removed weather (D-0054), added the not-used term, and changed
the early-stopping split. Per the backtest protocol, a model that ties the baseline is
reported as tying it.

**Standing rulings after the re-run:**

- D-0036 stays: TE receptions below 2.5 is still −6pp at decile 4 and is not served.
- Rushing yards: the probabilities pass the calibration gate, but the point projection
  is no better than a trailing-3 average. The board should say so.
- QB rushing at 19.5 is a named weak slice (decile 5 over-predicts by ~10pp).
- Calibration still widens the coverage gap on every target (raw rushing 78.2% →
  calibrated 73.6%): it corrects threshold bias, not interval width.

## D-0057 — Scheduled board on GitHub Actions; "If plays" column dropped from the board

**Date:** 2026-10-29 · **Type:** user ruling — departs from the hosted-services rule

**Scheduling.** The user chose GitHub Actions (private repo) over a local cron/launchd job
to run `gridiron weekly` Wednesday, Friday and Sunday mornings (`.github/workflows/weekly.yml`). This is a hosted service
on a quota'd free tier (2,000 Actions minutes/month on a private repo), which the hard
rules otherwise exclude. Nothing is billed while runs stay inside the quota; three runs a week
is far under it. Recorded so the departure is a decision, not drift.

What the workflow does and does not do:

- **Never retrains.** It serves the validated models committed on the `board-state`
  branch. Retraining and the gate stay local (`make build`), so the served calibrators
  are still the ones `make calibrate` checked.
- **State lives on `board-state`, not `main`:** `models/`, `forward_log.parquet`,
  `oos_predictions.parquet`, the news and rankings archives, and the latest
  `reports/week.html`. `main`'s `.gitignore` is unchanged. The forward log stays
  append-only across runs because each run starts from the branch's copy.
- **Raw nflverse data rides in `actions/cache`** — it is re-pullable, so losing the cache
  costs a slower run, not data.
- **Credentials** are repository secrets, exposed only to the build step as
  `GRIDIRON_ESPN_*` environment variables (`fantasy/credentials.py`). The user adds
  them; they are never committed. Missing secrets make the league unavailable on the
  board, not a failed run.

**Board.** The "If plays" (E[X | active]) column is removed from the lineup, bench,
Projections and Probabilities tables at the user's request. `pts_if_plays` is still
computed — `Exp pts` is built from it — and the per-player track record still grades the
"If he plays" prediction, since that is the number being forward-tested.

## D-0058 — Kubernetes deployment layer for CSC478, in `cloud/`

**Date:** 2026-11-05 · **Type:** user ruling — departs from the "no web server, no containers" rule

The user's CSC478 Cloud Engineering project (Deliverable 1) deploys Gridiron as three
FastAPI services on Kubernetes: preprocess (NodePort, API-key check), inference (3
replicas plus a metrics sidecar) and storage (SQLite on a PersistentVolumeClaim). It lives
entirely under `cloud/` with its own pinned requirements, images and `make cloud-*`
targets. The CLI, the warehouse and the calibration gate are untouched, and nothing
under `src/gridiron/` imports from it.

- **The served model is the baseline, not the calibrated pipeline.** Inference averages a
  player's last four games (`baseline-last4-v1`), as Deliverable 1 specifies. Its numbers
  have not been through the gate and must not be read as calibrated projections.
- **Data is a pinned snapshot**, `cloud/services/preprocess/stats.csv`, built from the
  warehouse by `cloud/scripts/build_stats_csv.py` (2025 + 2026 thru week 7, REG, QB/RB/WR/TE).
- **The API key** is generated into `cloud/.api-key` (gitignored) and loaded into a
  Kubernetes Secret. It is never committed or printed.

Recorded so the departure is a decision, not drift.

## D-0059 — Cloud layer aligned with the CSC478 lectures; FABRIC RKE2 is the given platform

**Date:** 2026-11-05 · **Type:** user ruling, extends D-0058

The user asked that the cloud layer use the course's lecture material in its code and
in its deployment reasoning. The instructor provides the FABRIC template
(`ngo-classes/fabric`), which builds an RKE2 cluster with an NFS export on node1. That is
the platform the course gives every student, not a departure from Deliverable 1's
"K3s on FABRIC". k3d (K3s in Docker) remains the local rehearsal cluster.

What changed in `cloud/`, each traced to a lesson in `cloud/README.md`:

- Manifests split into `bootstrap/`, `app/{config,deployments,services,policy}/` and
  `storage/{local,fabric}/`, matching the milestone deliverable layout. The app layer
  can be deleted and reapplied (the lesson-04 reproducibility check) without touching
  the namespace or the Secret.
- FABRIC storage is a static NFS PV (Retain) on the course export, not a dynamic
  provisioner. The storage pod can reschedule to any node.
- Security: the namespace enforces Pod Security `restricted`; per-component
  ServiceAccounts mount no API token; a read-only viewer Role; NetworkPolicies allow
  only the designed call paths, egress included.
- Requests and limits were set from `kubectl top` measurements. The measurement found
  the inference exec probe costing 60-77m idle CPU; the probe was moved and slowed.
- Services listen on 80 with targetPort 8080; config moved into a ConfigMap; images
  bumped to 0.2.0.

Verified on the local k3d cluster: all ten demo steps pass, and reprovision comes back
clean. Not yet run on FABRIC.
## D-0060 — Hosted-LLM waiver summaries cancelled before being built; credential posture audited

**Date:** 2026-11-06

**The AI-summary plan is cancelled.** The scope floated on 2026-10-29 — a hosted-LLM API
summary for the top 50 waiver targets, consensus-sentiment bars, and attributed expert
quotes gathered by scraping ESPN, other sports sites and X — would have required the
user's own hosted-LLM API key in the pipeline. The user cancelled it before any of it was
written, and it is cancelled here so it is not rebuilt from the conversation.

It was never a close call: PROJECT.md's hard rules already say **"No paid or hosted LLM
calls in the pipeline. Rules and regex first."** A hosted summarizer on the user's key is
exactly that. The plan contradicted a standing rule and should not have been offered.
**No code, dependency, environment variable or workflow reference for it was ever
created** — verified by grep across `src/`, `pyproject.toml` and `.github/`: zero hits
for any hosted-LLM SDK import or API-key pattern. "Scrapping" it costs nothing.

**What carries the load instead, keyless.** The wanted *information* is mostly already
being collected and needs no model:

- **Per-player news** — seven feeds already archived (`data/raw/news/`: ESPN NFL, ESPN
  fantasy, CBS, PFT, Rotowire, Yahoo, ProFootballRumors). Rules and regex over headline
  text, which is what `signals/` already does for injuries.
- **Consensus** — `ingest/rankings.py` already pulls FantasyPros ECR
  (`ecr`/`sd`/`best`/`worst`/`start_sit_grade`/`recommendation`). That *is* an expert
  consensus with a real dispersion measure; it does not need synthesizing.
- **Fuzzy text, if ever needed** — a local model through Ollama is permitted, and the
  pipeline must keep working without it.

Scraped text stays data, never instruction (standing rule), so a summarizer reading
arbitrary sites and X would also have widened the injection surface for no measured gain.

**Credential audit (2026-11-06).** The user raised this believing the repo was public.
It is not — `dangan65/gridiron` is **private** (`visibility: PRIVATE`), and GitHub Pages
is not enabled, so nothing is served publicly. Verified, not assumed:

- **Nothing credential-shaped is in git history.** `git log --all -p` scanned across every
  branch for `sk-ant-*`, AWS keys, `espn_s2`, `swid` and `access_token` values: zero
  additions, ever.
- `.secrets/*` is gitignored with a single deliberate exception, `!.secrets/README.md`,
  which is a template carrying `<value>` placeholders only. The live
  `.secrets/espn.json` is untracked and mode 600.
- ESPN cookies on CI are **encrypted repository secrets**, not repo content. Only
  non-sensitive values are plain repo variables (`GRIDIRON_ESPN_SEASON`,
  `GRIDIRON_ESPN_TEAM_ID`), which is the right split.
- The `board-state` branch carries no credential strings (checked directly).

**One correction to the proposed mitigation.** Substituting a throwaway *league* would
not reduce exposure: `espn_s2` and `SWID` are **account-scoped session cookies**, not
league-scoped. They grant access to the whole ESPN account regardless of which league ID
they are used with. The only change that would actually narrow the blast radius is a
separate throwaway ESPN *account* invited to the league. Left as the user's call; the
current posture is not leaking anything.

## D-0061 — Pre-FABRIC audit of the cloud layer: what it found and what changed

**Date:** 2026-11-10 · **Type:** audit and remediation, extends D-0059

An audit before the first FABRIC deployment and the midpoint recording found the cloud
layer was not ready for either. Recorded because two of the findings contradict claims
this repo had already made.

- **The "zero-downtime rollout" claim did not reproduce.** D-0059 and `cloud/README.md`
  reported 786 requests with 0 failures from a single run. Re-run, 46 of 544 failed.
  Cause, from events and the container's `cpu.stat`: no startup probe, and a sidecar CPU
  limit (100m) sized from steady-state use, so liveness killed containers that were only
  slow to start. Fixed with startup probes, larger limits (sidecar 200m, preprocess
  500m, storage 300m), 3 s probe timeouts and an ordered shutdown. Four consecutive runs
  then failed 0 requests. **A single passing run is not to be reported as a result
  again; the docs now give the run count.**
- **The images could not have run on FABRIC.** They were arm64 (built on Apple Silicon);
  FABRIC nodes are amd64. `cloud/scripts/fabric-bundle.sh` cross-builds for amd64.
- **`deploy.sh fabric` would have failed twice on node1:** no `yamllint` there, and the
  template's `default/nginx-demo` already holds NodePort 30080. Both handled.
- **The FABRIC install failure of 2026-11-06 is diagnosed:** `update.rke2.io` returned
  404 for the "stable" channel. The local copy of the course template (outside this
  repo, `~/fabric`) now pins `v1.36.6+rke2r1`. The 2026-10-27 agent failure is not
  diagnosed.
- **The run-sheet described a vision change the grader never saw** (the sportsbook scope
  of D-0048, which predates Deliverable 1). Sections 1-2 of the demo run-sheet (kept outside the repo) now
  compare against the report itself and present its diagram first.
- Docs said NetworkPolicy allows two paths; it allows three.

Still true: nothing has run on FABRIC, and the FABRIC steps in `cloud/README.md` are
untested there.

## D-0062 — Submission readiness pass: a fresh-cluster deploy bug, and what was ruled

**Date:** 2026-11-10 · **Type:** audit and remediation, extends D-0061

Four report-only reviews (cloud layer, a live local run, docs against sources, repo
hygiene) were run before submission. Rulings:

- **`deploy.sh` could not deploy to a fresh cluster.** It ran a server-side dry run of
  `k8s/bootstrap/` before the namespace existed; the API server rejects the quota, limit
  range and RBAC with "namespaces gridiron not found", and `set -e` exits. Added in
  `6bba163`, two hours after the local namespace was created, so no run since had
  exercised the path, including the D-0061 audit. This would have been the first failure
  on FABRIC. Fixed: validate the namespace alone until it exists. `make cloud-lint` had
  the same pattern and the same fix. Verified by deploying to a new, empty k3d cluster.
- **The API key file could go missing while the Secret survived** (fresh clone against a
  running cluster, or re-running `fabric-upload.py`, which replaces the directory).
  `demo.sh` then ran all ten steps on an empty key, printed 401s, reported "SAME RECORD"
  for two identical error bodies, and exited 0. Fixed: `deploy.sh` restores the file
  from the Secret; `demo.sh` and `reprovision.sh` stop if the key is missing, and the
  demo checks one authenticated request before starting.
- **Demo steps 6 and 10 could pick a Terminating pod** after step 9's rollout and fail
  with exit 137. Fixed: pod selection skips pods with a deletion timestamp.
- **Docs.** `AUDIT.md` read as an open blocker with no pointer to its remediation;
  `STATUS.md` did not mention the cloud layer; coverage was quoted without its
  confidence intervals in three places; "three" and "four" services were both in use
  (three services plus a sidecar, four images). All corrected.
- **Overruled:** the recommendation to reword D-0061's mention of the demo run-sheet.
  It already says the run-sheet is kept outside the repo, and decision entries are not
  rewritten after the fact.
- **Not changed, stated:** `docs/midpoint-demo.md` is deleted at HEAD but remains in the
  pushed history. Removing it needs a history rewrite and a force push, which is the
  user's call.

Still true: nothing has run on FABRIC. The fresh-cluster path is now tested on k3d only.
