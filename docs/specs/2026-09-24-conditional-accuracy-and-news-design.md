# Conditional accuracy + news surface — design

**Date:** 2026-09-24 · **Status:** awaiting user review · **Approach:** 2 of 3 (presentation
fix plus targeted feature experiments), approved in conversation.

---

## Why

Out-of-sample testing on 2026 weeks 1–2 (1,033 player-weeks, model trained on 2016–2025
only) produced three findings that set this work's direction.

**1. The projection is systematically low for players who play, and it is structural.**
Among players who played (2022–2026 walk-forward, n=15,491 receiving):

| | signed error | MAE | hit ≥90% |
|---|---|---|---|
| Current (unconditional) | **+8.40 yd** | 18.89 | 64.6% |
| Divided by `p_active_used` | −3.61 | 19.78 | 40.5% |

The board shows `E[X] = P(active and used) × E[X | used]` — an expectation averaged over
worlds where the player sits out. A reader asks *"what if he plays?"*, a different
quantity. Dividing by the availability term removes the bias almost exactly (rushing:
+7.79 → −0.09) while leaving MAE unchanged. **This is a correctness defect in what is
displayed, not a precision failure.**

**2. The zeros are not where the error lives.**

| | share of rows | share of total absolute error |
|---|---|---|
| actual = 0 | 56–75% | 21–25% |
| actually played | 25–44% | **75–79%** |

Availability is largely solved. Three-quarters of remaining error is in projecting
players correctly known to play.

**3. The error is variance, not bias.** bias/sd ≈ 0.30–0.42. Published NFL projection
models report R² of 3–23% by position, and a 15-point projection typically carries a
90% interval of 4–38. Current median absolute error of 37–50% is normal for the sport,
not evidence of a broken model.

---

## Track A — conditional accuracy (backtestable)

### A0. The conditional projection

Add `predict_conditional_mean()` returning `E[X | plays and is used]`. The board's
headline projection becomes this, with `P(active)` shown beside it rather than folded in.

**Threshold probabilities stay unconditional.** "Will he exceed 39.5 yards?" genuinely
includes the world where he is inactive — a scratch loses that question. `P(>t)` is
calibrated that way and verified within 6.2pp out-of-sample; conditionalising it would
break the one property that held up.

| column | question it answers |
|---|---|
| Projection | what he does *if he plays* |
| P(active) | how likely that is |
| P(>t) | unconditional, including the chance he sits |

**Expected effect:** removes the +8.40 / +7.79 yd bias. MAE unchanged. The ≥90% hit rate
will **fall**, because the bar rises. Measured, among players who played: receiving
64.6% → 40.5%, rushing 65.3% → 47.4%, receptions 73.1% → 42.1%. That is the correct
direction and must not be read as regression — the projection got more right, not worse.

### A1–A4. Four experiments, one at a time

| # | Hypothesis | Build | Evidence for it |
|---|---|---|---|
| **E1** | Expected target share beats actual | Model target share from air yards, on-field-for-dropback proxy, formation; add **alongside** `target_share_L3`, not replacing it, so the model can weigh both and importance shows which it prefers | PFF: predicted share is more stable year-over-year than actual and better predicts future actuals |
| **E2** | Garbage time pollutes trailing stats | Strip plays outside 5–95% win probability from trailing windows | Game script drives 64% of team scoring; trailing-by-17 target volume does not repeat |
| **E3** | Returning players are active but diminished | Flag the 1–2 games after a missed week; learn snap-share suppression | A receiver back from soft-tissue may be active without his normal route share — binary active/inactive misses this |
| **E4** | Early season needs shrinkage | Empirical-Bayes shrink weeks 1–3 toward position/role priors | Weeks 1–2 skill was half the pooled figure; EB shrinkage reports ~16.8% MSE gains on NFL data |

### Acceptance protocol — pre-registered, fixed before any code

- **Metric:** conditional MAE among players who played, walk-forward, never shuffled.
- **Bar:** improvement's 95% CI excludes zero **after Bonferroni correction for 4 tests
  (α = 0.0125)**. Four experiments is where this project's own ~96-cell false-positive
  warning starts to bite.
- **Reporting:** per position group, never a pooled scalar (D-0019).
- **A tie is reported as a tie and the feature is dropped.** No retaining something
  because it ought to help.
- Each experiment runs as its own change against the current model as control, and is
  reported to the user before the next begins.

**Expected outcome, stated in advance so it cannot be quietly revised:** given the R²
ceiling in this sport, several experiments are likely to fail the bar. Three ties and one
small win is a realistic and acceptable result.

---

## Track B — news surface (display and live-only signals)

### The binding constraint

By D-0006, anything derived from live news is **unvalidatable** — no archive of historical
news with honest timestamps exists, so a news-driven feature cannot be backtested. This is
the same ruling that keeps practice trajectory out of the model. Track B therefore ships
as display plus `backtestable = false` signals. **If news silently fed the trained
features, every accuracy figure in this project would become unverifiable.**

### Components

**B1 — Expand feeds.** Add `yahoo_nfl` (50 entries) and `rotowire_nfl` (5, player-
transaction focused) to `DEFAULT_FEEDS`. Both verified HTTP 200, keyless. `nfl.com` RSS
returns 404 at its documented path and is excluded rather than guessed at. Roughly doubles
volume: 91 → ~145 items per pull.

**B2 — Resolve news items to players.** Rules and regex first per PROJECT.md: exact full
name, then last name plus team context. Ollama optional for fuzzy cases; pipeline works
without it. **Unresolved items are retained and reported, never dropped** — the
`contracts/lines.md` precedent, since a parser that discards what it cannot read hides
precisely the unusual rows.

**B3 — Clickable player news on the board.** Each player row expands to matched items with
source, headline, timestamp, link. Pure display, no model path.

**B4 — News-derived designation override, live-only.** Where a feed reports a designation
before nflverse's `injuries` table updates, surface it as an **explicit override** with
provenance — never silently folded into `p_active`. `backtestable = false`, excluded from
every accuracy claim.

### What news cannot do

B4 is the only path by which news moves a displayed number, and it is live-only. News
cannot feed the trained model. The board will show that Reed is DNP, link the report, and
state that the model is **not** pricing it.

### Twitter/X — ruled out, with reasons

Not reachable under this project's constraints. No free tier since February 2026
(pay-per-use, $5/1,000 reads); Nitter received cease-and-desist letters in August 2026 and
public instances are offline; third-party APIs require keys and payment; direct scraping
violates X's ToS. All four collide with PROJECT.md's no-keys/no-accounts/no-paid rule.

**The reporting is still reachable** — breaking injury news syndicates into ESPN, CBS, PFT
and Yahoo feeds within minutes. The cost is latency measured in minutes, which is
immaterial for a pre-kickoff projection.

---

## Sequencing

A0 ships first and alone — it changes what the board means and its effect is already
measured, so it must not be entangled with an experiment's result. Then E1…E4 one at a
time, each reported before the next begins. Track B is independent of Track A and can run
in any gap; it touches no trained feature. The two bugs below are prerequisites for
trusting any live number and land before the experiments.

## Also in scope

**Live-season cache staleness (bug).** Ingest serves cached Parquet first, so week 3
injuries did not land until `--refresh` was passed manually. During a season this silently
projects on the previous week's injury report. Fix: the current season always re-pulls;
historical seasons stay cached.

**Schema drift watch.** `date_modified` has disappeared from the live `injuries` schema
that Phase 0 recorded as present. Nothing broke (cached Parquet still carries it) but
`observed_at` is built from it. Needs an explicit assertion rather than silent reliance.

---

## Testing

- Every new feature obeys the row-skeleton rule (D-0039) and is covered by
  `tests/test_live_projection.py`'s null-spike guard.
- Every new feature carries a leakage assertion (as-of-kickoff) per `contracts/features.md`.
- `predict_conditional_mean` gets a test pinning that it equals
  `predict_mean / p_active_used` and that threshold probabilities are **unaffected**.
- News resolution gets a test that unresolved items are retained, not dropped.
- B4 overrides get a test that they never alter a backtested number.
- Existing 121 tests must continue to pass.

## Out of scope

Posted lines, EV, edge, market comparison of any kind (cancelled 2026-09-22). Any claim of
beating a market. Stake sizing. Sportsbook connectivity.

## Open risks

1. **Experiments may all fail.** Acceptable and reportable; the bar does not move.
2. **E1 depends on a route proxy that D-0005 already ruled imperfect** — `offense_players`
   on dropbacks cannot distinguish a blocking back from a split receiver. E1 may be
   limited by its input rather than its idea.
3. **B2 name resolution is the weakest link.** Roughly 145 items per pull against ~500
   rostered skill players; expect low match rates initially and report them honestly.
4. **D-0041 remains open** — `wind_is_missing` means "dome" in training and "not played
   yet" at inference. Not addressed here.
