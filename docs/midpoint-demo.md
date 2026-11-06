# Midpoint demo run-sheet

Working notes for the 10-minute recorded walkthrough (CSC478/581, due 2026-11-15).
Timings map to the rubric's five sections and its 30 points. Everything referenced here
is a real artifact in this repo — nothing to mock up.

**Before you record, read `docs/architecture.md` and `STATUS.md`.** You have to be able
to explain all of it in your own words; that is explicitly what is being graded.

---

## Safety check before the screen recording starts

The brief says: *do not expose passwords, API keys, private tokens, or other
credentials.* Three specific things to do:

1. **Do not open `.secrets/espn.json`** on camera. It holds live ESPN session cookies.
   Show `.secrets/README.md` instead — it is the committed template, placeholders only.
2. **Do not open the GitHub Actions secrets page**, and do not expand a workflow log's
   env block. Show `.github/workflows/weekly.yml` lines 73-79, which reference
   `${{ secrets.* }}` by name without values. That is the right thing to show anyway:
   it demonstrates secret *management*, not secret content.
3. **Close unrelated browser tabs and terminal scrollback.** The usual accidental-leak
   route is a stray tab, not the project.

If a cookie does end up on screen, log out of ESPN fantasy and log back in — that
rotates `espn_s2` and invalidates what was recorded.

---

## 1. Project overview — 1 min (3 pts)

Say what it is in one sentence: *a projection engine that outputs calibrated probability
distributions for NFL player stats, not point estimates.*

Then address the rubric's actual question — **has the vision changed since Deliverable
1?** It has, materially, and that is a strength if you name it directly:

> The original plan ranked sportsbook prop lines by expected value. I cancelled that on
> 2026-09-22 (`DECISIONS.md`, D-0048) and narrowed it to the projection itself.

Give the real reason, which is a measurement, not a preference: **calibration is
testable without a sportsbook and the EV claim is not.** There is no free historical
archive of posted prop lines, so "does it beat the market" cannot be backtested at all —
only forward-tested, slowly. "Is my projection honest" can be validated walk-forward over
ten seasons of free data. Show the two-question table at the top of `README.md`.

## 2. Architecture — 2 min (5 pts)

Open `docs/architecture.md` and walk the first Mermaid diagram top to bottom. Hit four
things:

- **The staging is forced by measurements, not taste.** Point at the "Why it is staged
  this way" table. The strongest one: 22.7% of WR/TE player-weeks are *exactly* zero
  receiving yards, which is a point spike rather than a tail, so availability has to come
  out of the yardage model or every under is mispriced.
- **The gate sits between the models and the board.** A slice that fails calibration is
  not served at all — `distribution.UNPRICED`, currently TE receptions below 2.5.
- **What changed from the original architecture:** Phases 6-7 (lines, de-vig, EV) are
  deleted, not deferred. The retired FastAPI dashboard is in `attic/`, removed when the
  project narrowed to a CLI (D-0002).
- **What is incomplete:** the clean-tree retrain (`provenance.git_dirty: true`), the CBS
  adapter, Sleeper. All listed at the bottom of the architecture doc.

## 3. Technical implementation and demonstration — 4 min (12 pts)

**The heaviest-weighted section. Run things; do not narrate slides.**

A sequence that shows breadth without running the full multi-minute build:

```bash
# 1. The CLI surface — 14 commands, typer
uv run gridiron --help

# 2. The gate's own verdict, straight from its JSON (not from a doc)
python3 -c "import json;s=json.load(open('reports/calibration_summary.json'));\
print(s['seasons_scored'], s['n_rows_scored']);\
print(json.dumps(s['coverage_two_sided_calibrated'], indent=2))"

# 3. The leakage test — the project's cardinal rule, enforced
uv run pytest tests/test_leakage_invariance.py -v

# 4. Full suite
uv run pytest -q          # 237 passed, 2 skipped

# 5. A live projection for the upcoming week
uv run gridiron project --help
```

Then open, and explain in your own words:

| Artifact | The one thing to say about it |
|---|---|
| `src/gridiron/models/compose.py` | The three-term composition, implemented **once** and shared by training, the gate, and serving — so they cannot drift apart. |
| `src/gridiron/features/environment.py` | Read the module docstring aloud. It records that the `spread_line` sign convention was *verified empirically against the warehouse*, not assumed. That is the project's standing rule. |
| `tests/test_leakage_invariance.py` | Poisons a week's post-game tables and asserts that week's features do not move. This is how "no leakage" becomes a test rather than a promise. |
| `reports/calibration.html` | Reliability curves, self-contained, opens with no server. |
| `reports/week.html` | The actual deliverable. Scroll a player panel: distribution, track record, SHAP reasons, news. |
| `.github/workflows/weekly.yml` | The cloud component. See the framing note below. |

**Show the second Mermaid diagram** in `docs/architecture.md` while you talk through the
workflow, then open the Actions tab and show a real completed run and the `board-state`
branch it pushed to.

### Framing the cloud-engineering content

Be deliberate here, because this is a Cloud Engineering course and the project
*deliberately* has no containers, no Kubernetes, and no cloud VMs — `PROJECT.md` excludes
them on purpose. Do not apologise for that; present the CI/CD system as the cloud
engineering, and be specific about the decisions:

- **Scheduled serverless compute** — cron-triggered hosted runners, 60-minute timeout,
  no machine to maintain.
- **Secrets management** — encrypted repository secrets injected as env vars into one
  step only; non-sensitive config (`SEASON`, `TEAM_ID`) as plain repo variables. Explain
  *why* that split exists.
- **A deliberate trust boundary** — no workflow trigger is reachable from a fork
  (`schedule` and `workflow_dispatch` only), so a pull request from a stranger cannot
  read the secrets. This matters precisely because the repo is public.
- **Layered persistence by durability class** — re-pullable raw data in `actions/cache`;
  the append-only, *non*-rebuildable `forward_log.parquet` committed to a branch;
  the human-facing board as a 30-day artifact.
- **Concurrency control** — `cancel-in-progress: false`, because two runs appending to
  the forward log would corrupt it.
- **A separation-of-duties decision** — the scheduled job **never retrains**. It only
  serves models the gate has already validated. A job that both retrained and published
  could ship an uncalibrated model unattended, with nobody looking.

That last point is the strongest thing you can say in this section: it is a real
operational safety decision, with a reason, that you can defend under questioning.

## 4. Challenges and technical decisions — 2 min (6 pts)

Lead with **D-0039**. It fits the rubric's four required beats exactly, and it is
visual. Open `DECISIONS.md` and find the entry.

- **Expected:** after five phases of clean validation, projecting an upcoming week should
  work.
- **Actual:** Week 3 put Justin Jefferson at **0.8 receiving yards** and Jahmyr Gibbs at
  0.4. The giveaway was that player *ordering* was perfect — St. Brown, Jefferson, Lamb,
  Gibbs at the top — so the model knew exactly who the good players were and priced them
  all at nearly zero. `p_active` was ~0.10 for all 501 players, against ~0.98 in weeks
  1-2 of the same season.
- **Diagnosis:** `load_trailing_snap_share` built its row skeleton from `snap_counts`,
  which only has a row for a game *already played*. For an unplayed week every player
  fell out of the frame, took a null trailing snap share, and was scored as someone with
  no history at all.
- **Resolution:** the row skeleton now comes from the **schedule** — known months ahead —
  with values LEFT JOINed from post-game tables. Three modules changed.
- **The lesson, which is the part worth saying out loud:** every backtest row is a played
  game, so the row is always present and the defect is invisible to any test that scores
  history. It appears the instant you score a future week. Five phases of validation
  passed and none of it would have worked on a Sunday.

If time allows, the second one is sharper still — **D-0049**, the early-season shrinkage
experiment (E4). It improved MAE by +0.101 on the population it was fitted to, in all 10
of 10 seasons. Evaluated on the population the board actually serves, it was **-0.411,
and lost in 10 of 10**. It was disabled rather than shipped
(`ELIGIBLE_TARGETS: tuple[str, ...] = ()`). Same lesson as the Phase 4 MAE tables in
`STATUS.md`: the population you evaluate on decides the answer.

**Plan vs. actual, in one line:** the plan was seven phases ending in an EV board; the
actual is five phases plus a projections board, a scheduled CI deployment, and read-only
fantasy integration that was never in the plan at all.

## 5. Remaining work — 1 min (2 pts)

From `STATUS.md` and the end of `docs/architecture.md`:

1. **Retrain from a clean tree.** `provenance.git_dirty: true` means the served models
   are not reproducible from a commit. This is the top priority and the only
   reproducibility defect.
2. **The models are trained through 2026 week 5** and the season is past that. Retrain
   and re-run the gate.
3. **Rushing yards does not beat the naive baseline** on the serve population (+0.0085
   yd on n=78,552 — a tie). The distributional claim stands; the point-estimate claim for
   that one target does not. Naming this yourself is worth more than hoping nobody checks.
4. Interval coverage is 73.6-78.4% against an 80% target — a known, documented weakness,
   never presented as 80%.
5. `load_ftn_charting` (2022+) is still unevaluated for true per-player route
   participation (D-0005).

**Risk to name:** the single-threaded dependency on nflverse. If `nflreadpy` changes a
signature or a table, the pipeline stops. The mitigation in place is the standing rule
never to trust a remembered API signature — verify against a live pull and record what
was verified.
