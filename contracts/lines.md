# Contract — `lines`

> **CANCELLED (D-0048, 2026-09-22). Do not build against this contract.** The user does
> not want posted lines or expected value; Phase 6 will not happen. No `lines_archive`,
> `devig` or `ev_board` table exists, and the `lines`/`ev` commands were removed on
> 2026-10-15. Kept for the record of why hand entry was chosen, should the scope ever
> return. The credential paragraph below is also superseded: the user's own logins are
> permitted (D-0051).

**Owner:** the orchestrator. Agents read this; they do not edit it.

**Authored:** 2026-09-17 at the close of Phase 0.

---

## Why this is hand-entered

No free source exists for posted prop lines, current or historical. This was checked,
not assumed:

- ESPN's public scoreboard endpoint returns game-level lines only —
  `hasPlayerProps: false`, confirmed directly — and blocks plain HTTP clients at the
  Akamai edge regardless of User-Agent. It is not a props source and is not used.
- Sportsbooks run heavier bot defenses than that, making a scraper the most brittle
  possible leg of this pipeline and raising a terms-of-service question this project
  does not need.
- `load_ff_rankings` gives expert consensus *rankings*, not projected yards. You cannot
  subtract a rank from a yardage projection.

So: the user copies the props table from whatever odds page they already read into
`data/lines/inbox/`, and `make lines` parses it. Sixty seconds a week, nothing to break.

**No paid API keys, vendors or quota'd free tiers** (superseded wording — see D-0051: the
user's own account logins are permitted, in `.secrets/`). An agent wanting a source
that needs a paid signup reports it as a finding.

---

## Table 1 — `lines_archive` (immutable, append-only)

**Grain:** one row per `(book, fetched_at, player_id, market, line)`.

| Field | Type | Definition |
|---|---|---|
| `player_id` | gsis_id | resolved from the pasted name |
| `player_name_raw` | string | **the name exactly as pasted**, never overwritten |
| `market` | enum | `rush_yds` / `rec_yds` / `receptions` |
| `line` | float | the posted threshold, e.g. 45.5 |
| `over_odds` | int | American |
| `under_odds` | int | American |
| `book` | string | stamped on every row |
| `fetched_at` | timestamp | stamped on every row |
| `season`, `week` | int | |

**Append-only.** A correction is a new row, never an edit. This archive is the only
validation set the forward test will ever have, and a mutable archive cannot support a
claim about the past.

### Two rules that protect the archive

1. **Unparseable rows are reported, never dropped silently.** They land in
   `data/lines/unparsed/` with the raw text and the reason. A parser that quietly
   discards what it does not understand produces a clean-looking archive that is missing
   exactly the rows that were unusual.
2. **Every week is recorded, whether or not a bet is placed.** Recording only the weeks
   that looked good biases the archive toward weeks that looked good in advance, which
   is precisely the bias the forward test exists to detect.

Name resolution to `gsis_id` is rules-and-regex first. A local model through Ollama is
permitted for fuzzy matching; the pipeline must keep working without it. Unresolved
names are reported, not guessed.

---

## Table 2 — `devig`

American odds → implied probability → de-vigged fair probability.

| Field | Definition |
|---|---|
| `p_over_implied` | from `over_odds`, vig included |
| `p_under_implied` | from `under_odds`, vig included |
| `hold` | `p_over_implied + p_under_implied − 1` |
| `p_over_fair` | de-vigged |
| `devig_method` | the method used, recorded per row |

**The hold is recorded on every row**, because the hold *is* the hurdle being cleared.
A reported edge that does not name the hold it was measured against is not a result.

For reference, the median hold in nflverse's own game-market prices is 2.66%, implying
50.7% break-even — but those prices are sharper than what a retail account is offered.
**Budget for 52.4%** (−110/−110).

---

## Table 3 — `ev_board`

| Field | Definition |
|---|---|
| `p_model` | `P(X > line)` from the model, at the posted threshold |
| `p_market_fair` | de-vigged market probability |
| `edge` | `p_model − p_market_fair` |
| `ev_over` / `ev_under` | `p_model x payout − (1 − p_model)` |
| `ev` | the better side |
| `hold` | carried through from de-vig |

### Ranking is by EV, not by divergence

A three-yard disagreement on a −400 line is worthless. A small one on +150 can be
excellent. The original plan's `|model − consensus|` ranking is **the wrong quantity and
is not used.**

### `p_model` is evaluated at the posted threshold

Not interpolated from quantiles. The book posts 45.5, not p50, and interpolating from
p10/p50/p90 puts the largest approximation error exactly where the claimed edge lives.
Phase 4's deliverable is `P(X > t)` at arbitrary `t` for this reason.

---

## Statistical honesty — binding on every report

- **Every reported rate carries a confidence interval.** A bare hit rate is not a
  result.
- Demonstrating a true 55% win rate takes ~1,040 settled bets; 54% takes ~1,760. The
  report says so next to any claimed rate.
- **The pooled number is the number.** Sub-slices are hypotheses, not findings.
  Slicing across magnitude x position x signal x week is ~96 cells; at alpha=0.05 about
  5 will look significant from noise alone. Pre-register the handful that matter;
  label the rest exploratory.
- **No market-beating claim is made from historical data.** There is no prop-price
  history to support one, and the report must not imply otherwise. The forward archive
  is the only thing that can ever support it.

---

## Scope limit

This produces projections, prices, and ranked edges. **It does not size stakes, manage a
bankroll, place bets, move money, or connect to a sportsbook account.** The bet log
(Phase 7) records what was posted and what settled; it is a validation instrument, not a
staking system.
