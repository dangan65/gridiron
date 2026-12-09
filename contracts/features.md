# Contract — `features`

**Owner:** the orchestrator. Agents read this; they do not edit it. An agent that wants a
change returns a request.

**Authored:** 2026-09-17, at the close of Phase 0, from the measurements in
`observed_schemas.md`. Every column below cites a source that was observed in a live
pull, not remembered.

---

## Table identity

**Grain:** one row per `(season, week, player_id)`.
**Primary key:** `(season, week, player_id)` — enforced, not assumed.
**`player_id` is `gsis_id`** throughout this project. Every other ID space is
crosswalked to it on ingest; see "ID crosswalk" below.
**Scope:** offensive skill positions only — `QB`, `RB`, `WR`, `TE`. Rows are emitted for
players on a roster that week, whether or not they played; the availability model needs
the zeros.

**Context columns** (carried, not modelled as signal): `position`, `team`,
`opponent_team`. `opp_pos_rank_L4` is position-specific and unusable without them.

**Population:** `rosters_weekly.status IN ('ACT','INA')`, `game_type = 'REG'`. Players
on `RES` (injured reserve) are excluded, which is correct ex ante — a player on IR is
genuinely not expected to play. Measured consequence: **86 of 61,975 player-weeks
(0.14%) that recorded offensive snaps have no feature row**, late activations the
archive's status snapshot did not catch. Accepted; see D-0025.

**`_L1` means "the most recent prior row in this population," not literally week N−1.**
When a player has no row in an intervening week — bye, IR stint, roster gap — the window
reaches back to his last present row. This is backward-looking and therefore conservative,
never leakage, but it is not the same thing as a calendar lag and code that assumes
otherwise will disagree with the table in about 1 case in 8,000.

---

## The one rule that outranks the others

**Every column must be computable strictly from information timestamped before kickoff
of the game in row `(season, week)`.**

Operationally that means:

- Trailing windows end at week **N−1** when predicting week N. A window that includes
  week N is the single most common leakage bug in this domain and it is invisible in
  aggregate metrics.
- Signals join on `observed_at < kickoff`, **enforced in the join predicate**, not by
  convention and not by a comment.
- Season-to-date aggregates are computed as-of week N−1, never over the full season and
  joined back to early weeks.
- Opponent-strength features use only games already played at the time of prediction.

Every feature carries a leakage assertion test in Phase 3. A feature without a passing
assertion does not enter the table.

### The row-skeleton rule (D-0039) — as binding as the as-of-kickoff rule

**A frame's rows come from what is knowable before kickoff; only its values come from
post-game tables.** In practice: build on the roster population (`rosters_weekly`) or the
schedule, and `LEFT JOIN` `player_stats` / `snap_counts` / `pbp` onto it. Never the
reverse.

A frame built directly on a post-game table has **no row at all** for a week that has not
been played. Every player silently drops out, takes a null trailing value, and is scored
as someone with no history. Measured consequence when this was live: Justin Jefferson
projected at 0.8 receiving yards for 2026 week 3, with `p_active` at 0.10 across all 501
players.

**A backtest cannot detect this.** It catches a feature whose *values* depend on the
outcome (D-0027); it cannot catch one whose *rows* do, because every historical row has
already been played. It is invisible in every metric until the model is pointed at a real
upcoming week.

Three modules had it (`availability.load_trailing_snap_share`,
`usage.load_trailing_usage_shares` twice, `environment._OPP_RANK_SQL`);
`opportunity.py` was correct from the start. The standing check is empirical: **compare
every feature's null rate on an unplayed week against the last played week.** A null
spike is the signature.

---

## Family 1 — Opportunity (highest priority)

Per `projection-methodology`, opportunity dominates. These are the features that should
lead importance; if they do not, Phase 5 treats that as a leakage smell, not a success.

| Column | Definition | Source | Window |
|---|---|---|---|
| `snap_share_L1` / `_L3` / `_std` | `offense_pct`, trailing 1wk / 3wk mean / season-to-date | `load_snap_counts.offense_pct` | ends N−1 |
| `snap_share_d3` | `snap_share_L1 − snap_share_L3` | derived | ends N−1 |
| `target_share_L1` / `_L3` / `_std` | share of team targets | `load_player_stats.target_share` (native) | ends N−1 |
| `target_share_d3` | delta, as above | derived | ends N−1 |
| `air_yards_share_L1` / `_L3` | share of team air yards | `load_player_stats.air_yards_share` (native) | ends N−1 |
| `wopr_L3` | weighted opportunity rating | `load_player_stats.wopr` (native) | ends N−1 |
| `carry_share_L1` / `_L3` / `_std` | player carries ÷ team carries | derived from `carries` | ends N−1 |
| `carry_share_d3` | delta, as above | derived | ends N−1 |
| `air_yards_share_d3` | delta, as above | derived | ends N−1 |
| `adot_L3` | `receiving_air_yards ÷ targets` | `load_player_stats` | ends N−1 |
| `rz20_touches_L3` / `rz10_touches_L3` | carries + targets inside the 20 / inside the 10 | **`load_pbp`, `yardline_100 <= 20` / `<= 10`** | ends N−1 |
| `rz20_share_L3` | player RZ touches ÷ team RZ touches | derived from pbp | ends N−1 |

**Red-zone work comes from play-by-play.** `load_ff_opportunity` carries
expected-points (`*_exp`) fields only and has no red-zone columns. This was a false
claim in the repo's first draft and it is recorded here so it is not rebuilt on.

**The deltas are the signal.** A 62% snap share means one thing on the way up and
another on the way down. Every share feature ships with its 1-vs-3-week delta.

### Route participation — ruled unavailable as specified

Phase 3's original plan assumed a per-player route-participation rate. **It cannot be
built from `load_participation`.** Measured: that table is one row per play (478,989
rows, zero duplicates on `(nflverse_game_id, play_id)`), and `route` is a single
play-level scalar — the charted route of the *target* of that pass play. There is no
per-player route flag; `offense_players` is a flat list of the 11 men on the field.

Ruling (D-0005):

1. `route` may be used for route-*tree* features joined to the **receiver**
   (e.g. screen-target rate), never as a route-participation rate for all offensive
   players.
2. A proxy from `offense_players` on dropbacks is permitted only as a secondary feature
   and **must be named `pass_play_onfield_share`**, never `route_share`. A blocking back
   and a split-wide receiver are not distinguishable in it, and the name must not imply
   otherwise.
3. `target_share` and `air_yards_share` — native, complete 2016–2025 — carry the load
   that route share was meant to carry.
4. `load_ftn_charting` (2022+) is unevaluated. If Phase 3 finds true route
   participation there, it enters as a **2022+ only** feature, which forces an era split
   in training. Given n is a few thousand meaningful player-weeks per season, the
   default is **not** to split. Revisit only with a measured reason.

### The null-vs-empty-string normalization

`route` is null 61–64% of rows in 2016–2022 and 0.00% in 2023+, but 2023+ uses `""` for
the identical "no charted route" sentinel (26,552 empty strings in 2023). **Any
computation touching `route` across that boundary must normalize `""` → null first**, or
the coverage series shows a cliff that is not real.

---

## Family 2 — Efficiency (regression candidates)

Each expressed as a **deviation from the player's own trailing baseline**, so that
players due to regress surface automatically instead of being modeled as permanently hot.

**The baseline is season-to-date and resets each season.** A player's deviation is
measured against who he has been *this year*, not across his career. This is a ruling on
genuinely ambiguous wording (D-0024), chosen because roles change between seasons far
more than within them.

| Column | Definition | Source |
|---|---|---|
| `ypc_L3_dev` | yards per carry, L3 minus season-to-date baseline | `rushing_yards ÷ carries` |
| `ypt_L3_dev` | yards per target, same form | `receiving_yards ÷ targets` |
| `yac_per_rec_L3_dev` | YAC per reception, same form | `receiving_yards_after_catch` |
| `catch_rate_L3_dev` | `receptions ÷ targets`, same form | `load_player_stats` |
| `racr_L3` | receiving yards ÷ air yards | `load_player_stats.racr` (native) |
| `td_per_rz_touch_L3_dev` | TDs per red-zone touch, L3 minus season-to-date baseline | derived from `pbp` |

`td_per_rz_touch_L3_dev` is **the classic trap**, named as such by
`projection-methodology`: touchdown rate on red-zone work regresses hard, and a player
riding a hot conversion streak looks like a different player than he is. It is carried in
deviation form precisely so the model can regress it rather than extrapolate it.

Efficiency is noisier than opportunity and is weighted accordingly. It is included to
let the model regress it, not to chase it.

---

## Family 3 — Environment (weighted low)

| Column | Definition | Source | Note |
|---|---|---|---|
| `implied_team_total` | derived properly from `spread_line` and `total_line` | `load_schedules` | not a raw total |
| `spread_line` | posted game spread, **signed team-relative** (positive = this row's team favored) | `load_schedules` | 0% null 2016–2025 |
| `total_line` | posted game total | `load_schedules` | 0% null 2016–2025 |
| `wind` | wind speed | `load_pbp` / `load_schedules` | **see missingness rule** |
| `wind_is_missing` | boolean indicator | derived | **mandatory companion** |
| `roof` | dome / outdoors / closed / open | `load_schedules` | |
| `is_indoor` | roof in (dome, closed) | derived | |
| `temp` | temperature | `load_pbp` / `load_schedules` | |
| `opp_pos_rank_L4` | opponent rank vs. position, trailing 4 games | derived | near-meaningless before ~wk 6 |

### Wind missingness — never impute zero

Genuine outdoor-game wind gaps are **not** uniformly rare. Measured per season, the
2024 figure PROJECT.md cites (5 gaps in 187 outdoor games) is the good case; **2022 is
46.0% and 2023 is 20.6%** of outdoor games missing genuine wind.

Imputing missing wind as 0 tells the model "calm" on days that may have been the
windiest of the year, and wind is the weather variable that actually moves passing
production. Ruling (D-0007): carry `wind_is_missing` as a first-class feature and let
the model learn the missingness; never silently fill.

---

## Family 4 — Availability (from Phase 2, first-class inputs)

Consumed from the `signals` table per `contracts/signals.md`:

| Column | Definition |
|---|---|
| `p_active` | calibrated probability the player is active |
| `p_used_given_active` | probability of meaningful usage given active |
| `report_status` | Out / Doubtful / Questionable / NoReport, as-of the latest report row before kickoff (null only on the 96 schedule-anomaly rows) |
| `beneficiary_carries` / `_targets` / `_rz` | uplift from a teammate's absence |

These multiply through every downstream price. They are not optional inputs.

**Not model inputs (D-0054):** `wind`, `temp` and `wind_is_missing` stay in this table but
the stage-two models do not train on them — weather is unknown before kickoff, and
"missing" meant "dome" in training. For an upcoming game at a retractable-roof stadium,
`roof` is the stadium's modal recorded state (it is recorded only once a game is played).

### Depth chart position — excluded from the model

`load_depth_charts` returns 886,389 rows of which **554,215 (62.5%) carry null
`season`/`week`/`club_code`** — a live tracker feed keyed on a `dt` timestamp, silently
unioned with the historical data. The season-tagged historical portion **ends at 2024**;
there are **zero 2025 rows**.

Ruling (D-0004): depth-chart position is **not** a backtestable feature and does not
enter the feature table. Role is inferred from *measured usage* — snap share, target
share, carry share and their deltas — which is historically complete and is the better
signal regardless. The live block may annotate the weekly report for a human reader,
labeled live-only, exactly as practice trajectory is.

---

## ID crosswalk — assert, do not assume

`player_id` is `gsis_id`. Observed join coverage:

- `load_player_stats.player_id` → `load_players.gsis_id`: **100%**.
- `load_snap_counts` keys on **`pfr_player_id`, not `gsis_id`.** It resolves through
  `load_players.pfr_id` at **99.92%** — 116 unmatched rows out of 101,426 with
  offensive snaps, scattered across WR/TE/OL.
- `load_injuries` keys on `gsis_id` directly.
- `load_rosters.gsis_id` has 15.7% of unique IDs absent from `load_players`,
  concentrated in `status='CUT'` players who never recorded a stat. Immaterial to this
  pipeline, which is driven by `player_stats`.

Phase 1 **asserts** the snap-count crosswalk rate and fails loudly if it degrades. Snap
share is a Tier-1 feature; a silent join drop there would quietly hollow out the model
while every aggregate metric still looked healthy.

---

## Dtype normalization — required at view registration

Observed inconsistency: `injuries.season` and `injuries.week` are `Float64`;
`ff_opportunity.season` is `String`; every other table uses `Int32`. Phase 1 casts
explicitly at the warehouse view layer rather than relying on implicit coercion, which
silently produces empty joins rather than errors.

---

## Coverage boundaries that must be handled explicitly

| Boundary | Fact | Required handling |
|---|---|---|
| Snap counts | `load_snap_counts(2012)` returns **0 rows and no error**; 2009–2011 raise `ValueError` | per-season row-count assertion; empty result raises |
| Route encoding | null sentinel → `""` sentinel at 2022/2023 | normalize before any cross-era computation |
| Depth charts | historical ends 2024; 62.5% of rows untagged live feed | excluded from model entirely |
| Wind | 46.0% (2022) / 20.6% (2023) genuine outdoor gaps | `wind_is_missing` indicator, no imputation |
| Participation | play-level only | no player-level route share |

Pooling across any of these silently is how this project produces numbers that look
fine and mean nothing.
