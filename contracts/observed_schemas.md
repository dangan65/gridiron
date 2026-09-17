# Observed Schemas — Phase 0 Ground Truth

All facts below were measured against a live pull on **2026-09-17** using
`nflreadpy==0.1.5`, `polars==1.44.2`, `duckdb==1.5.5` from `.venv`. Raw pulls are
cached at `data/raw/nflverse/*.parquet` (small tables) and
`data/raw/nflverse/pbp_by_season/pbp_{season}.parquet` (play-by-play, one file per
season, 2016-2025). Nothing in this file is a loader — Phase 1 builds that.

No API keys, accounts, or paid sources were used. All loaders below are keyless.

---

## Verified signatures

Every function below was verified via `inspect.signature()` and `inspect.getdoc()`
before use. Full list of `load_*` attributes on the installed `nflreadpy`:

```
load_combine, load_contracts, load_depth_charts, load_draft_picks, load_ff_opportunity,
load_ff_playerids, load_ff_rankings, load_ffverse, load_ftn_charting, load_injuries,
load_nextgen_stats, load_officials, load_participation, load_pbp, load_pfr_advstats,
load_player_stats, load_players, load_rosters, load_rosters_weekly, load_schedules,
load_snap_counts, load_stats, load_team_stats, load_teams, load_trades
```

| Function | Verified signature |
|---|---|
| `load_player_stats` | `(seasons: int \| list[int] \| bool \| None = None, summary_level: Literal['week','reg','post','reg+post'] = 'week') -> pl.DataFrame` |
| `load_pbp` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame` |
| `load_snap_counts` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available since 2012." |
| `load_participation` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available since 2016." |
| `load_injuries` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available since 2009." |
| `load_schedules` | `(seasons: int \| list[int] \| bool \| None = True) -> pl.DataFrame` — **defaults to `True` (all seasons)**, unlike every other loader here which defaults to current season only. |
| `load_rosters` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame` — season roster, no week granularity. |
| `load_rosters_weekly` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available from 2002 onwards." One row per player-team-week with status/injury designation. |
| `load_players` | `() -> pl.DataFrame` — no season argument, one row per player, ID crosswalk. |
| `load_depth_charts` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available from 2001 onwards." **See finding below — this is not what the docstring implies for recent seasons.** |
| `load_ff_opportunity` | `(seasons: int \| list[int] \| None = None, stat_type: Literal['weekly','pbp_pass','pbp_rush'] = 'weekly', model_version: Literal['latest','v1.0.0'] = 'latest') -> pl.DataFrame` |
| `load_ftn_charting` | `(seasons: int \| list[int] \| bool \| None = None) -> pl.DataFrame`. Docstring: "available since 2022." Considered as a possible route-participation source (see Q2) — **not usable for full 2016-2025 history**, out of scope for this phase's tables. |

All of these matched what PROJECT.md and the `nflverse-ingest` skill assumed, **with
one exception**: `load_depth_charts` does not behave the way its docstring or the
skill file imply for 2025 (see Finding F1).

---

## Per-table schema, coverage, and sample rows

### 1. `load_player_stats(seasons)` — weekly player stats

- **Shape (2016-2025, `season_type` REG+POST combined):** `(182255, 150)`
- **Natural key:** `(player_id, season, week, season_type)` — one row per player per
  game-week. `season_type` distinguishes REG (174,376 rows) from POST (7,879 rows).
- **Columns used by this project (dtype):** `player_id` (str, gsis format
  `00-00xxxxx`), `player_display_name` (str), `position` (str), `team` (str),
  `opponent_team` (str), `season` (i32), `week` (i32), `season_type` (str),
  `carries` (i32), `rushing_yards` (i32), `targets` (i32), `receptions` (i32),
  `receiving_yards` (i32), `receiving_air_yards` (i32), `target_share` (f64),
  `air_yards_share` (f64), `wopr` (f64), `racr` (f64), `fantasy_points_ppr` (f64).
  Full column list is 150 wide (passing/rushing/receiving/defense/special-teams/
  kicking all in one table) — available in the cached parquet, not reproduced here.
- **Per-season row counts (REG, all positions):**

  | season | n_rows |
  |---|---|
  | 2016 | 16840 |
  | 2017 | 16786 |
  | 2018 | 16728 |
  | 2019 | 16663 |
  | 2020 | 16774 |
  | 2021 | 18128 |
  | 2022 | 17981 |
  | 2023 | 17806 |
  | 2024 | 18130 |
  | 2025 | 18540 |

  2025 spans weeks 1-22 (REG+POST), i.e. the full completed 2025 season.
- **Sample (RB rows, columns truncated to project need):**

  | player_id | player_display_name | position | team | rushing_yards | targets | receptions | receiving_yards |
  |---|---|---|---|---|---|---|---|
  | 00-0023500 | Frank Gore | RB | IND | 59 | 6 | 4 | 19 |
  | 00-0023564 | Darren Sproles | RB | PHI | 12 | 5 | 2 | 24 |
  | 00-0024217 | Reggie Bush | RB | BUF | -4 | 1 | 0 | 0 |
  | 00-0024242 | DeAngelo Williams | RB | PIT | 143 | 9 | 6 | 28 |
  | 00-0025394 | Adrian Peterson | RB | MIN | 31 | 2 | 0 | 0 |

- **Important structural note:** `player_stats` only contains a row for a
  player-week if that player recorded **any** stat that week (rushing, receiving,
  passing, or special teams). A rostered-but-fully-inactive player produces **no
  row at all** — a zero-yard week for an active player and "did not play" for an
  inactive player are not distinguishable from this table alone; you need
  `report_status`/roster status to tell them apart. Verified: filtering RB/WR/TE/QB
  rows to carries=0 AND targets=0 AND rushing=0 AND receiving=0 still returns 6,396
  of 56,554 rows (11.3%) — these are players who recorded *some other* stat
  (special teams tackle, kick return, etc.), not phantom placeholder rows.

---

### 2. `load_pbp(seasons)` — play-by-play

- **Shape per season:** 372 columns; row counts below.
- **Natural key:** `(game_id, play_id)`.
- **Per-season row counts:**

  | season | n_rows |
  |---|---|
  | 2016 | 47651 |
  | 2017 | 47245 |
  | 2018 | 47109 |
  | 2019 | 47260 |
  | 2020 | 47705 |
  | 2021 | 49922 |
  | 2022 | 49434 |
  | 2023 | 49665 |
  | 2024 | 49492 |
  | 2025 | 48771 |

- **Full column list (372 columns, verified against a 2024 pull):**

  ```
  play_id, game_id, old_game_id, home_team, away_team, season_type, week, posteam,
  posteam_type, defteam, side_of_field, yardline_100, game_date,
  quarter_seconds_remaining, half_seconds_remaining, game_seconds_remaining,
  game_half, quarter_end, drive, sp, qtr, down, goal_to_go, time, yrdln, ydstogo,
  ydsnet, desc, play_type, yards_gained, shotgun, no_huddle, qb_dropback, qb_kneel,
  qb_spike, qb_scramble, pass_length, pass_location, air_yards, yards_after_catch,
  run_location, run_gap, field_goal_result, kick_distance, extra_point_result,
  two_point_conv_result, home_timeouts_remaining, away_timeouts_remaining, timeout,
  timeout_team, td_team, td_player_name, td_player_id, posteam_timeouts_remaining,
  defteam_timeouts_remaining, total_home_score, total_away_score, posteam_score,
  defteam_score, score_differential, posteam_score_post, defteam_score_post,
  score_differential_post, no_score_prob, opp_fg_prob, opp_safety_prob, opp_td_prob,
  fg_prob, safety_prob, td_prob, extra_point_prob, two_point_conversion_prob, ep,
  epa, total_home_epa, total_away_epa, total_home_rush_epa, total_away_rush_epa,
  total_home_pass_epa, total_away_pass_epa, air_epa, yac_epa, comp_air_epa,
  comp_yac_epa, total_home_comp_air_epa, total_away_comp_air_epa,
  total_home_comp_yac_epa, total_away_comp_yac_epa, total_home_raw_air_epa,
  total_away_raw_air_epa, total_home_raw_yac_epa, total_away_raw_yac_epa, wp,
  def_wp, home_wp, away_wp, wpa, vegas_wpa, vegas_home_wpa, home_wp_post,
  away_wp_post, vegas_wp, vegas_home_wp, total_home_rush_wpa, total_away_rush_wpa,
  total_home_pass_wpa, total_away_pass_wpa, air_wpa, yac_wpa, comp_air_wpa,
  comp_yac_wpa, total_home_comp_air_wpa, total_away_comp_air_wpa,
  total_home_comp_yac_wpa, total_away_comp_yac_wpa, total_home_raw_air_wpa,
  total_away_raw_air_wpa, total_home_raw_yac_wpa, total_away_raw_yac_wpa,
  punt_blocked, first_down_rush, first_down_pass, first_down_penalty,
  third_down_converted, third_down_failed, fourth_down_converted, fourth_down_failed,
  incomplete_pass, touchback, interception, punt_inside_twenty, punt_in_endzone,
  punt_out_of_bounds, punt_downed, punt_fair_catch, kickoff_inside_twenty,
  kickoff_in_endzone, kickoff_out_of_bounds, kickoff_downed, kickoff_fair_catch,
  fumble_forced, fumble_not_forced, fumble_out_of_bounds, solo_tackle, safety,
  penalty, tackled_for_loss, fumble_lost, own_kickoff_recovery,
  own_kickoff_recovery_td, qb_hit, rush_attempt, pass_attempt, sack, touchdown,
  pass_touchdown, rush_touchdown, return_touchdown, extra_point_attempt,
  two_point_attempt, field_goal_attempt, kickoff_attempt, punt_attempt, fumble,
  complete_pass, assist_tackle, lateral_reception, lateral_rush, lateral_return,
  lateral_recovery, passer_player_id, passer_player_name, passing_yards,
  receiver_player_id, receiver_player_name, receiving_yards, rusher_player_id,
  rusher_player_name, rushing_yards, lateral_receiver_player_id,
  lateral_receiver_player_name, lateral_receiving_yards, lateral_rusher_player_id,
  lateral_rusher_player_name, lateral_rushing_yards, lateral_sack_player_id,
  lateral_sack_player_name, interception_player_id, interception_player_name,
  lateral_interception_player_id, lateral_interception_player_name,
  punt_returner_player_id, punt_returner_player_name,
  lateral_punt_returner_player_id, lateral_punt_returner_player_name,
  kickoff_returner_player_name, kickoff_returner_player_id,
  lateral_kickoff_returner_player_id, lateral_kickoff_returner_player_name,
  punter_player_id, punter_player_name, kicker_player_name, kicker_player_id,
  own_kickoff_recovery_player_id, own_kickoff_recovery_player_name,
  blocked_player_id, blocked_player_name, tackle_for_loss_1_player_id,
  tackle_for_loss_1_player_name, tackle_for_loss_2_player_id,
  tackle_for_loss_2_player_name, qb_hit_1_player_id, qb_hit_1_player_name,
  qb_hit_2_player_id, qb_hit_2_player_name, forced_fumble_player_1_team,
  forced_fumble_player_1_player_id, forced_fumble_player_1_player_name,
  forced_fumble_player_2_team, forced_fumble_player_2_player_id,
  forced_fumble_player_2_player_name, solo_tackle_1_team, solo_tackle_2_team,
  solo_tackle_1_player_id, solo_tackle_2_player_id, solo_tackle_1_player_name,
  solo_tackle_2_player_name, assist_tackle_1_player_id, assist_tackle_1_player_name,
  assist_tackle_1_team, assist_tackle_2_player_id, assist_tackle_2_player_name,
  assist_tackle_2_team, assist_tackle_3_player_id, assist_tackle_3_player_name,
  assist_tackle_3_team, assist_tackle_4_player_id, assist_tackle_4_player_name,
  assist_tackle_4_team, tackle_with_assist, tackle_with_assist_1_player_id,
  tackle_with_assist_1_player_name, tackle_with_assist_1_team,
  tackle_with_assist_2_player_id, tackle_with_assist_2_player_name,
  tackle_with_assist_2_team, pass_defense_1_player_id, pass_defense_1_player_name,
  pass_defense_2_player_id, pass_defense_2_player_name, fumbled_1_team,
  fumbled_1_player_id, fumbled_1_player_name, fumbled_2_player_id,
  fumbled_2_player_name, fumbled_2_team, fumble_recovery_1_team,
  fumble_recovery_1_yards, fumble_recovery_1_player_id,
  fumble_recovery_1_player_name, fumble_recovery_2_team, fumble_recovery_2_yards,
  fumble_recovery_2_player_id, fumble_recovery_2_player_name, sack_player_id,
  sack_player_name, half_sack_1_player_id, half_sack_1_player_name,
  half_sack_2_player_id, half_sack_2_player_name, return_team, return_yards,
  penalty_team, penalty_player_id, penalty_player_name, penalty_yards,
  replay_or_challenge, replay_or_challenge_result, penalty_type,
  defensive_two_point_attempt, defensive_two_point_conv,
  defensive_extra_point_attempt, defensive_extra_point_conv, safety_player_name,
  safety_player_id, season, cp, cpoe, series, series_success, series_result,
  order_sequence, start_time, time_of_day, stadium, weather, nfl_api_id, play_clock,
  play_type_nfl, play_deleted, special_teams_play, st_play_type, end_clock_time,
  end_yard_line, fixed_drive, fixed_drive_result, drive_real_start_time,
  drive_play_count, drive_time_of_possession, drive_first_downs, drive_inside20,
  drive_ended_with_score, drive_quarter_start, drive_quarter_end,
  drive_yards_penalized, drive_start_transition, drive_end_transition,
  drive_game_clock_start, drive_game_clock_end, drive_start_yard_line,
  drive_end_yard_line, drive_play_id_started, drive_play_id_ended, away_score,
  home_score, location, result, total, spread_line, total_line, div_game, roof,
  surface, temp, wind, home_coach, away_coach, stadium_id, game_stadium,
  aborted_play, success, passer, passer_jersey_number, rusher,
  rusher_jersey_number, receiver, receiver_jersey_number, pass, rush, first_down,
  special, play, passer_id, rusher_id, receiver_id, name, jersey_number, id,
  fantasy_player_name, fantasy_player_id, fantasy, fantasy_id, out_of_bounds,
  home_opening_kickoff, qb_epa, xyac_epa, xyac_mean_yardage, xyac_median_yardage,
  xyac_success, xyac_fd, xpass, pass_oe
  ```

  Fields this project needs directly: `yardline_100` (red-zone), `air_yards`,
  `receiver_player_id`/`rusher_player_id`, `rushing_yards`/`receiving_yards`,
  `wind` (Int32), `temp` (Int32), `roof` (String: `outdoors`/`dome`/`closed`/`open`),
  `spread_line`/`total_line` (duplicated from schedules, also present here).

---

### 3. `load_snap_counts(seasons)` — snap counts

- **Shape (2016-2025):** `(253106, 16)`
- **Natural key:** `(game_id, pfr_player_id)`.
- **Columns:** `game_id`, `pfr_game_id`, `season` (i32), `game_type`, `week` (i32),
  `player` (str, display name), `pfr_player_id` (str, PFR format e.g. `YandMa20`),
  `position`, `team`, `opponent`, `offense_snaps` (f64), `offense_pct` (f64),
  `defense_snaps` (f64), `defense_pct` (f64), `st_snaps` (f64), `st_pct` (f64).
- **Per-season row counts (in requested 2016-2025 range):**

  | season | n_rows |
  |---|---|
  | 2016 | 23890 |
  | 2017 | 23862 |
  | 2018 | 23877 |
  | 2019 | 23862 |
  | 2020 | 24999 |
  | 2021 | 26468 |
  | 2022 | 26381 |
  | 2023 | 26540 |
  | 2024 | 26615 |
  | 2025 | 26612 |

- **Pre-2013 behavior — precisely characterized (Q1 evidence):**

  ```
  load_snap_counts(2009) -> ValueError: "Season must be between 2012 and 2026"
  load_snap_counts(2010) -> ValueError: "Season must be between 2012 and 2026"
  load_snap_counts(2011) -> ValueError: "Season must be between 2012 and 2026"
  load_snap_counts(2012) -> (0, 16)   # empty, NO error
  load_snap_counts(2013) -> (23799, 16)
  load_snap_counts(2014) -> (23864, 16)
  ```

  **Correction to PROJECT.md/skill wording:** it is not simply "0 rows before
  ~2013." The library validates the season argument against a hard range
  (`2012`-current); anything **before 2012 raises `ValueError`** (fails loud, as
  intended). Only the single boundary year **2012 itself** returns `(0, 16)` with
  no error — this is the one silent-empty case, and it is exactly the one the
  skill warns about. `assert df.shape[0] > 0` per season is still required, but note
  a naive `try/except` around the call would also need to *not* swallow the
  pre-2012 `ValueError`, or it becomes a second silent-failure path.

---

### 4. `load_participation(seasons)` — play-level participation

- **Shape (2016-2025):** `(478989, 26)`
- **Natural key:** `(nflverse_game_id, play_id)` — **this is a play-level table,
  not a player-level table.**
- **Columns:** `nflverse_game_id`, `old_game_id`, `play_id` (f64), `possession_team`,
  `offense_formation`, `offense_personnel`, `defenders_in_box`, `defense_personnel`,
  `number_of_pass_rushers`, `players_on_play` (semicolon-delimited jersey/roster
  numbers), `offense_players` (semicolon-delimited **gsis IDs**, one list per play
  listing all 11 offensive players on the field), `defense_players` (same, gsis IDs),
  `n_offense` (i32), `n_defense` (i32), `ngs_air_yards`, `time_to_throw`,
  `was_pressure`, `route` (str), `defense_man_zone_type`, `defense_coverage_type`,
  `offense_names`, `defense_names`, `offense_positions`, `defense_positions`,
  `offense_numbers`, `defense_numbers`.
- **Per-season row counts** (season derived from the `YYYY` prefix of
  `nflverse_game_id`, since there is no `season` column):

  | season | n_rows |
  |---|---|
  | 2016 | 48434 |
  | 2017 | 47998 |
  | 2018 | 47875 |
  | 2019 | 48034 |
  | 2020 | 48513 |
  | 2021 | 50714 |
  | 2022 | 50150 |
  | 2023 | 46168 |
  | 2024 | 45919 |
  | 2025 | 45184 |

- **`route` sample values:** `GO`, `HITCH`, `FLAT`, `OUT`, `SCREEN`, `ANGLE`,
  `DEEP OUT`, `SHALLOW CROSS/DRAG`, `SWING`, `WHEEL`, plus null / empty string.

**See Q2 below — this field is not "route participation" in the sense PROJECT.md's
Phase 3 plan implies.**

---

### 5. `load_injuries(seasons)` — injury reports

- **Shape (2016-2025):** `(55556, 17)`
- **Natural key:** `(season, week, gsis_id)` — see Q3 for the 4 exceptions.
- **Columns:** `season` (f64 — **not int**, see dtype note below), `game_type` (str),
  `team` (str), `week` (f64), `gsis_id` (str), `position` (str), `full_name`,
  `first_name`, `last_name`, `report_primary_injury`, `report_secondary_injury`,
  `report_status` (str), `practice_primary_injury`, `practice_secondary_injury`,
  `practice_status` (str), `date_modified` (datetime[us, UTC]), `season_type` (str,
  **all-null in the cached pull** — season type is actually carried by `game_type`).
- **Per-season row counts:**

  | season | n_rows |
  |---|---|
  | 2016 | 5115 |
  | 2017 | 5104 |
  | 2018 | 5133 |
  | 2019 | 5392 |
  | 2020 | 5661 |
  | 2021 | 5587 |
  | 2022 | 5682 |
  | 2023 | 5599 |
  | 2024 | 6215 |
  | 2025 | 6068 |

- **Dtype note (finding):** `season` and `week` are `Float64`, not `Int32`, in the
  raw pull — join keys must be cast explicitly or joins against `Int32` season
  columns elsewhere (schedules, player_stats, pbp) will silently fail to match.
  See Q3 below for the full timestamp analysis.

---

### 6. `load_schedules(seasons)` — schedules, lines, weather

- **Shape (2016-2025):** `(2761, 46)`
- **Natural key:** `game_id`.
- **Columns:** `game_id`, `season` (i32), `game_type`, `week` (i32), `gameday`,
  `weekday`, `gametime`, `away_team`, `away_score`, `home_team`, `home_score`,
  `location`, `result`, `total`, `overtime`, `old_game_id`, `gsis`,
  `nfl_detail_id`, `pfr`, `pff`, `espn`, `ftn`, `away_rest`, `home_rest`,
  `away_moneyline` (i32), `home_moneyline` (i32), `spread_line` (f64),
  `away_spread_odds` (i32), `home_spread_odds` (i32), `total_line` (f64),
  `under_odds` (i32), `over_odds` (i32), `div_game`, `roof` (str: `dome`/
  `outdoors`/`closed`/`open`), `surface`, `temp` (int, nullable), `wind` (int,
  nullable), `away_qb_id`, `home_qb_id`, `away_qb_name`, `home_qb_name`,
  `away_coach`, `home_coach`, `referee`, `stadium_id`, `stadium`.
- **Per-season row counts:**

  | season | n_games |
  |---|---|
  | 2016 | 267 |
  | 2017 | 267 |
  | 2018 | 267 |
  | 2019 | 267 |
  | 2020 | 269 |
  | 2021 | 285 |
  | 2022 | 284 |
  | 2023 | 285 |
  | 2024 | 285 |
  | 2025 | 285 |

- **Sample:**

  | game_id | season | week | away_team | home_team | total_line | roof | temp | wind |
  |---|---|---|---|---|---|---|---|---|
  | 2016_01_CAR_DEN | 2016 | 1 | CAR | DEN | 40.5 | outdoors | 85 | 10 |
  | 2016_01_TB_ATL | 2016 | 1 | TB | ATL | 46.5 | dome | null | null |
  | 2016_01_BUF_BAL | 2016 | 1 | BUF | BAL | 44.5 | outdoors | 84 | 8 |

  Domes correctly show `null` temp/wind — confirming the "skip the join for
  domes" rule rather than storing meaningless zeros.

---

### 7. `load_rosters(seasons)` — season rosters

- **Shape (2016-2025):** `(31005, 36)`
- **Natural key:** `(season, gsis_id)` roughly (one row per player per season per
  team stint — see below; does not carry `week`).
- **Columns include:** `season`, `team`, `position`, `depth_chart_position`,
  `jersey_number`, `status` (roster status code — see Q1/crosswalk), `full_name`,
  `birth_date`, `height`, `weight`, `college`, `gsis_id`, `espn_id`,
  `sportradar_id`, `yahoo_id`, `rotowire_id`, `pff_id`, `pfr_id`,
  `fantasy_data_id`, `sleeper_id`, `years_exp`, `week`, `game_type`,
  `status_description_abbr`, plus name/id variants.
- **Per-season row counts:** ~2,961-3,216 per season, 2016-2025, no gaps.
- **Note:** despite having a `week` column, this is documented as the season
  roster loader (as opposed to `load_rosters_weekly`); do not assume per-week
  granularity here without checking — Phase 1 should verify which one actually
  varies week to week before picking the join key.

### 7b. `load_rosters_weekly(seasons)` — weekly rosters

- **Shape (2016-2025):** `(466283, 36)`
- **Per-season row counts:** 35,020 (2016, partial format) up to ~52,238 (2018),
  settling around 45,655-46,849 in recent years.
- Same column set as `load_rosters`, but one row per player per team per week —
  this is the one to use for as-of-week roster/status joins.

---

### 8. `load_depth_charts(seasons)` — depth charts

**Finding F1 (high severity) — this loader mixes two incompatible data products
when called with `seasons=[2016..2025]`.**

- **Total shape:** `(886389, 26)`.
- **554,215 of 886,389 rows (62.5%) have `season`, `week`, `club_code`,
  `game_type`, `full_name`, `position`, `depth_position` all `null`.** These rows
  instead populate a completely different column set: `dt` (an ISO timestamp
  string), `team`, `player_name`, `espn_id`, `pos_grp_id`, `pos_grp`, `pos_id`,
  `pos_name`, `pos_abb`, `pos_slot`, `pos_rank`, `gsis_id`. The `dt` values in
  this block range from **2025-08-03T10:09:07Z to 2026-03-14T07:32:09Z** — this is
  nflverse's **live/current depth-chart tracker feed** (many snapshots per team,
  continuously updated), not a historical per-week depth chart.
- **The historical, season/week-tagged portion covers only 2016-2024**
  (`332174` rows, `season.min()=2016`, `season.max()=2024`). **Season 2025 has
  zero rows in the historical schema** — the only 2025-related depth-chart
  information available is inside the untagged live-tracker block, keyed by `dt`
  rather than `season`/`week`.
- **Per-season row counts (historical/tagged portion only):**

  | season | n_rows |
  |---|---|
  | 2016 | 36612 |
  | 2017 | 36620 |
  | 2018 | 36560 |
  | 2019 | 36308 |
  | 2020 | 36168 |
  | 2021 | 37487 |
  | 2022 | 37780 |
  | 2023 | 37327 |
  | 2024 | 37312 |
  | 2025 | **0** |

- **Consequence for Phase 1/3:** a naive `load_depth_charts([2016..2025])` call
  followed by `group_by('season')` will silently misrepresent the data (nulls
  dropped or miscounted depending on the aggregation), and any 2025+ depth-chart
  feature must be built from the `dt`-keyed live block with its own parsing, not
  from the `season`/`week` columns. PROJECT.md and the skill describe depth charts
  only as "useful but frequently stale... weak prior" — this finding is a
  structural gap, not just staleness, and should be called out to the orchestrator explicitly.

---

### 9. `load_ff_opportunity(seasons)` — fantasy opportunity (expected points)

- **Shape (2016-2025, `weekly`):** `(58304, 159)`
- **Natural key:** `(season, week, player_id)` roughly (`season` is `String`
  dtype here, unlike everywhere else — cast before joining).
- **Confirms the skill's claim:** columns are dominated by `*_exp` (expected
  points/yards/receptions) fields; **no red-zone column exists** in this table
  (no `redzone`, `inside_*`, `rz_*` columns present). Red-zone touches must come
  from `pbp.yardline_100`.
- **Per-season row counts:** 5,473 (2016) rising to ~6,000-6,081 in recent
  seasons — consistent growth, no gaps.

---

### 10. `load_players()` — ID crosswalk

- **Shape:** `(24824, 39)` — no season argument, single snapshot.
- **Natural key:** `gsis_id` (one row per player, though some legacy players
  predate gsis IDs — see coverage below).
- **Columns include:** `gsis_id`, `display_name`, `esb_id`, `nfl_id`, `pfr_id`,
  `pff_id`, `otc_id`, `espn_id`, `smart_id`, `birth_date`, `position`,
  `position_group`, `status`, `draft_year`, `draft_round`, `draft_pick`,
  `draft_team`, `rookie_season`, `last_season`, `latest_team`.

---

## Player-ID crosswalk — join coverage (measured)

| Table | Key column | Format sample | Join target | Coverage |
|---|---|---|---|---|
| `player_stats` | `player_id` | `00-0004091` (gsis) | `players.gsis_id` | **100.00%** of 5,489 unique IDs |
| `snap_counts` | `pfr_player_id` | `YandMa20` (PFR) | `players.pfr_id` | **99.58%** of 5,890 unique IDs |
| `rosters` | `gsis_id` | gsis | `players.gsis_id` | **84.26%** of 9,461 unique IDs |
| `injuries` | `gsis_id` | gsis | `players.gsis_id` | not exhaustively joined, same gsis format as player_stats/rosters — expected high coverage |
| `participation` | `offense_players`/`defense_players` (list) | gsis, semicolon-delimited | `players.gsis_id` after unnesting | not exhaustively joined; same gsis format |
| `depth_charts` (historical) | `gsis_id` | gsis | `players.gsis_id` | not exhaustively joined; same format |

**The `rosters.gsis_id` gap (15.7%, 1,489 of 9,461 unique IDs) is explained, not
mysterious:** of the missing IDs, 1,330 have `status == 'CUT'` — players who were
on a roster at some point (e.g. training camp, practice squad tryout) but never
generated a real stat line and so never made it into the canonical
`load_players()` table. Restricting to RB/WR/TE/QB only, the gap is still 15.7%
(487 of 3,103), almost entirely `CUT` (437 of 487). **Conclusion: every player who
actually produced a rushing/receiving stat is present in the crosswalk
(`player_stats` join is 100%); the roster-table gap is confined to players who
never played, which this project does not need to resolve for its three
targets.**

**Bottom line for Phase 1: one crosswalk table (`load_players()`, keyed on
`gsis_id`, with `pfr_id` as the secondary key for `snap_counts`) is sufficient to
join every table this project needs.** No additional crosswalk source is required.

---

## Q1 — Per-season coverage spans

Confirmed spans, all against real pulls:

| Table | True span | Notes |
|---|---|---|
| `player_stats` | 1999+ (2016-2025 pulled) | No gaps in row counts. |
| `pbp` | 1999+ (2016-2025 pulled) | No gaps. |
| `snap_counts` | **2012+**, but 2012 itself is `(0, 16)` | Pre-2012 (`2009`-`2011` tested) raises `ValueError`, not silent-empty. Only season 2012 is silent-empty. This is a refinement of the "before ~2013" claim in PROJECT.md — the true boundary is 2012, and the failure mode differs above vs. at the boundary. |
| `participation` | 2016+ (per docstring, matches pull) | No gaps 2016-2025. |
| `injuries` | 2009+ (per docstring); pulled 2016-2025, no gaps | |
| `schedules` | 1999-2026 (per docstring `True` default) | No gaps. |
| `rosters` / `rosters_weekly` | season: no documented start; weekly: "2002 onwards" per docstring | No gaps 2016-2025 in either. |
| `depth_charts` | Docstring claims "2001 onwards" | **False for the historical/tagged schema in the installed version: verified season-tagged data stops at 2024. 2025 exists only in an untagged live-snapshot block. See Finding F1.** |
| `ff_opportunity` | Matches docstring, no gaps 2016-2025 | `season` column is `String`, not numeric. |
| `players` | No season dimension (snapshot) | N/A |

**Other silent-empty risks found:** none beyond `load_snap_counts(2012)` and the
`load_depth_charts` season-2025 gap above. All other loaders either raised
cleanly out of range or returned expected non-zero counts for every season
requested.

---

## Q2 — The `route` field in `load_participation`

**The PROJECT.md numbers for null rate are correct, but the underlying mechanism
and the field's meaning are different from what "route participation" implies.**

Measured per season:

| season | n_rows | pct_null | n_empty_str | pct_real_route |
|---|---|---|---|---|
| 2016 | 48434 | 61.25% | 0 | 38.75% |
| 2017 | 47998 | 62.58% | 0 | 37.42% |
| 2018 | 47875 | 62.56% | 0 | 37.44% |
| 2019 | 48034 | 63.00% | 0 | 37.00% |
| 2020 | 48513 | 62.46% | 0 | 37.54% |
| 2021 | 50714 | 62.66% | 0 | 37.34% |
| 2022 | 50150 | **63.76%** | 0 | 36.24% |
| 2023 | 46168 | **0.00%** | 26552 | 42.49% |
| 2024 | 45919 | 0.03% | 26795 | 41.62% |
| 2025 | 45184 | 0.02% | 26304 | 41.76% |

PROJECT.md's specific numbers (63.8% null 2022, 0% null 2023+) are confirmed
exactly. **What was not previously stated: the ~62-64% null rate is not unique to
2022 — it holds across every season 2016-2022.** The only real break is at the
2022/2023 boundary.

**Root cause, determined by comparing "uninformative" rate (null + empty string)
rather than null alone:** 2016-2022 uses `null` as the sentinel for "no charted
target route on this play" (run plays, sacks, scrambles, spikes, or plays the
charting process didn't identify a target route for); 2023+ uses `""` (empty
string) for the identical sentinel. Combining null+empty gives 61-64%
"uninformative" in 2016-2022 vs. 57.5-58.4% in 2023-2025 — close enough in
magnitude, and the fraction of rows carrying a **real route name** moves from
~37% to ~42%, consistent with an incremental charting-coverage improvement
around the 2022 FTN charting partnership, not a change in what the field means.
**Ruling: this is a null-vs-empty-string encoding shift for the same sentinel,
plus a modest genuine coverage improvement — not missing data becoming available
and not a population change requiring exclusion.**

**More important finding, not previously documented: `route` is a play-level
field, not a player-level field.** Each row of `load_participation()` is one
play; `route` carries a single value (e.g. `GO`, `HITCH`, `SCREEN`) — the route
run by the pass-play's *target* (from charting), when identified. It is **not** a
per-offensive-player boolean of "did this player run a route on this play."
`offense_players` lists all 11 players on the field for every play (run or pass),
with no per-player route flag. **Computing "route participation" (the % of team
dropbacks on which player X ran a route) as PROJECT.md's Phase 3 plan assumes is
NOT directly supported by this table as-is.** It would require either (a)
approximating "ran a route" as "was in `offense_players` on a pass play" (loses
the distinction between a receiver running a route and a back staying in to
block/an o-lineman pass-blocking), or (b) a different source (`load_ftn_charting`,
2022+ only, not evaluated column-by-column in this phase — out of scope, flagged
for the orchestrator).

**Concrete pooling rule for Phase 3, given the above:**
1. Treat `route` as "target's charted route on this play," usable for
   route-tree-level features (e.g. rate of `SCREEN` targets) joined back to the
   `receiver_player_id`, not as a general route-participation flag for all
   offensive players.
2. When computing null/uninformative rates or coverage stats across the
   2022/2023 boundary, **normalize null and `""` to a single sentinel first**
   (e.g. `pl.when(pl.col('route')=='').then(None).otherwise(pl.col('route'))`)
   before comparing eras, or the null-rate time series will show a false cliff.
3. If the orchestrator wants genuine per-player route-participation (not just target's
   route), route it through `load_ftn_charting` (2022+) or accept it as
   unavailable pre-2022, rather than deriving it from `load_participation.route`.

---

## Q3 — Timestamp semantics on `load_injuries`

- **One row per `(season, week, gsis_id)`, confirmed with only 4 exceptions out
  of 55,556 rows** (2024 wk15 Tyler Conklin and 3 others — each exception is a
  genuine within-week status update, e.g. Conklin's week 15 2024 has two rows:
  `Questionable` at `2024-12-14 20:55:19 UTC` and `Out` at
  `2024-12-15 13:57:00 UTC`). This is the one place the archive **does** show a
  same-week status change, but it is a rare exception (4 players out of ~55.5k
  rows, not a general pattern), not a queryable trajectory feature.
- **`report_status` distinct values and frequencies (2016-2025):**
  `null` 28,746; `Questionable` 14,875; `Out` 10,257; `Doubtful` 1,672; `Note` 6.
- **`practice_status` distinct values and frequencies:**
  `Full Participation in Practice` 25,719; `Did Not Participate In Practice`
  15,654; `Limited Participation in Practice` 13,925; empty string 212;
  `null` 45; `Note` 1.
- **`date_modified` is a real per-row insert timestamp, not a single
  file-pull time** — contrary to what one might assume from "date_modified"
  alone: within a single team-week, the median number of distinct timestamps
  equals the median number of rows (median 5 distinct timestamps per team-week,
  up to 22), i.e. **each player's row typically has its own timestamp**, not one
  shared value.
- **But those distinct timestamps are a tight batch-write window, not a
  multi-day trajectory:** inspecting CAR week 8, 2024 in detail, all 22 players'
  rows were written between `19:07:10` and `19:16:30` UTC on **2024-10-25 (a
  Friday)** — nine minutes apart, clearly a single batch ingestion of that week's
  final report, not 22 independent daily observations.
- **Day-of-week distribution of `date_modified` across all 55,556 rows:**
  Friday 38,989 (70.2%), null 6,068 (10.9%), Wednesday 4,058 (7.3%), Saturday
  3,458 (6.2%), Thursday 2,681 (4.8%), Tuesday 141, Monday 98, Sunday 63. The
  non-Friday mass is explained by short weeks (Thursday games get a
  Wednesday-final report) and bye/early-week corrections — it is **not** evidence
  of a Wed→Thu→Fri sequence per player; it is one snapshot per player-week
  whose single timestamp varies with that week's schedule.

**Ruling, confirming PROJECT.md exactly: this table is one row per player-week
carrying only the final designation. `date_modified` is a real per-row write
timestamp (not literally identical across a whole file-pull), but because there
is only ever one row per player-week, it cannot be used to reconstruct a
DNP→Limited→Full practice trajectory. Any trajectory feature remains live-only
and must be excluded from any backtest/calibration claim**, exactly as Phase 2's
plan already assumes.

---

## Q4 — Zero-inflation, measured

**Population definitions used (stated explicitly, per the task's requirement):**
- **"Broad" population:** every row present in `load_player_stats()` for the
  given position — i.e., the player recorded *some* stat that week (rushing,
  receiving, passing, or special teams). This is **not** "every rostered
  player" — fully inactive players produce no row and are excluded from this
  population entirely (see the structural note under table 1).
- **"Non-trivial role" population:** trailing 3-game average of the relevant
  usage stat, computed with `shift(1..3)` **excluding the target week** (no
  leakage) — RB rushing: trailing avg carries ≥ 5; WR/TE receiving: trailing avg
  targets ≥ 3.

### Zero rate by position, broad population

| target | window | pos | n | pct_zero |
|---|---|---|---|---|
| rushing_yards | 2016-2025 | RB | 14884 | 17.12% |
| rushing_yards | 2016-2025 | WR | 23610 | 88.06% |
| rushing_yards | 2016-2025 | TE | 11778 | 97.28% |
| rushing_yards | 2016-2025 | QB | 6282 | 17.96% |
| rushing_yards | 2022-2025 | RB | 6166 | 17.68% |
| receiving_yards | 2016-2025 | RB | 14884 | 36.80% |
| receiving_yards | 2016-2025 | WR | 23610 | 22.21% |
| receiving_yards | 2016-2025 | TE | 11778 | 21.52% |
| receiving_yards | 2016-2025 | QB | 6282 | 98.77% |
| receiving_yards | 2022-2025 | WR | 9815 | 23.25% |
| receiving_yards | 2022-2025 | TE | 4905 | 21.63% |
| receptions | 2016-2025 | RB | 14884 | 35.75% |
| receptions | 2016-2025 | WR | 23610 | 21.89% |
| receptions | 2016-2025 | TE | 11778 | 21.01% |

**PROJECT.md's headline claim — verified exactly:** WR/TE `receiving_yards == 0`,
2022-2025, `n=14,720`, **22.71%** (WR n=9,815 at 23.25%, TE n=4,905 at 21.63%
zero-rate individually, combined WR+TE population = 14,720 rows at 22.71% —
matches PROJECT.md's `22.7%, n=14,720` precisely). Population definition = every
`player_stats` row (REG season) for position WR or TE, 2022-2025.

### Zero rate, non-trivial-role population (trailing usage, no leakage)

| target | window | pos | n | pct_zero |
|---|---|---|---|---|
| rushing_yards | 2016-2025 | RB (trailing carries≥5) | 7788 | 2.23% |
| rushing_yards | 2022-2025 | RB (trailing carries≥5) | 3184 | 2.29% |
| receiving_yards | 2016-2025 | WR (trailing targets≥3) | 13360 | 7.05% |
| receiving_yards | 2016-2025 | TE (trailing targets≥3) | 4888 | 6.94% |
| receiving_yards | 2022-2025 | WR (trailing targets≥3) | 5302 | 7.22% |
| receiving_yards | 2022-2025 | TE (trailing targets≥3) | 1979 | 6.57% |

**Interpretation: the ~22.7% "raw" zero rate collapses to ~7% once restricted to
players who were already established receivers by trailing usage** — confirming
PROJECT.md's framing that the zero spike is overwhelmingly an *availability*
problem (backups/injured/inactive players pulling the raw rate up), not a
"established starter gets randomly shut out" problem. The residual ~7% (and
~2.2% for RB rushing) is the true in-role zero rate the distribution stage needs
to model, separately from the availability stage.

### Receptions overdispersion (negative binomial justification)

Population: `player_stats` rows with `targets >= 3` (REG season).

| window | n | mean | var | var/mean ratio |
|---|---|---|---|---|
| 2016-2025 pooled | 25316 | 3.904 | 4.838 | **1.239** |
| 2022-2025 pooled | 10074 | 3.895 | 4.784 | **1.228** |

Per-season (2016-2025 pooled breakdown):

| season | n | mean | var | ratio |
|---|---|---|---|---|
| 2016 | 2584 | 3.904 | 4.763 | 1.220 |
| 2017 | 2547 | 3.679 | 4.276 | 1.162 |
| 2018 | 2484 | 3.981 | 5.235 | 1.315 |
| 2019 | 2496 | 3.931 | 5.102 | 1.298 |
| 2020 | 2494 | 4.027 | 5.043 | 1.252 |
| 2021 | 2637 | 3.936 | 4.781 | 1.215 |
| 2022 | 2510 | 3.933 | 4.909 | 1.248 |
| 2023 | 2567 | 3.901 | 4.935 | 1.265 |
| 2024 | 2509 | 3.949 | 4.928 | 1.248 |
| 2025 | 2488 | 3.796 | 4.347 | 1.145 |

**Correction to PROJECT.md:** the claimed `mean=3.98, var=5.24, ratio=1.32` is
almost exactly the **2018 season in isolation** (mean 3.981, var 5.235, ratio
1.315), not the pooled 2016-2025 or 2022-2025 figure. **The pooled ratio is
1.24 (2016-2025) / 1.23 (2022-2025), not 1.32.** Every single season measured is
> 1.0 (overdispersed), ranging 1.145-1.315, so **the qualitative conclusion is
unchanged — Poisson is still wrong, negative binomial is still the right
call — but the specific numbers Phase 4/5 should cite are ~1.24 pooled, not
1.32.**

---

## Weather — verified

- `schedules.roof` distinct values (2016-2025, 2,761 games): `outdoors` 1,920,
  `dome` 423, `closed` 370, `open` 48. `roof` itself is never null.
- `wind`/`temp` null counts track `roof` almost exactly: of 793 dome/closed
  games, 792 have null wind (the one exception is a data anomaly, not
  investigated further — immaterial at n=1). Of 1,968 outdoor (`outdoors`+`open`)
  games, **174 have null wind (8.8%)** — these are the genuine gaps.
- **Genuine outdoor-game wind gaps, per season (not dome/closed games):**

  | season | n_outdoor | n_wind_null_outdoor | pct |
  |---|---|---|---|
  | 2016 | 200 | 2 | 1.0% |
  | 2017 | 205 | 5 | 2.4% |
  | 2018 | 202 | 5 | 2.5% |
  | 2019 | 206 | 10 | 4.9% |
  | 2020 | 176 | 0 | 0.0% |
  | 2021 | 202 | 11 | 5.4% |
  | 2022 | 198 | **91** | **46.0%** |
  | 2023 | 199 | **41** | **20.6%** |
  | 2024 | 187 | 5 | 2.7% |
  | 2025 | 193 | 4 | 2.1% |

  **PROJECT.md's 2024 claim is confirmed exactly (187 outdoor games, 5 genuine
  gaps).** But this phase found something PROJECT.md doesn't mention: **2022 and
  2023 have far worse genuine weather coverage than 2024** (46.0% and 20.6% of
  outdoor games missing wind, respectively, vs. ~1-5% in every other season).
  Any weather feature or weather-conditioned backtest slice touching 2022-2023
  will have materially more missingness than the "5 genuine gaps in 187 games"
  framing implies for the rest of the archive. This should be flagged in
  `contracts/features.md` as a season-dependent missingness pattern, not treated
  as uniformly rare.
- `pbp` also carries `wind`/`temp`/`roof` per play (same values, broadcast across
  every play of the game) — redundant with `schedules`; `schedules` is the
  cheaper join (one row per game vs. one row per play).

## Vegas lines — verified

- `spread_line` and `total_line`: **0.0% null, every season 2016-2025, confirmed.**
- `away_moneyline`, `home_moneyline`, `away_spread_odds`, `home_spread_odds`,
  `under_odds`, `over_odds`: **0.0% null in every season except 2017, which has
  exactly one null game** (`2017_04_CHI_GB`, week 4: `spread_line=7.5`,
  `total_line=44.0` both present, but all four odds/moneyline fields null).
  **Correction to PROJECT.md: the "0.0% null 2016-2025" claim is accurate for
  `spread_line`/`total_line` but not literally true for the odds/moneyline
  columns — there is exactly one exception in 10 seasons of data (1 of 2,761
  games).** Immaterial for the environment features (which only need
  `spread_line`/`total_line`), but worth a footnote if moneyline-derived
  features are ever built.

---

## Findings

**F1 — `load_depth_charts` mixes historical (season/week-tagged) and
live-tracker (untagged, `dt`-keyed) rows; season 2025 has zero historical rows.
Severity: high.**
Recommendation: Phase 1's depth-chart loader must filter to
`season.is_not_null()` for any historical/backtest use, and treat the `dt`-keyed
block as a separate "current state" feed if it's used at all for live weekly
inference. Given PROJECT.md already treats depth charts as a "weak prior, not
ground truth," consider dropping it from the historical feature set entirely
rather than building special-case handling for a source this un-authoritative —
but that's the orchestrator's call, not mine to make unilaterally.

**F2 — `load_participation.route` is not player-level route-participation data;
it's the charted route of the pass-play's target. Severity: high (shapes Phase 3
feasibility for the "route participation" opportunity feature PROJECT.md
describes).**
Recommendation: either redefine "route participation" as an `offense_players`-
on-pass-plays proxy (imprecise — includes blockers/backs who stay in), source it
from `load_ftn_charting` (2022+ only, unverified column-by-column in this
phase), or drop it as a Tier-1 opportunity feature for seasons before 2022 and
accept the imprecise proxy for 2016-2021. The orchestrator should decide which of these
`contracts/features.md` adopts.

**F3 — Receptions overdispersion ratio is ~1.24 pooled (2016-2025 and
2022-2025), not the 1.32 PROJECT.md cites (that number is the 2018-only figure).
Severity: low.**
Recommendation: update the cited ratio to ~1.24 wherever it's referenced
(PROJECT.md, PLAN.md) — the negative-binomial modeling choice is
unaffected, only the specific number.

**F4 — 2022 and 2023 have materially worse genuine outdoor-game weather
coverage (46.0% and 20.6% of outdoor games missing wind) than every other
season 2016-2025 (~1-5%). Severity: medium.**
Recommendation: `contracts/features.md` should document per-season weather
missingness rather than citing only the 2024 "5 genuine gaps" figure, and Phase
3/5 should check whether models trained across this boundary need a missingness
indicator feature or season-aware imputation for wind.

**F5 — `load_snap_counts` fails loud (raises `ValueError`) for seasons before
2012, and is silently empty only for the single boundary year 2012. Severity:
low (informational correction, not a new problem).**
Recommendation: Phase 1's per-season assertion should still assert non-empty for
every season pulled — this doesn't change the required code, just corrects the
mental model of why it's needed.

**F6 — `injuries.season`/`injuries.week` are `Float64`, and `ff_opportunity.season`
is `String`, while every other table's `season`/`week` are `Int32`. Severity:
medium (join correctness).**
Recommendation: Phase 1's warehouse loader should cast every table's
`season`/`week` to a consistent `Int32` at the view-registration layer, or joins
across these tables will silently produce zero matches (a `Float64` `2016.0`
does equal `Int32` `2016` under DuckDB's implicit casting, but this should not
be left to implicit casting given how easy it is to get wrong in Polars, which
is stricter).

**F7 — `rosters.gsis_id` has 15.7% of unique IDs absent from `load_players()`,
concentrated in `status='CUT'` players who never recorded a stat. Severity: low.**
Recommendation: no action needed for the three modeling targets — confirmed
`player_stats.player_id` (the table that actually matters) has 100% crosswalk
coverage. Just don't build a feature that assumes every `rosters` row resolves
through the crosswalk.

**F8 — Odds/moneyline columns in `load_schedules` are not literally 0.0% null
across all ten seasons — one 2017 game is null. Severity: low.**
Recommendation: harmless for `spread_line`/`total_line` (the only fields the
environment features actually need, and those are genuinely 0.0% null), but
correct the "0.0% null 2016-2025" claim if it's ever extended to the
moneyline/odds columns specifically.

---

## Assumptions

- "Non-trivial role" for the Q4 restricted population was defined as trailing
  3-game average carries ≥ 5 (RB) or targets ≥ 3 (WR/TE), computed with a
  1-3 week shift so the current week is excluded (no leakage) — this is a
  reasonable, stated threshold, not a value handed down by PROJECT.md, which left
  the definition open ("say which definition you used and why"). A different
  threshold would shift the ~7%/~2.2% figures somewhat; the qualitative
  conclusion (broad zero rate is dominated by non-role players) is robust to
  reasonable threshold choices.
- Route-participation join coverage (`participation.offense_players` gsis IDs
  against `players.gsis_id`) was not exhaustively measured — the format match
  was confirmed (gsis IDs on both sides) but a full unnested join-coverage
  percentage was not computed, since Q2's finding (the field isn't per-player
  route data anyway) made that measurement lower-value for this phase. Flagged
  for Phase 1 if `participation` is used at all.
- `load_ftn_charting` was checked only for its signature and season span
  (2022+), not column-by-column, since it isn't one of the tables Phase 0 was
  asked to fully document — it's referenced only as a possible alternative
  source for Finding F2.
- Cached Parquet in `data/raw/nflverse/` uses one file per table (small tables)
  and one file per season for `pbp` (large table) — this mirrors the
  `data/raw/{source}/{season}/` convention in spirit but is not byte-identical
  to the skill's example DuckDB view pattern; Phase 1 should feel free to
  restructure this cache layout when it builds the real loader, since Phase 0's
  cache is explicitly a scratch cache, not a delivered artifact.

---

## Claims in PROJECT.md/skill found false or imprecise, with corrected values

1. **`load_snap_counts` "0 rows and no error before ~2013"** — imprecise. Only
   season **2012** is silently empty; seasons before 2012 raise `ValueError`.
   The failure mode differs by year, which matters for how Phase 1 writes its
   per-season assertion/try-except.
2. **Receptions overdispersion "mean=3.98, var=5.24, ratio=1.32"** — this is the
   2018-only figure. Pooled 2016-2025 is mean=3.904, var=4.838, ratio=**1.24**;
   pooled 2022-2025 is ratio=**1.23**.
3. **Schedules odds/moneyline "0.0% null 2016-2025"** — true for
   `spread_line`/`total_line`. **False by one game** for
   moneylines/spread-odds/over-under-odds (2017 week 4 CHI@GB has all four null).
4. **Weather "of 103 games missing wind in 2024, 98 are domes/closed roofs —
   only 5 genuine gaps in 187 outdoor games"** — confirmed exactly for 2024, but
   this framing is not representative of the archive: **2022 (91 of 198 outdoor
   games, 46.0%) and 2023 (41 of 199, 20.6%) have far higher genuine gaps.**
5. **Route participation, implicitly assumed player-level in PLAN.md's
   Phase 3 plan ("route participation... trailing windows")** — `load_participation.route`
   is a play-level field describing the charted target's route, not a
   per-offensive-player route-ran flag. The null-rate numbers PROJECT.md cites
   (63.8%/0%) are correct, but the field cannot directly produce a route-share
   feature the way "snap share" or "target share" can from other tables.
6. **`load_depth_charts` "available from 2001 onwards" (docstring) / "useful but
   frequently stale" (skill)** — the *historical, season/week-tagged* portion
   available through the installed loader stops at **2024**; season 2025 exists
   only as an untagged live-snapshot feed. This is a bigger gap than "stale," and
   wasn't previously documented anywhere in this repo.

---

## Files produced by this phase

- `contracts/observed_schemas.md` (this file)
- `data/raw/nflverse/player_stats.parquet`
- `data/raw/nflverse/schedules.parquet`
- `data/raw/nflverse/snap_counts.parquet`
- `data/raw/nflverse/participation.parquet`
- `data/raw/nflverse/injuries.parquet`
- `data/raw/nflverse/rosters.parquet`
- `data/raw/nflverse/rosters_weekly.parquet`
- `data/raw/nflverse/depth_charts.parquet`
- `data/raw/nflverse/ff_opportunity.parquet`
- `data/raw/nflverse/players.parquet`
- `data/raw/nflverse/pbp_by_season/pbp_2016.parquet` through `pbp_2025.parquet`
  (10 files, one per season)

No pipeline code, loader modules, or `STATUS.md`/`DECISIONS.md`/other
`contracts/*.md` files were created, per the phase's scope.
