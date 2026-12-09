# Gridiron — Audit

**Remediation status.** This document is the audit as found on 2026-10-14 and is kept
unedited as the record. The remediation is recorded in D-0055 in `DECISIONS.md`, and
the gate re-run that followed it in D-0056; the current verdict, a
qualified pass over 10 walk-forward seasons, is in `STATUS.md` and
`reports/calibration.html` (dated 2026-10-16).

**Date:** 2026-10-14 · **Scope:** repo at `8bec934` (2026-10-08) plus `data/`, `models/`, `reports/` as found.
**Method:** Orientation by the orchestrator, then six workstreams (A–F) run as agents. All code execution ran in an isolated
copy of the repo under the session scratchpad, apart from one `make test` run described in O1. Every blocker and
high was re-verified by the orchestrator. The **Verified** column says how: `code` (read the cited lines), `query`
(re-ran a read-only query), `probe` (re-ran a sandbox repro), or `agent` (accepted from the workstream's
reproduction, mechanism read but numbers not re-run).

---

## 1. Verdict

**The qualified calibration pass does not stand as stated.** The beneficiary features (`beneficiary_carries`,
`_targets`, `_rz`) are built from the outcome of the game being predicted. A row exists only if the player's
share in that same game rose (A1). The gate therefore scored leaked features, and the effect on the published numbers
is unknown until a retrain. The gate also scores unplayed games as zero outcomes (H1), and it validates a
different calibrator from the one production serves (H3). The pooled coverage figures do reproduce
(74.5 / 75.3 / 77.5% re-run vs 74.1 / 75.5 / 77.5% shipped), but on the same leaked inputs.

**The weekly board is not safe to rely on.** Beneficiary projections are inflated about 30% at serve time. The
TE-receptions slice that was ruled unpriceable is printed, on a page that says it is excluded. A pre-Friday
injury report is shown under a green "Injury report loaded" banner. The current season is never re-ingested,
and nothing on the board shows how old the data is.

**Top 3:** (1) A1, beneficiary outcome leakage; (2) H1, unplayed games scored as 0 in the gate and in the
production calibrator pool; (3) H2, the D-0036 TE exclusion is not in code even though four places claim it is.

---

## 2. Findings

Sorted by severity. IDs with a workstream prefix (A/B/C/D/E/F) keep the agent's numbering; H/M/O IDs mark
merged or orchestrator findings.

### Blocker

| ID | Sev | WS | Title | Evidence | Impact | Recommendation | Verified |
|---|---|---|---|---|---|---|---|
| A1 | **blocker** | A | Beneficiary features leak the outcome: a beneficiary row exists only if the player's share **in the game being predicted** rose ≥0.03 | `signals/beneficiary.py:262-268` (`work_type_rows`: `share − share_L3 ≥ _MIN_UPLIFT`, where `share` is this game's realized share). `:396-399` inner-joins those events to the pair-level control. `features/availability.py:71-87` turns them into the features. The pair magnitude `_control_uplift_and_confidence` (`:286-360`) averages over **all** seasons, including the scored week and later seasons. Query over features ⋈ player_stats, 2016-25: players with **0 touches** (n=33,607) have `beneficiary_carries>0` 0.0%, `_targets>0` 0.0%, `_rz>0` 0.02%. Players with touches (n=51,042) have 3.8%, 6.1%, 5.4%. Workstream A: 100% of fired training rows have realized − trailing ≥ 0.03; non-fired rows have 0.4–1.0%. SHAP: `beneficiary_carries` is the #6 rushing feature, `beneficiary_targets` #8 for receiving. | The OOS gate scored leaked features on about 4–6% of used rows. At serve time the forward trigger (D-0043) fires on every learned pair, so beneficiaries are projected from a feature distribution the model only saw on outcome-confirmed rows. Through the real `Predictor` (agent, n=5,310): receiving cond. mean is 33.4 actual, 34.4 with train-style features, **46.6 served**; rushing 17.7 / 18.2 / 23.4. On rows where the beneficiary did not get extra work: 30.8 actual vs 56.8 served. That is phantom edge on overs. | Build the training-time trigger without the beneficiary's same-game share: apply every learned pair on every confirmed absence. Learn the uplift walk-forward, from seasons < S only. Rebuild signals and features, retrain, and re-run the gate before quoting any gate number. Extend the D-0027 "nullness encodes outcome" check to "zero/nonzero encodes outcome". Note that beneficiary signals exist only for 2019+ (D6), so the leak covers 2019-2026. | code + query (served-inflation numbers: agent) |

### High

| ID | Sev | WS | Title | Evidence | Impact | Recommendation | Verified |
|---|---|---|---|---|---|---|---|
| H1 (B1, E3, B10) | high | B/E | Unplayed games are scored as 0 outcomes: in the gate, in the production calibrator pool, and in the OOS/track-record file | `models/dataset.py:69-88` COALESCEs missing `player_stats` to 0 with no "game completed" filter. `models/train.py:159-163` has a comment saying only completed games are stored, followed by `if True:`. Every `test_df` row goes into `label_over` and the calibrator pool (`:213-241`). `fit_production_calibrators` (`:326-349`) uses the whole pool, 2026 included (manifest `trained_seasons=[2016, 2026]`). Gate: `reports/calibration.html` shows `n=78,072 scored`. 2017-25 rows with non-null stage 1 = 76,016 (query), so 2026 contributed 2,056. 2026 weeks 1-3 have at most 1,551 rows, so **≥505 week-4 rows were scored on 2026-10-01, before week 4 was played**. OOS file: 2026 week 3 rushing zero rate 0.793 vs 0.74–0.77 in weeks 1-2, which is the Monday-night game (33 rows) stored as 0. | Today's contamination of the served calibrators is small, but it is the normal live state: training mid-week with next week's features built mislabels about 470–520 rows per target. The gate's 2026 slice is wrong (receiving t=24.5: +3.4pp as run vs −0.9pp with unplayed rows removed, agent). It is the D-0039 failure family again, inside the gate. | Filter to games with `schedules.result IS NOT NULL` in `load_modeling_frame` (or in both callers). Delete the `if True`. Add a test that an unplayed week contributes 0 scored rows and 0 pool entries. | code + query |
| H2 (C1, B3) | high | B/C | D-0036 (TE receptions t<2.5 excluded from pricing **in code**) is not enforced. The board prints the slice and says it is excluded | No guard in `Predictor.predict_over` (`models/distribution.py:121-144`). `report/week.py:41` prices receptions at 1.5 and `:201` calls `predict_over` for every row. `reports/week.html` Receptions table: Trey McBride TE P(>1.5)=1.00, Tyler Warren 0.95, Isaiah Likely 0.93, Sam LaPorta 0.85, George Kittle 0.84. The same page (`week.py:301`), `backtest/findings.py:171-173` ("excluded from EV computation **in code**"), `fantasy/waivers.py:20` and STATUS.md:22 all claim the exclusion. There is no test. | The one slice the gate ruled uncalibrated (−12 to −14pp) is on the board, next to a sentence saying it isn't. D-0037 defect class. | Add a guard in `predict_over` (NaN for target=receptions, position=TE, t<2.5), render "excluded" on the board, derive the report sentence from the guard, and add a test. | code + query |
| H3 (B2) | high | B | The gate validates a calibrator and model fit that production does not serve. The "max \|diff\| = 0.0" wiring check is a tautology | Production calibrators are fit on 4-5 spot thresholds (`train.py:54-61` `_SPOT_THRESHOLDS`). The gate fits its own on the dense `THRESHOLD_GRIDS` (`backtest/calibration.py:53, 232-284`). The manifest serves **identity** for `receiving_yards/RB`, while the gate's calibrator for that group is isotonic (agent: max\|Δ\| 0.180; `receptions/RB` is the reverse, 0.049). The served boosters (trained 2016-2026) are never scored out of sample. The wiring check (`calibration.py:319-364`) calls the same functions on both sides. | The gate certifies a procedure, not the artifact. For 2 of 11 groups the served method differs from the validated one. Mitigating: on 2026 week 4 (unseen by the served model), 2 of 20 exploratory reliability cells fall outside their 95% CI (agent). | Fit the production calibrator from the pool the gate scores, or have the gate apply the manifest calibrators to its last fold. Forward-score the served model on each completed week. Describe the wiring check as a plumbing test. | code (structure, manifest methods); magnitude: agent |
| H4 (B4) | high | B | The two-stage composition gives probability 0 to outcomes from "active but not used" weeks. This is the structural root of D-0033/D-0036 | `P(X>t) = p_active · p_used · P(X>t \| used)` (`distribution.py:135-143`), where used = touches ≥ 3. Query 2017-25, receptions > 1.5: TE 865 of 5,401 (**16.0%**) from touches<3 rows; WR 840 of 12,577 (6.7%); RB 160 of 5,798. For receptions > 2.5 the share is 0% by construction, which is why the cliff is at 2.5. Agent: TE receiving >19.5 is 15.3% from not-used rows; post-calibration residuals are TE rec 19.5 −6.5 to −7.8pp and WR receptions 1.5 −4.4 to −5.8pp. | Slices that are **not** excluded and are on the board (TE receiving 19.5, WR receptions 1.5) carry a 5–8pp under-prediction of P(over), which over-predicts P(under) (D-0035). The calibrator only partly absorbs it. | Add the third term, `p_active·(1−p_used)·P(X>t \| active, not used)`, or lower the stage-2 population threshold. Until then, extend the exclusion or flag these cells. | query (residuals: agent) |
| A2 | high | A | Usage signal: trailing target/carry share counts playoff weeks as 0. That deflates `p_used` for playoff-team players in weeks 1-3 | `signals/usage.py:119-123`: `pop` is `rosters_weekly` with **no `game_type` filter**, while `stats` (`:127-135`) is `season_type='REG'`. POST weeks join to nothing and are COALESCEd to 0.0 (`:138-139`), then enter the trailing window. Agent: week-1 `target_share_L3` for previous-season playoff teams, features 0.176 vs usage signal 0.071 (non-playoff ratio 0.85). Active players with ts_L3 > 0.10, week 1: playoff-team p_used 0.623 vs actual 0.805; non-playoff 0.770 vs 0.785. | `P(active & used)`, and so P(over), is deflated by up to 18pp in weeks 1-3 for every prior-season playoff team. A position-group calibrator cannot correct a team-history subgroup. | Filter `pop` to `game_type='REG'` (or include POST stats consistently). `availability.load_trailing_snap_share` has the same unfiltered pop; it is correct only because `snap_counts` includes POST. | code (magnitude: agent) |
| H5 (E1, A3) | high | A/E | The board shows a green "Injury report loaded" banner on a partial or pre-Friday report | `report/week.py:115-118` counts **all** `injuries` rows (`COUNT(*)`, any status), and `:276-279` prints "N designations … reflected below". Published `reports/week.html` (2026 Wk 4, generated Thu 2026-10-01): "Injury report loaded — 257 designations", and the page has 0 "Listed <b>…" player flags. Week 5 at the Oct 8 ingest: 222 rows, 213 with `report_status` NULL; all 9 designations are DAL/TB (the TNF game). | The everyone-healthy case is presented as a loaded report. Players later ruled Out on Friday are priced at p_active ≈ 0.95, and the forward beneficiary trigger can't fire for Sunday teams. | Count `report_status IS NOT NULL` per team, show which teams have a Friday report and when injuries were pulled, and label the rest "awaiting report". | code + query |
| H6 (F1, E5, E6) | high | E/F | The documented weekly loop never refreshes the current season, `make report` defaults to week 3, and the board has no data-freshness stamp | `ingest/nflverse.py:228`: `if refresh or not path.exists()`. Once `2026.parquet` exists it is never re-pulled without `--refresh`. Makefile `ingest:` passes no `--refresh`, and neither the `live-projection` skill nor any doc mentions it. Makefile:6 sets `WEEK ?= 3`. `gridiron weekly` is a stub (`cli.py:478-480`, exit 1). The board stamps only "Generated {now}" (`week.py:261`). The cache stops at 2026-10-08 16:47 (week 5 `result` NULL in the cache, although the week was played). Raw 2026 files carry no `fetched_at`. | `make ingest && make features && make report` reports success, serves last week's injuries and rosters, and overwrites the git-tracked `reports/week.html` with week 3 (already played) under today's date. | Always refresh the current season, or warn when the cache is older than N hours. Infer the week from `schedules` (first REG week with unplayed games), or require it. Stamp each source's `fetched_at` on the board. Implement or remove `weekly`. | code |
| E9 | high | E | The CBS access token is written to logs | `fantasy/cbs.py:39-49` passes `access_token` as a **query parameter**. `cli.py:31` sets root logging to INFO, and httpx logs the full request URL at INFO. Orchestrator probe with a fake token and `MockTransport`: `httpx: HTTP Request: GET https://api.cbssports.com/fantasy/league/rosters?access_token=<FAKE-TOKEN-PRESENT> "HTTP/1.1 200 OK"`. The ESPN cookie path did not log (agent). | Breaks PROJECT.md's "never echoed to a log". Under cron, stderr usually lands in a file or mail. No real token was used or found anywhere on disk or in git. | Set the `httpx`/`httpcore` loggers to WARNING, send the token as a header if CBS accepts one, add a redaction filter, and add a test. | probe |
| E2 | high | E | The player summary "missed by X on average" averages across targets with different units, and counts target-rows as weeks | `report/player_panel.py:204-209`: `errs = (record["cond_pred"] - record["actual"]).abs()` runs over every target row (receiving yards, rushing yards and receptions together; `track_record` returns all targets, `:105-108`). Agent repro (Jefferson 2026): "Across 9 out-of-sample week(s) … missed by 11.5". Per-target misses over **3** weeks are receiving 29.6, receptions 3.3, rushing 1.5. The real board shows "Across 9 out-of-sample week(s)" on 263 panels. | The board's own honesty feature understates WR misses about 2.6x. A wrong number on the board. | Report the miss per target, and count distinct weeks. | code (Jefferson numbers: agent) |
| A4 | high | A | The D-0044 live-projection guard skips on the worst regression and compares a week with itself from Thursday night to Monday | `tests/test_live_projection.py:60-83`: `_played_and_unplayed_week` calls `pytest.skip` when the unplayed week has 0 feature rows. So `test_features_exist_for_an_unplayed_week` **skips** in exactly the case it exists to catch. `MAX(p.week) … WHERE p.week <= u.week` gives played_week == unplayed_week once any game of week N is final. Agent mutation (inner JOIN at `features/opportunity.py:174`): 4 skipped, exit 0. The 0.30 null-spike tolerance passes `is_indoor` 0.000 → 0.190. | The standing guard for D-0039 cannot fail in the no-rows case and is blind for 4 of 7 days each week. | Fail, don't skip, when the next scheduled week has 0 feature rows. Choose played_week as the latest **fully** played week below unplayed. Tighten the tolerance or list exemptions by name. | code (mutation: agent) |
| H7 (A5, A6) | high | A | The leakage and walk-forward tests don't exercise production code. Injected current-week leaks and in-sample fits pass | `tests/test_features.py:127-142` (`test_window_construct_never_includes_current_row`) tests a SQL frame string the test supplies itself, not the production query. Agent mutations, all in the sandbox and reverted: trailing windows changed to `… AND CURRENT ROW` (19 of 25 features) gives test_features **23 passed**. `.shift(1)` removed from signal trailing windows gives test_signals **27 passed, 1 skipped**. Calibrator or p_active or usage fit on the scored season (`seasons[:i+1]`) gives the relevant tests passing. The code as written is walk-forward; only the guards are missing. | The gate's "every leakage check passes" rests on tests that would not catch the most common leakage bug, and did not catch A1. | Pin each production function on a synthetic warehouse with a sentinel current-week value. Assert season-S predictions are invariant to season-S labels. | code (mutations: agent) |
| B5 | high | B | `gridiron calibrate` / `make calibrate` crashes after writing the report, and its summary line would quote the statistic D-0038 forbids | `cli.py:311-313` reads `t["interval_coverage_pooled"]`, but the result nests coverage under `["raw"]` / `["calibrated"]` (`backtest/calibration.py:859-868`). Agent: `exit 1 KeyError('interval_coverage_pooled')`. `tests/test_cli.py:24` skips calibrate. A naive fix would print **naive pooled** coverage "(target 80%)". | `make calibrate` is part of PROJECT.md's "definition of working" and fails. | Print the calibrated two-sided coverage, labelled as measured, and add a CliRunner smoke test with a stubbed result. | code |

### Medium

| ID | Sev | WS | Title | Evidence | Impact | Recommendation |
|---|---|---|---|---|---|---|
| O1 | medium | D | **`make test` writes into production `data/`.** The audit brief's assumption that it is safe is false | `tests/test_signals.py:427-436` call `sb.build_signals([2019], con=con)`, which writes to the real `SIGNALS_DIR` (`signals/build.py:54-64`): `signals/2019.parquet` and `role_change_live.parquet` (rebuilt from the live news archive, with a real localhost Ollama check). The `con` fixture uses `open_warehouse()`, a non-read-only connect plus `CREATE OR REPLACE VIEW` (`ingest/warehouse.py:138-142`). Running `make test` during this audit set those files and `data/gridiron.duckdb` to mtime 2026-10-14 09:35:39. The rewritten 2019 file differs from the Oct 8 file only by float noise (max \|Δp_active\| 4.3e-13; matches `features/2019.parquet` on all 8,124 rows), so no data was damaged. `tests/test_news_ingest.py:17-20, 86` also hit the live ESPN RSS network. | A test run can silently change what the board and the next training run read. | Redirect `paths.*` to `tmp_path` in a session fixture, open the warehouse `read_only=True` in tests, and put network tests behind an opt-in marker. |
| C2 | medium | C | STATUS and D-0038 say the model "beats the naive baseline in all 9 seasons, all 3 targets", with 11.7 / 14.7 / 16.2% MAE gains. False for the shipped models | `models/train_diagnostics.json` walk-forward: **2017 rushing model MAE 5.450 vs baseline 5.282 (model loses)**. Pooled gains are 4.0% / 7.9% / 7.6% (orchestrator recompute). `reports/calibration.html` agrees ("2017 … −3.2%"). STATUS.md:192-199, :234; DECISIONS.md:962. | A piece of cited gate evidence is false, and the headline gains are overstated 2–3x. | Update STATUS/D-0038 with the current per-season table, and record the 2017 rushing loss as a finding. |
| M1 (E7, E8, E4) | medium | E | The board's "track record" is a frozen retroactive backtest, not forward predictions from the served model. It also compares the wrong quantity and can fall back to stored zeros | The OOS file (2026-09-28) covers 2026 weeks 1-3 only and is rewritten only by `gridiron train`. The served model (trained 2016-2026) differs from the per-fold model being graded. The board says it "grows a row each week" (`week.py:349-353`); it hasn't since 09-28. `cond_pred` = E[X \| touches≥3], but 43% of kept 2026 rows (1,410 of 3,279) had touches < 3 (agent). `player_panel.py:102`: `if live_actuals is not None and live_actuals.height:`, so an empty live frame falls back to stored COALESCE-0 actuals, which is the d22a0e8 bug again. No look-ahead was found; DNPs are dropped, not scored. | The track record misstates both what it grades and how well the model does. | Write each week's served predictions to an append-only forward log before kickoff and grade that. Grade only used weeks, or the unconditional mean. Treat empty live outcomes as no outcome. |
| B7 | medium | B | Calibrated probabilities saturate at exactly 0 or 1 | All 6 isotonic maps reach y=1.0 (QB rushing for raw ≥ 0.747). Served P(rush > 19.5) = 1.000 on 2.4% of 2025-26 RB rows. The board shows McBride P(rec > 1.5) = 1.00. WR/TE rushing tails underflow to about 1e-35 (`quantile.py:149-166`). `is_degenerate` (`calibrate.py:154-189`) checks only the global span. | P(under) = 0 is a certainty claim, a local D-0034-class failure. | Clip to something like [0.01, 0.99], floor the tail scale, and add a local flat-segment check. |
| B8 | medium | B | The calibration-layer design was chosen after seeing gate results, with no frozen holdout | `calibrate.py:197-205` (multi-fold selection adopted because a single split favoured identity "even though … walk-forward evaluation clearly showed calibration helping"). Position groups come from Phase 5 findings (`:34-43`). Clean: `_LGB_PARAMS` and `QUANTILE_GRID` are unchanged since before the gate. | The analyst degrees of freedom D-0047 targets, on the component that most affects prices. | Run the D-0047 frozen-design holdout on the calibration design. |
| B9 | medium | B | The D-0047 frozen holdout and D-0050 three-test protocol exist only in prose | No harness, script or test in `src/` or `tests/`. The E4 evaluation code is not in the repo. `backtest-protocol/SKILL.md` was last changed 2026-09-17 and mentions neither test. | Nothing stops the next experiment shipping without them. | Add a small acceptance-harness module, and update the skill. |
| A7 | medium | A | `observed_at < kickoff` is vacuous for 2025 (a gate season) and 2026 (live). Kickoff times are ET relabelled as UTC | `injuries.date_modified` null rate: 0.0 for 2016-24, **1.0 for 2025 and 2026**, so every availability signal gets a synthetic kickoff − 4d. `availability.py:183-190` treats `gametime` ET as UTC (conservative by 4–5h). `safe_observed_at` (`:227-232`) re-times post-kickoff rows but keeps their `report_status`. Against the true ET kickoff, 24 latest-designation rows in 2016-24 are post-kickoff (7 in skill-position features). | The guarantee "enforced in the join" protects nothing for the seasons nearest live use. | Record ingest time as `observed_at` when `date_modified` is null, drop (don't re-time) post-kickoff rows, and convert from America/New_York. |
| A8 | medium | A | D-0041 is documented, not fixed, and a new `is_indoor` serve-time null skew exists | Week 5: wind/temp 100% null, so `wind_is_missing`=1 for every game. `roof` is null for 34 retractable-roof team-games, giving `is_indoor` 19% null vs about 0% in training. Measured on 2025 rows with serve-style masking: receiving cond. mean \|Δ\| 0.39 yd mean, 1.34 yd p95; P(rec > 39.5) p95 \|Δ\| 1.1pp. | Small with current weights, but unresolved. | Take D-0041 option 1 (drop `wind_is_missing` for indoor games), and map a null `roof` to the stadium's modal value. |
| F3 | medium | F | Text flagged as instruction-shaped still reaches the board and the "News-reported designations" overrides | `ingest/news.py:173-183` keeps flagged rows with no flag column. `news_resolve.py` and `week.py:137-164` never re-scan. Sandbox repro: an "Ignore all previous instructions…" title resolved to a player and became an `Out` override. | Breaks D-0015 ("ignored"), and renders in the git-tracked board. | Store a `suspicious` flag at ingest, and filter on it in `news_resolve`. |
| E11 | medium | E | Scraped text goes into the Ollama prompt unmodified, and the model's reply can raise confidence | `role_change.py:111-116` inserts `text[:500]` directly. The patterns at `news.py:71-82` miss "Ignore previous instructions" (no article), "Disregard previous directions" and "[INST]". Mocked reply: confidence went 0.25 → 0.65 with nothing logged. Mitigation: role_change feeds no feature and does not appear on the board (F12). | Fetched text can steer a stored signal. | Delimit the text, accept only fixed labels, broaden the patterns, and never let model output raise confidence on its own. |
| F5 | medium | F | The "If he plays" column means E[X \| 3+ touches], not E[X \| suits up] as the callout says | `week.py:281-288` callout. `predict_conditional_mean` conditions on used = touches ≥ 3 (`usage.py:83`). Puka Nacua: cm 59.9 vs um 29.8. Max gap in the top 25 is 27 yd. | Readers overestimate the suits-up number. | Relabel the column, or compute E[X \| active]. |
| E10 | medium | E | An ESPN schema change gives a silently empty roster | `espn.py:102` uses `.get("roster",{}).get("entries",[])`. A renamed key gives 0 players with no error. HTTP errors do raise. | Breaks PROJECT.md's "never a silent empty". | Raise when the user's team has 0 entries or lacks `roster`. |
| E16 | medium | E | One failing source aborts a refresh partway, leaving mixed-age tables with no stamp | `nflverse.py:476-512` loads tables in sequence. `news.py:199-200` lets one dead feed skip the rest. A week-level partial pull is accepted silently. | Loud failure, but no partial refresh and no visibility. | Make each table independent, with its own status and stamp. |
| F2 | medium | F | `--refresh` re-serves the Sep-17 legacy flat cache for 2016-2025 instead of re-pulling | `nflverse.py:228-233` tries `_try_legacy` first. Sandbox: `refresh=True`, fetch never called. | Upstream stat corrections never land. | Skip the legacy path on refresh, or prune it. |
| C3 | medium | C | D-0048's remediation was never applied: the cancelled lines/EV scope is still taught as current | `contracts/lines.md:5-6` has no cancellation banner. PROJECT.md:5-17, :44, :188, :195-207, :247, :251; README.md:3-5, :83-92; PLAN.md:202-260; KICKOFF.md:114, :134-148. | The failure D-0048 names: an agent following PROJECT.md:44 builds lines/EV. | Apply the D-0048 edits. |
| C4 | medium | C | Dead or misleading CLI and Makefile surface left from the cancelled scope, pinned by tests | `gridiron lines parse` / `ev` exit 1 "lands in Phase 6". `backtest` says "lands in Phase 5" (Phase 5 is done). `weekly` is a stub. `ingest --sources lines` **exits 0** after doing nothing. `tests/test_cli.py:18, 30, 53-54` pin the stubs. | `make lines` / `make ev` / `make weekly` mislead. | Remove them, or say "cancelled (D-0048)". |
| C5 | medium | C | D-0051 was applied only to PROJECT.md. Five files still ban credentials outright | README.md:67-70; contracts/lines.md:27-29; KICKOFF.md:32; the data-ingest agent brief (lines 13-18); `nflverse-ingest/SKILL.md:42-46`. | D-0051 exists because this wording caused a refusal. | Carry the wording into all five files. |
| C6 | medium | C | Fantasy scope (ESPN, CBS, waivers, rankings) has no STATUS entry, phase, contract, or decision beyond the credential rule | No fantasy hits in STATUS, ORCHESTRATION, contracts or README. CBS (a deprecated API) is not in D-0051. No contract for `data/raw/rankings`. | New outputs with no recorded scope ruling. | Add a STATUS section, a decision entry, and a small contract. |
| C7 | medium | C | `fantasy/waivers.py` and `ingest/rankings.py` have no tests | `test_fantasy.py:15-17` imports only board, cbs, espn, credentials and roster. | The Waiver Central filters and the ECR archive are untested. | Add unit tests with the network monkeypatched. |
| C8 | medium | C | STATUS.md contradicts itself and is three weeks stale | Phase 7 "not started" (:44) vs a shipped board. 10 vs 9 seasons (:18 vs :221). Three different coverage triples (:23, :237, and the report). :286 says "`src/gridiron/` still does not exist". :16-17 timestamps are wrong (actual manifest 09-28, report 10-01). D-0046 to D-0051 are absent. | The "single source of truth" misleads. | Rewrite STATUS against the current state. |
| C9 (D2) | medium | C/D | The documented cold-clone sequence omits `make signals`, which `make features` needs | PROJECT.md:258 and README.md:63. `features/availability.py:64-72` reads `FROM signals`. Executed by D in the sandbox: an empty signals dir gives `CatalogException: Table with name signals does not exist!` | The "definition of working" would fail on a cold clone. | Add `make signals`. |
| C10 | medium | C | Contract enums don't match the warehouse | `report_status`: the contract says Out / Doubtful / Questionable / null, but the data has NoReport 79,488 and null only 96, plus an undocumented `Note` (2 rows). `role_change_direction`: the contract says up / down / unclear, the data has promotion / demotion. `signal_id` and `supersedes` are undocumented. | A consumer filtering `IS NULL` for "no report" gets 96 rows instead of about 79k. | Amend the contracts, and rule on `Note`. |
| C11 | medium | C | The design spec still says "E4 ACCEPTED" and "awaiting user review" | `docs/specs/2026-09-24-…md:3, :126`, vs D-0049 and `early_shrink.py:71`. | Readers get a reversed result. | Add a banner pointing at D-0049. |
| C12 | medium | C | 9-point quantile grid with linear CDF interpolation; a CLI docstring says "not interpolated" | `quantile.py:43` (0.05 … 0.95, with 0.20 spacing in the body). `yards_survival` interpolates linearly (`:114-140`). `cli.py:261-262` says otherwise. Interpolation error was not measured. | The PROJECT.md:152-154 concern is reduced, not removed. | Fix the docstring, and measure the error at the board thresholds. |
| B6 | medium | B | The generated report still uses "conservative / safe direction" framing, which D-0035 bans | `backtest/findings.py:288, :341, :384`. `calibration.html` contains "conservative direction" twice and "safe/safer direction" twice. | The ruling is contradicted in the gate document. | Remove the phrases, and add a `test_findings` assertion against them. |

### Low

| ID | WS | Title | Evidence | Recommendation |
|---|---|---|---|---|
| A9 | A | Availability calibrator *method* is selected on pooled bin-MAE that includes the scored seasons | `availability.py:703-712` | Select per season from seasons < S |
| A10 | A | `test_opp_pos_rank_is_null_in_week_one` asserts behaviour production doesn't have | Production week-1 null rate is 0.0 for 2021-26 | Rename, or test multi-season |
| A11 | A | The `backtestable` flag is never read, and forward beneficiary rows are written `True` | `beneficiary.py:488`; no reader in `src/` | Filter on it, and set forward rows to False |
| A12 | A | `signals.md:73` says `observed_at` is "floored to the report day"; the code uses raw `date_modified` | — | Align |
| B11 | B | `--seasons` is ignored by `train`, and production trains on the partial current season | `train.py:350-353`; manifest `requested` ≠ `trained` | Honour the flag or remove it |
| B12 / C17 / F15 | B/C/F | Coverage figures are hard-coded on the board and in STATUS and have drifted | `week.py:299` 74.4 / 75.4 / 77.5 vs report 74.1 / 75.5 / 77.5 vs D-0038 73.0 / 76.6 / 77.6 | Render from the gate result |
| B13 | B | Quantile crossing is frequent (41% of rushing rows) and fixed by cumulative max | `quantile.py:104`; served P(X > t) is monotone (checked) | Use rearrangement or monotone fitting |
| B14 | B | The early-stopping split is "newest player IDs", not "most recent season" as documented | `quantile.py:28-30, 60-66` | Sort by season, or fix the docstring |
| B15 | B | Tail rules are fragile when q90 ≈ q95, and `yards_mean` uses a different tail from survival | `quantile.py:129-166` | Floor the scale, unify the tails |
| B16 | B | MAE, segment and worst-cells tables carry no CIs; segments are labelled "pre-registered", not hypotheses; worst-cells has no multiplicity note | `backtest/report.py:106-196` | Add CIs and labels |
| B17 | B | STATUS timestamps are stale | see C8 | — |
| C13–C15 | C | PROJECT.md layout lists the non-existent `lines/`; cli.py docstrings say "every command past Phase 4 is a stub"; skills reference `lines/parse.py`; README says "four skills" (there are 5) | PROJECT.md:247, :251; cli.py:3-7, :39, :297, :483 | Sweep |
| C16 / E17 | C/E | `.secrets/README.md` is gitignored, so a clone loses the setup instructions the error messages point to. CBS is not documented in it | `.gitignore:35`; `credentials.py:58, :95` | `.secrets/*` plus `!.secrets/README.md` |
| C18 | C | `make report` defaults to week 3 | Makefile:6 | Covered by H6 |
| C19 / F13 | C/F | `statsmodels` is declared but unused; `numpy` is used but undeclared; nflverse data is unpinned upstream | pyproject.toml | Clean up, and record `fetched_at` |
| E12 | E | The suspicious-content scanner isn't run on rankings or fantasy text. `data/logs/` is empty because nothing matched (0 hits on 717 news rows), not because logging is unwired | `ingest/rankings.py` | Scan rankings text |
| E13 / F4 | E/F | The news glob depends on the working directory: from another directory, 0 items and "No archived news" | `week.py:144` | Use `NEWS_RAW_DIR` |
| E14 / F9 | E/F | RSS links render as `href` regardless of scheme (`javascript:` survives) | `week.py:178, :313` | Allow only http(s) |
| E15 | E | Waivers use the newest rankings regardless of age, and the scrape date is not shown | `waivers.py:43-50` | Show it, and warn on mismatch |
| F8 | F | `suspicious_content.log` stores up to 500 characters of payload, which agents are told to read and report | `news.py:100-104`; `role_change.py:150-154` | Log URL, pattern and hash only |
| F10 | F | `prune_cache` is safe as built (dry-run default, touches only `raw/nflverse`), but deletes on directory-non-empty rather than season coverage, and has no tests | `prune_cache.py:38-43, 64` | Check coverage; add a test |
| F11 | F | `make clean-cache` removes a directory nothing creates, and says it removes the Parquet cache | Makefile:69-71 | Remove it, or point it at prune |
| F12 | F | Role-change signals (and their Ollama calls) feed nothing | No reader in features, models or report | Wire them in or remove them |
| F14 | F | `gridiron project` builds SQL with an f-string | `cli.py:265-267` | Use bound parameters |
| F16 | F | `attic/` is inert (no scripts, nothing references it) | — | Optionally drop the stale `.gitignore` lines |

### 2a. Workstream D: code quality, tests, reproducibility

D's duplicates are merged elsewhere: D1 → H1 (D independently found 31 CHI/PHI week-3 rows stored with `actual=0` on all three
targets); D2 → C9 (D **executed** it: an empty signals dir makes `build_features_table` raise
`CatalogException: Table with name signals does not exist!`); D3 → A7; D4 → A10; D5 → B14; D7 → H6/F2; D8 → B11.

| ID | Sev | Title | Evidence | Impact | Recommendation |
|---|---|---|---|---|---|
| D6 | medium | `rosters_weekly` has no INA status for 2016-18, so there are zero beneficiary signals for 3 of the 10 training seasons | Orchestrator query: INA count by season is 0 / 0 / 0 for 2016-18, then 2,966 – 3,611 per season from 2019. Beneficiary signal rows exist only for 2019+. Undocumented in DECISIONS, contracts and STATUS. | `beneficiary_*` = 0 by construction for 2016-18, a structural break the model learns. Inactive players read as ACT in those seasons. It also means A1's leak is confined to 2019-2026. | Document it. Start the beneficiary features in 2019 or mask them, and revisit when fixing A1. |
| D9 | medium | `make setup` doesn't enforce the lock or install test deps | Makefile:9 runs `uv sync` with no `--locked` or `--extra dev`. pytest and ruff are only in the `dev` extra (`pyproject.toml:25`). | On a cold clone, `make test` can't find pytest, and `uv sync` on an existing venv removes it. The lock is honoured but not enforced. Reasoned, not run. | `uv sync --locked --extra dev`, or move pytest to `[dependency-groups]`. |
| D10 | medium | Test fixtures open the warehouse writable, so the suite fails whenever anything else holds the DB | `test_signals.py:37`, `test_features.py:61`, `test_models.py:38` and `test_live_projection.py:41` call `open_warehouse()`. With another process holding the DB: `3 failed, 154 passed, 37 errors` (`IOException: Could not set lock`). | A running notebook or `gridiron report` breaks `make test`. It extends O1. | Use `:memory:` plus `register_views`, as `test_warehouse.py` already does. |
| D11 | medium | Idempotency and registration tests compare row counts, not content. One patches the wrong module | `test_signals.py:434-437` and `test_features.py:441-445` check counts only. `test_features.py:432` patches `build.FEATURES_DIR`, but `register_views` reads `warehouse.FEATURES_DIR`, so it asserts against the real file. | They pass on any build that keeps row counts the same. | Use `assert_frame_equal(atol=1e-9)` and patch the right symbol. |
| D12 | low | The board silently drops SHAP drivers on any exception, and always explains receiving yards (also for QBs and RBs) | `report/week.py:368-371` | Log the exception; pick the target by position |
| D13 | low | Broad excepts reviewed; no other silent-wrong path. `role_change_live` output depends on whether Ollama is up | `signals/build.py:48`, `role_change.py:104, 133`, `nflverse.py:205` (non-transient errors retried) | Narrow `_is_transient` |
| D14 | low | Kickoff ET labelled UTC, and the expression is duplicated 4 times, so the kickoff tests are partly tautological | `availability.py:184, 217`; `features/availability.py:44, 58`; `calibration.py:610` | One shared helper with America/New_York (see A7) |
| D15 | low | Cancelled or postponed games are zero-filled as 0-snap weeks | `availability.py:287`. 2020: 314 rows / 4 team-weeks; 2022: 153 rows / 2 team-weeks | Zero-fill only team-weeks with a played game |
| D16 | low | The 2016 week-1 population is inflated (777 players, 454 with no stats, vs about 500 in other seasons) | Query by D | Investigate the cut-down-day rows |
| D17 | low | `report --out` resolves against the cwd, while `calibrate --report` resolves against PROJECT_ROOT | `cli.py:306, 338` | Resolve against PROJECT_ROOT |
| D18 | low | Dead code (`baseline.load_raw_targets`, `warehouse.view_row_counts`); duplicated helpers; `prune_cache` deletes the flat `depth_charts.parquet` used as `load_depth_charts_live`'s offline fallback | `prune_cache.py:41-44`; `nflverse.py:409-413` | Factor out the helpers; warn in prune |
| D19 | low | Determinism: LightGBM fits reproduce exactly (default seeds), signal fits vary about 1e-13 (unordered DuckDB rows). nflverse upstream is unpinned and the manifest has no provenance (git SHA, data hashes) | D's rerun diffs; `models/manifest.json` | Set `seed` / `deterministic`, add `ORDER BY`, record provenance |

**Module test coverage** (statement-level, stdlib tracer over the full suite; pytest-cov isn't installed):

| Module (lines) | Coverage | Direct tests | Quality |
|---|---|---|---|
| signals/availability.py (881) | 97% | yes | Strong synthetic leakage tests, but these don't pin production windows (H7) |
| **backtest/calibration.py (906)** | **10.5%** | **none** | The gate's own walk-forward, scoring and leakage audit are untested (where H1 and H3 live) |
| ingest/nflverse.py (518) | 74% | yes | Fail-loud and crosswalk tested; refresh, legacy and staleness paths untested (H6, F2) |
| signals/beneficiary.py (498) | 98% | yes | Forward trigger tested; real-data tests are `>0`-style and did not catch A1 |
| cli.py (493) | 19% | `--help` only | No command body runs (B5 slipped through) |
| backtest/findings.py (482) | 97% | yes | Good |
| **report/week.py (456)** | **0%** | **none** | Two tests read the pre-generated `reports/week.html` and skip if it's absent (H2, H5, E2 slipped through) |
| **models/train.py (444)** | **4.9%** | **none** | Walk-forward, pool and production fit untested (H1) |
| signals/usage.py (380) | 98% | yes | Good null-population pin; did not catch A2 |
| signals/role_change.py (304) | 76% | yes | Ollama mocked offline |
| backtest/report.py (406) | 9.7% | none | — |
| report/player_panel.py (252) | 68% | yes | Good behavioural tests; misses the empty-frame fallback (M1) and the blended miss (E2) |
| models/calibrate.py (286) | 87% | yes | Strong |
| ingest/rankings.py, fantasy/waivers.py, prune_cache.py | 0% | none | — |

Full suite (sandbox and real): **193 passed, 1 skipped** (`test_signals.py:516`, "no part-played week in the
warehouse right now"). One test makes a live GET to espn.com.

---

## 3. Claims ledger (Workstream C, abridged to checkable claims)

| Claim | Source | Verdict | Evidence |
|---|---|---|---|
| Tool ranks posted prop lines by EV; output is P(over), the de-vigged prob, and the edge | PROJECT.md:5-17, README:3-5 | **false** | D-0048; no lines/devig/EV code; `ev` is a stub |
| `make lines` parses the inbox into the line archive | PROJECT.md:195-207, README:83-92 | **false** | Stub, exit 1; inbox empty |
| No web server, proxy or containers; retired files in `attic/` | PROJECT.md:71-72 | holds | No server imports; attic is inert |
| Stack includes statsmodels | PROJECT.md:66 | stale | Never imported |
| 22.7% of WR/TE weeks have exactly 0 receiving yards (n=14,720) | PROJECT.md:137 | holds (REG) | Query: 14,720 / 0.2271 |
| Receptions var/mean is 1.245 | PROJECT.md:147-148 | holds | 26,488 rows, 1.2448 |
| Two-stage zero-inflation model | PROJECT.md:139-143 | holds (but see H4) | `distribution.py:135-143` |
| Receptions are negative binomial, not Poisson | PROJECT.md:150 | holds | `receptions.py:72` `nbinom.sf` |
| Dense grid or parametric distribution, not p10/p50/p90 | PROJECT.md:152-154 | holds (minimal) | 9-point grid, linear interpolation (C12) |
| Credentials only in `.secrets/` or env; never logged; missing means unavailable | PROJECT.md:169-178 | **partly false** | Storage and missing-credential behaviour hold (tested absent: clean "unavailable", exit 1, no traceback). The CBS token is logged (E9) |
| Calibration gate: p10–p90 covers about 80% | PROJECT.md:181-183 | false vs state | 74–78%; passed only as "qualified" |
| Leakage: every feature is computable before kickoff | PROJECT.md, STATUS:40 | **false** | A1 |
| Suspicious text is logged and ignored | PROJECT.md:190-191 | **partly false** | Logged, but not ignored downstream (F3) |
| Repo layout includes `src/gridiron/lines/` | PROJECT.md:247 | false | Does not exist |
| Definition of working: ingest-history → features → train → calibrate | PROJECT.md:258 | **false** | Missing `signals` (C9); `calibrate` crashes (B5) |
| Gate is current; report postdates manifest (09-23 / 09-22) | STATUS:16-17 | stale | 10-01 / 09-28; ordering still holds; features rebuilt 10-08 after both |
| 10 walk-forward seasons, 2017-2026 | STATUS:18 | holds | Report |
| Wiring check max \|diff\| = 0.0 | STATUS:19, :228 | holds, but tautological | Reproduced 0.0 on 2,534 rows; see H3 |
| Every leakage check passes | STATUS:20 | **false** | A1, H7 |
| TE receptions below t=2.5 excluded in code | STATUS:22 | **false** | H2 |
| Coverage 74.4 / 75.4 / 77.5 | STATUS:23 | stale | Report shows 74.1 / 75.5 / 77.5 |
| Phase 7 "reshaped, not started" | STATUS:44 | false | Board shipped |
| Warehouse row totals (12 views) | STATUS:93-100 | holds for 2016-25 | All 10 season-scoped totals match; `players` +20; `depth_charts_live` grows; 14 views now |
| P(active) 84,649 rows; features 84,649 | STATUS:115, :159 | holds (≤2025) | — |
| Beneficiary rows 2,855 / 4,507 / 4,007 | STATUS:118 | stale | Now 2,301 / 3,622 / 3,185 (= D-0026's 9,108) |
| 19 boosters plus manifest | STATUS:189 | holds | — |
| MAE gains 11.7 / 14.7 / 16.2%; beats the baseline every season | STATUS:192-199, :234 | **false** | C2 |
| 112 tests | STATUS:221 | stale | 193 passed, 1 skipped |
| Environment versions | STATUS:271-278 | holds | — |
| `src/gridiron/` does not exist | STATUS:286 | false | — |
| "This repo is a scaffold" | README:28 | false | About 50 modules |
| Four skills | README:44 | false | 5 |
| "No accounts … no `.env` credentials anywhere" | README:67-70 | false | D-0051; fantasy adapters |
| Features PK `(season, week, player_id)` enforced | features.md:15 | holds in data | 0 duplicates in 87,183; no code enforcement found |
| `report_status` enum includes null for no report | features.md:208, signals.md:70 | false | C10 |
| `observed_at < kickoff` in the join predicate | signals.md:28-29 | holds in code, vacuous for 2025-26 | A7 |
| role_change direction is up / down / unclear | signals.md:139 | false | promotion / demotion |
| `lines_archive` / `devig` / `ev_board` tables | lines.md:33-111 | false | None exist |
| ECR display-only, never a trained feature | waivers.py:15 | holds | No reference in features, models or signals |
| E4 accepted | spec:126 | false | D-0049 |
| Scope: no stake sizing, bets, sportsbook or financial account | PROJECT.md, README | **holds** | Keyword grep hits only disclaimers. Outbound hosts: nflverse/dynastyprocess GitHub, 7 public RSS feeds, ESPN and CBS fantasy (GET only), localhost Ollama |

---

## 4. Caveat enforcement

| Caveat | Enforced in code? | Where | Tested? |
|---|---|---|---|
| **D-0036**: TE receptions t<2.5 not priced | **No.** The board prices it, and the report and board both claim it is excluded "in code" | Missing in `distribution.py:121-144`; violated at `report/week.py:41, 201`; false claims at `findings.py:171-173`, `week.py:301`, `waivers.py:20` | No |
| **D-0038**: p10–p90 never labelled an 80% interval; naive pooled coverage never quoted | **Partial.** The reports say "against an 80% target", never "80% interval". The CLI summary would print naive pooled "(target 80%)" and currently crashes before it does (B5). Board numbers are hard-coded and drifting | `backtest/report.py:160-172, 325`; `cli.py:311-313`; `week.py:299` | `test_findings` covers the narrative only; no CLI or label test |
| **D-0041**: `wind_is_missing` train/serve skew | **No.** Documented only. Measured as small (A8); a new `is_indoor` null skew (19% at serve) was found | `features/environment.py`, `dataset.py:54` | No |
| **D-0047**: frozen-design holdout mandatory | **No.** Prose only. No harness, and the E4 evaluation code is absent | — | No |
| **D-0049**: E4 disabled | **Yes.** The only call site is gated by `ELIGIBLE_TARGETS=()`; manifest `early_shrink={}`; E4 never touches P(X>t) or the gate | `early_shrink.py:71`, `distribution.py:172`, `train.py:382` | Yes: `test_early_shrink.py::test_nothing_is_eligible_while_e4_is_disabled`, `::test_shrinkage_is_disabled_until_revalidated_on_the_serve_population`, `::test_disabled_shrinkage_leaves_predictions_untouched` (the last doesn't run `Predictor` with params present) |
| **D-0050**: three-test acceptance protocol | **No.** Prose only, and not in the backtest-protocol skill | — | No |

---

## 5. What could not be verified, and why

- **A1's effect on the published gate numbers.** Measuring it needs a signals/features rebuild and a retrain, which
  the brief forbids. The serve-time inflation (+5 rushing, +12 receiving yards) was measured with the production model,
  which was trained on 2016-2026 and so is partly in-sample on those rows.
- **Live behaviour of nflverse, RSS, ESPN, CBS and Ollama.** The network was blocked by design. Ollama is not running
  on this machine (port 11434 is not listening), so whether a real local model would follow the E11 injection is
  untested; the model reply was mocked.
- **The exact count of week-4 rows in the 2026-10-01 gate run (H1).** It is inferred from row arithmetic (≥505); the
  features snapshot from that date was overwritten on 2026-10-08.
- **Whether 2025/2026 `report_status` values are genuinely pre-kickoff Friday-final.** Those seasons carry no
  timestamps (A7).
- **Cold-clone reproducibility of `models/`.** It needs the network. It fails at `features` without `signals` (C9/D2,
  reproduced in the sandbox) and at `calibrate` (B5); the missing pytest is D9. nflverse upstream data is unpinned, so even a fixed chain would not
  reproduce bit-for-bit.
- **The size of the 9-point grid's interpolation error (C12)** was not measured.
- **Postponed or relocated games, and traded players end to end.** Reasoned from code only, with no fixture.
- **The E4 serve-population and holdout numbers in D-0047/D-0049.** The code that produced them is not in the repo.

---

## 6. Suggested next steps (recommendations, in order)

1. **Stop treating the gate as passed.** Mark STATUS Phase 5 as "invalidated pending A1/H1", and put a banner on
   `reports/calibration.html` and `reports/week.html` saying so.
2. **Fix A1** (an outcome-blind beneficiary trigger and a walk-forward uplift), **H1** (score and pool only completed
   games), and **A2** (REG-only usage population). Then rebuild signals and features, retrain, and re-run the gate.
   Fix **B5** first so `make calibrate` completes.
3. **Before re-running the gate, close the guard gaps** so the re-run means something: production-code leakage pins
   with sentinel current-week values, label-flip walk-forward tests (H7), a non-skipping D-0044 guard (A4), and an
   "outcome encoded in zero/nonzero" audit alongside D-0027's nullness audit.
4. **Make the gate validate the served artifact (H3).** Serve calibrators fitted from the gate's own pool, and
   start an append-only forward log of served predictions, which also fixes the M1 track record.
5. **Enforce D-0036 in `predict_over` (H2),** and decide about H4. Either add the not-used term, or extend the
   exclusion to TE receiving at 19.5 and WR receptions at 1.5.
6. **Board honesty fixes:** a per-team injury-report gate (H5); current-season refresh, week inference and
   `fetched_at` stamps (H6); a per-target miss (E2); the "If he plays" label (F5); and dropping flagged news (F3).
7. **Credentials:** quiet the httpx logging or redact URLs (E9), raise on ESPN empty-roster schema drift (E10),
   and un-ignore `.secrets/README.md`.
8. **Hermetic tests (O1):** session-scoped `tmp_path` paths, read-only warehouse connections, and network tests
   behind an opt-in marker.
9. **Docs sweep:** rewrite STATUS (C8, C2), apply the D-0048 and D-0051 edits everywhere (C3, C5), fix the contract
   enums (C10), and add fantasy-scope documentation and tests (C6, C7).
10. **Turn D-0047/D-0050 into a harness (B9),** and run the calibration design through it (B8).
