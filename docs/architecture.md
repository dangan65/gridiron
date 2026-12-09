# Architecture

A local CLI that builds its own NFL player-prop projections as calibrated probability
distributions, publishes them to a static weekly board, and runs itself on a schedule in
CI. The pipeline has no web server, no containers and no paid services — see `PROJECT.md` for
why each of those is a deliberate exclusion rather than an omission. `cloud/` is the
recorded exception (D-0058, D-0059).

Read `STATUS.md` for which parts are built. Everything in the diagram below exists and
runs today; the "not built" list is at the bottom.

## Two layers, and they do not share a model

This repository holds two systems. Confusing them is the easiest mistake to make here,
so it is stated before anything else:

| | `src/gridiron/` — the pipeline | `cloud/` — the CSC478 deployment |
|---|---|---|
| What it produces | Calibrated `P(X > t)` distributions | A point projection per player-week |
| Model | LightGBM quantile grid + negative binomial, three-term composition, post-hoc calibrated | **A last-4-game average** |
| Through the calibration gate? | Yes — 10 seasons walk-forward | **No. Never.** |
| Runs as | A local CLI writing static HTML; scheduled on GitHub Actions | Four containers on Kubernetes (k3d local, FABRIC RKE2) |
| Why it exists | The actual research question | To demonstrate Kubernetes deployment for the course |

The cloud layer is a **deployment exercise with a deliberately simple model**, so the
distributed-systems behaviour is what is being shown, not the statistics. A number served
by `cloud/` is not a calibrated number and must never be presented as one
(`cloud/README.md`, "Known limits"; D-0058, D-0059).

## The pipeline

The composition every probability passes through, implemented once in `models/compose.py`
and shared by training, the gate, and serving:

```
P(X > t) = p_active x [ p_used x P(X > t | used)
                      + (1 - p_used) x P(X > t | active, not used) ]
```


```mermaid
flowchart TB
    subgraph SRC["Data sources — all free, all public"]
        NV["nflverse<br/>(nflreadpy)<br/>pbp, player_stats, injuries,<br/>snap counts, schedules"]
        RSS["7 RSS news feeds<br/>ESPN, CBS, PFT, Rotowire,<br/>Yahoo, PFR, ESPN fantasy"]
        ECR["FantasyPros ECR<br/>expert consensus ranks"]
        ESPN["ESPN fantasy API<br/>(user's own league,<br/>read-only, cookie auth)"]
    end

    subgraph ING["ingest/ — pull and land"]
        NVP["nflverse.py"]
        NWS["news.py<br/>+ suspicious-content log"]
        RNK["rankings.py"]
        WH["warehouse.py<br/>Parquet → DuckDB views"]
    end

    DB[("data/gridiron.duckdb<br/>single-file warehouse")]

    subgraph SIG["signals/ — typed rows, confidence-scored"]
        AV["availability.py<br/>report_status → P(active)"]
        US["usage.py"]
        BEN["beneficiary.py<br/>carries / targets / red-zone,<br/>never collapsed"]
        RC["role_change.py"]
    end

    subgraph FEA["features/ — as-of-kickoff only"]
        OPP["opportunity.py<br/>trailing windows, shares"]
        ENV["environment.py<br/>spread, total, implied total, roof"]
        FAV["availability.py"]
    end

    subgraph MOD["models/ — two stages, one composition"]
        S1["stage1.py<br/>p_active, p_used_given_active"]
        QN["quantile.py<br/>LightGBM 9-point grid<br/>(yards)"]
        RX["receptions.py<br/>negative binomial<br/>(overdispersion 1.245)"]
        CMP["compose.py<br/>the three-term composition<br/>(formula above)"]
        CAL["calibrate.py<br/>isotonic / Platt, per position group"]
    end

    GATE{{"backtest/ — THE GATE<br/>walk-forward 10 seasons<br/>reliability curves, coverage,<br/>leakage checks"}}

    subgraph OUT["report/ + fantasy/"]
        WK["week.py → reports/week.html"]
        PP["player_panel.py<br/>per-player track record, SHAP"]
        FL["forward_log.py<br/>append-only pre-kickoff log"]
        FAN["fantasy/<br/>roster, waivers, start-sit<br/>(read-only)"]
    end

    NV --> NVP --> WH
    RSS --> NWS --> WH
    ECR --> RNK --> WH
    NVP --> DB
    WH --> DB
    DB --> SIG
    SIG --> FEA
    DB --> FEA
    FEA --> MOD
    S1 --> CMP
    QN --> CMP
    RX --> CMP
    CMP --> CAL
    CAL --> GATE
    GATE -->|"PASS → serve"| OUT
    GATE -->|"FAIL → UNPRICED,<br/>slice not served"| OUT
    ESPN --> FAN
    CAL --> OUT
```

### Why it is staged this way

Each split follows from a measured property of the data, not from taste:

| Boundary | The measurement that forces it |
|---|---|
| Availability split out of the yardage model | 22.7% of WR/TE player-weeks are *exactly* 0 receiving yards. That is a point spike, not a tail — collapsing it into a continuous model puts a wrong price on every under. |
| A third "active but not used" term | Without it, an active player with <3 touches gets probability 0 of clearing a low line. 16% of TE weeks go over 1.5 receptions (D-0053). |
| Negative binomial for receptions | Among players with 3+ targets, variance/mean = 1.245. Poisson understates the tails. |
| A 9-point quantile grid, not 3 quantiles | A line can be posted at any threshold. Pricing 45.5 from p10/p50/p90 interpolates exactly where the claim lives. |
| The gate sits *between* the models and the board | If `P(X>t)` is not calibrated, nothing downstream means anything. A slice ruled uncalibrated is not served at all (`distribution.UNPRICED`). |

### The two rules the whole design serves

1. **Leakage is the cardinal sin.** Every feature must be computable before kickoff of
   the game it predicts — *including whether a row exists or is zero* (D-0027, D-0052).
   `tests/test_leakage_invariance.py` poisons a week's post-game tables and asserts the
   features do not move.
2. **The row skeleton comes from the schedule, not from results** (D-0039). Built on
   post-game tables, an upcoming week has no rows at all, and the model silently
   projects near-zero for everyone. This defect is invisible in a backtest.

## Deployment 1 — the pipeline, on scheduled CI

The only non-local component. `.github/workflows/weekly.yml`:

```mermaid
flowchart LR
    CRON["schedule:<br/>cron 0 13 * * 0,3,5<br/>(Wed / Fri / Sun)"] --> JOB
    WD["workflow_dispatch<br/>(manual, write access only)"] --> JOB

    subgraph JOB["ubuntu-latest runner, 60-min timeout"]
        CO["checkout main"] --> ST["checkout board-state<br/>→ restore models + state"]
        ST --> CACHE["actions/cache restore<br/>nflverse raw (~350 MB)"]
        CACHE --> RUN["uv run gridiron weekly<br/>ingest → signals → features → board"]
    end

    SEC[["repository secrets<br/>GRIDIRON_ESPN_ESPN_S2<br/>GRIDIRON_ESPN_SWID<br/>GRIDIRON_ESPN_LEAGUE_ID"]] -.->|"env, build step only"| RUN
    VAR[["repo variables<br/>SEASON, TEAM_ID<br/>(non-sensitive)"]] -.-> RUN

    RUN --> ART["upload-artifact<br/>week.html, 30 days"]
    RUN --> PUSH["commit + push<br/>board-state branch"]
    RUN --> CSAVE["actions/cache save"]
    PUSH --> PERSIST[("board-state:<br/>models/, forward_log,<br/>news + rankings archives,<br/>reports/week.html")]
```

Design decisions worth defending:

- **It never retrains.** It serves the models committed on `board-state`, which the gate
  has already checked. Retraining and the gate stay local (`make build`), so the served
  calibrators are always the ones `make calibrate` verified. A scheduled job that both
  retrains and publishes could ship an uncalibrated model unattended.
- **State lives on a branch, not in object storage.** `forward_log.parquet` is
  append-only and not rebuildable — it is the forward test. A branch gives it versioning
  and history for free, with no bucket, no IAM, and no bill. `main`'s `.gitignore`
  excludes `data/` and `models/` on purpose, so the two never collide.
- **Raw data rides in `actions/cache`, not the branch.** It is re-pullable, so a cache
  miss costs a slower run rather than lost data.
- **Credentials are repository secrets**, reaching only the build step as environment
  variables. No workflow trigger is reachable from a fork (`schedule` and
  `workflow_dispatch` only), so a pull request cannot read them. A missing secret makes
  the league "unavailable" on the board — never a crash, never a silent empty.
- **`concurrency` with `cancel-in-progress: false`**, because two runs appending to the
  forward log concurrently would corrupt it.

## Deployment 2 — the cloud layer, on Kubernetes

Three FastAPI services plus a metrics sidecar, in `cloud/`. One way in, everything else
internal. `cloud/README.md` carries the full lecture-to-artifact mapping and the measured
sizing; this is the shape.

```mermaid
flowchart LR
    USER(["client<br/>X-API-Key header"])

    subgraph NS["namespace gridiron — Pod Security: restricted"]
        PRE["preprocess<br/>1 replica · Guaranteed<br/>validates + fans out"]

        subgraph IPOD["inference pod × 3-6, HPA on app CPU (2 containers)"]
            SIDE["metrics_sidecar<br/>:8080 · forwards /healthz"]
            APP["app<br/>127.0.0.1:8001"]
        end

        STO["storage<br/>1 replica · Guaranteed<br/>SQLite, single writer"]
        PVC[("PVC<br/>local: local-path, Delete<br/>FABRIC: NFS PV, Retain")]
    end

    USER -->|"NodePort 30080"| PRE
    PRE -->|"POST /predict<br/>ClusterIP http://inference:80"| SIDE
    SIDE --> APP
    PRE -->|"POST /projections<br/>GET /projections/:id<br/>ClusterIP http://storage:80"| STO
    STO --> PVC
```

Port vocabulary, deliberately all three: `nodePort 30080` → `port 80` → `targetPort
8080`. Services are addressed by DNS name (`http://inference`), never by IP.

NetworkPolicies are **default deny**, then exactly the arrows above. Three paths are
allowed (preprocess → inference, inference → storage, preprocess → storage). Demo step 10
checks two of the allowed paths and three blocked ones.

### The decisions worth defending on camera

- **QoS is chosen, not inherited.** Single-copy tiers (preprocess, storage) are
  *Guaranteed* so they are last to be evicted; replicated inference is *Burstable*,
  because losing one of three replicas is survivable and burst headroom is worth more.
- **Storage is 1 replica with `Recreate`.** SQLite needs a single writer, so scaling it
  out would corrupt the database rather than speed it up. The honest consequence —
  storage is a single point of failure, and fixing it means a network database, not more
  replicas — is in "Known limits".
- **Requests and limits came from measurement, not guesswork.** `kubectl top` under 300
  requests: preprocess ~45Mi/140m peak, storage ~34Mi/50m, inference app ~40Mi/100m,
  sidecar ~36Mi/15m. Requests sit just above steady state, limits above peak. The numbers
  are in the manifest comments.
- **`externalTrafficPolicy` stays `Cluster`.** With one preprocess replica, `Local` would
  make every other node refuse the traffic.
- **4C defense in depth.** Code: constant-time API-key comparison. Container: non-root,
  read-only root filesystem, drop ALL capabilities. Cluster: Pod Security `restricted`,
  no service-account tokens mounted, NetworkPolicy. The `gridiron-viewer` Role is
  read-only with no access to Secrets and no `exec`, verified with `kubectl auth can-i`.
- **Validate before apply.** `deploy.sh` runs `yamllint`, then `kubectl apply
  --dry-run=server`, then the real apply, then `rollout status` per Deployment.
- **The API-key Secret is never written to a manifest.** `deploy.sh` creates it, and
  `cloud/.api-key` is gitignored.

### What observation changed

Two findings from running it, both worth more than the manifests themselves:

- **The exec probe was the inference app's largest CPU cost.** Idle, each app container
  burned 60-77m, because the kubelet was starting a Python process every 5s (readiness)
  and 10s (liveness). Readiness now comes from the sidecar, whose `/healthz` is forwarded
  to the app and so still covers both containers; liveness moved to 30s with a 5s
  timeout. **Idle CPU fell to 4-16m.**
- **Limits sized from steady state were too small for startup.** A rollout test that had
  passed once (786 requests, 0 failed) failed 46 of 544 when re-run on 2026-11-10.
  Liveness probes were killing new sidecar containers that were still starting: at a
  100m limit the sidecar was throttled in 410 of 1,617 CPU periods and pods took 39 s to
  3 min to become Ready. A `startupProbe`, a 200m limit and 3 s probe timeouts brought
  that to 4-6 s, and four consecutive runs then failed 0 requests. The two restarts
  seen on 2026-11-05 fit the same cause. Details in `cloud/README.md`.

## What is not built

- Posted prop lines, de-vig, expected value — **cancelled** 2026-09-22 (D-0048), not
  pending. This is a projection engine, not a betting tool.
- CBS fantasy adapter exists but CBS's API is deprecated; every failure says so.
- Sleeper: permitted by the rules, no adapter written.
- A retrain from a clean tree. The current manifest records
  `provenance.git_dirty: true`, so the served artifacts are not reproducible from a
  single commit. This is the one open reproducibility defect (`STATUS.md`).

In `cloud/`:

- **preprocess is the throughput ceiling.** Inference autoscales 3-6 (since the
  midpoint); preprocess is one Guaranteed replica and used 447m of its 500m limit at
  53 req/s. It runs on FABRIC RKE2 (deployed for the midpoint) and on local k3d.
- **The cloud services do not use the calibrated model** — a last-4-game average stands
  in. Wiring the real pipeline behind the inference service is the obvious next step and
  is not done.
- **Nothing scrapes the sidecar's metrics.** It emits Prometheus format, but with no
  scraper there is no history, only `kubectl top`'s current state.
- **Backups stay on the same volume.** A CronJob snapshots the database every 15 minutes
  and `restore.sh` restores it (since the midpoint), but the copies share the volume, so
  losing the NFS export loses both.
