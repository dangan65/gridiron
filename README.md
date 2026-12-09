# Gridiron

> **CSC 478 final submission.** The final technical report is
> [`Final_Report.pdf`](Final_Report.pdf) (source: `docs/final-report/`). The Kubernetes
> deployment it describes is in [`cloud/`](cloud/README.md): three services and a metrics
> sidecar on FABRIC RKE2 (or local k3d), with autoscaling, self-healing, zero-downtime
> updates and persistent storage. Midpoint video: https://youtu.be/HAD99T5H8eY

A local CLI tool that builds its own weekly NFL player projections as **probability
distributions** — calibrated `P(X > t)` at any threshold — and publishes them on a static
weekly board, with read-only views of your own fantasy league.

Targets: **rushing yards, receiving yards, receptions.**

There are no posted lines and no expected value anywhere: that scope was cancelled on
2026-09-22 (D-0048).

## The honest framing

| Question | How it's testable |
|---|---|
| Is the projection calibrated? | Walk-forward over 10 seasons of free nflverse data (`make calibrate`) |
| Does it hold up going forward? | The board logs what the served model said before each kickoff (`data/derived/forward_log.parquet`) and grades it as games finish |

The calibration gate was re-run after the 2026-10-14 audit; its current verdict and
measured coverage are in `reports/calibration.html` and `STATUS.md`. A p10-p90 band
covers 73.6-78.4% of outcomes (rushing 73.6% [72.6, 74.5], receiving 76.0% [75.2, 76.7], receptions 78.4% [77.5, 79.2]; 95% CI) against an 80% target, so it is never presented as an 80%
interval. TE receptions below 2.5 is not served (D-0036).

## Setup

Prerequisite: [`uv`](https://docs.astral.sh/uv/). On Apple Silicon, `brew install libomp`
as below.

```bash
brew install libomp     # LightGBM on Apple Silicon needs OpenMP and doesn't bundle it
make setup              # uv sync --locked (installs the test tools too)
make check              # verifies deps actually import
```

From a cold clone: `make build` (ingest-history → signals → features → train → calibrate).
It needs network access for the nflverse pull. Trained models are not committed, so
`make weekly` only works after `make build`. `reports/calibration.html` and
`reports/week.html` are committed and can be opened without building.

## Every week

```bash
make weekly
```

Re-pulls the current season and the news feeds, rebuilds signals and features, and
writes `reports/week.html` for the next unplayed week. **Run it again after the Friday
injury report publishes** — designations move the numbers more than anything, and the
board says which teams' reports are still missing. The board also shows when each input
was last refreshed and warns if the week has already been played.

## What's in here

| Path | What it is |
|---|---|
| `docs/architecture.md` | **Start here** — component diagram, why it is staged this way, how it deploys |
| `PROJECT.md` | Project contract — stack, verified data facts, hard rules |
| `STATUS.md` | Where the build is |
| `DECISIONS.md` | Every ruling, newest at the bottom |
| `AUDIT.md` | The 2026-10-14 audit and what was changed in response |
| `PLAN.md` | The original phased build plan (Phases 6-7 cancelled) |
| `cloud/` | **CSC478 Kubernetes layer** (D-0058/59) — three FastAPI services plus a metrics sidecar (four images), manifests, scripts. Serves a baseline model, *not* the calibrated pipeline |
| `.github/workflows/weekly.yml` | Scheduled board on GitHub Actions |
| `Makefile` | CLI entry points — no server, no ports, no root |
| `LICENSE` | MIT |

## Data, cost, and accounts

Every dependency is free and open source. Every data source is free and public:

| Need | Source |
|---|---|
| Player production, snaps, injuries, rosters, play-by-play, schedules + game lines | nflverse (`nflreadpy`) |
| Injury / role news text | Public RSS feeds |
| Expert consensus rankings (display only) | nflverse / FantasyPros via `nflreadpy` |
| Your own fantasy roster (optional) | ESPN or CBS, with **your own login** in `.secrets/` (D-0051) |

No paid vendors, no quota'd tiers, no hosted services. Two recorded exceptions: GitHub
Actions runs the scheduled board (D-0057), and the `cloud/` course layer uses ghcr.io
image tags (D-0058); `cloud/scripts/images.sh` builds locally and pushes only when given
the explicit `push` argument. Fantasy credentials are yours,
never committed, never logged; see `.secrets/README.md`. Fuzzy text parsing may use a
local model through Ollama; the pipeline works without it.

## Scope

Research and analysis. It produces projections and calibrated probabilities. It does not
compare against posted lines, size stakes, place bets, connect to a sportsbook, or touch
any financial account.
