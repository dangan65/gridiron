# Gridiron

A local CLI tool that builds its own weekly NFL player projections as **probability
distributions**, prices them against posted prop lines, and ranks the result by
**expected value**.

Targets, in build order: **rushing yards, receiving yards, receptions.**

## The honest framing

Two questions, deliberately kept apart:

| Question | How it's testable |
|---|---|
| Is my projection calibrated? | Walk-forward over 10 seasons of free nflverse data |
| Does it beat the posted line? | **Forward test only** — no free prop-price history exists |

The first is the prerequisite and where nearly all the work lives. Calibration is what
turns a projection into a line: if the model says `P(over 45.5) = 0.58` and that holds
up across every time it says it, you can price any posted number — and you can verify
that without ever seeing a sportsbook.

The second can't be backtested. So it gets forward-tested, and the line archive built
from week one *is* the future validation set.

## Running the build

This repo is a scaffold. The code gets written by an AI coding assistant, orchestrated by the orchestrator.

```bash
cd gridiron
assistant
```

Then work one phase at a time from `KICKOFF.md`, reviewing between them.

## What's in here

| Path | What it is |
|---|---|
| `PROJECT.md` | Project contract — stack, verified data facts, hard rules |
| `PLAN.md` | The eight-phase build plan |
| `agents/` | Five agent definitions |
| `skills/` | Four skills carrying the domain knowledge |
| `Makefile` | CLI entry points — no server, no ports, no root |
| `attic/` | Retired dashboard + local-domain surface, recoverable |

## Skills

- `projection-methodology` — the factor hierarchy, plus how to emit a distribution
- `injury-signal-parsing` — availability, beneficiaries, and what the archive really has
- `nflverse-ingest` — pulling data reliably, with verified coverage spans
- `backtest-protocol` — walk-forward, calibration as the gate, statistical discipline

## Setup

```bash
brew install libomp     # LightGBM on Apple Silicon needs OpenMP and doesn't bundle it
make setup
make check              # verifies deps actually import before you waste a phase
```

Then `make ingest-history`, `make features`, `make train`, `make calibrate`.

No server. No proxy. No local domain. No containers. No root.

## Cost: zero, and no accounts

Every dependency is free and open source. Every data source is keyless — no signups, no
API keys, no quota'd free tiers, no `.env` credentials anywhere.

| Need | Source |
|---|---|
| Player production, snaps, routes, depth charts, injuries, play-by-play | nflverse (`nflreadpy`) |
| Game lines + prices (spread, total, moneyline, odds) | nflverse `load_schedules()` — 0.0% null 2016–2025 |
| Historical weather | nflverse play-by-play (wind, temp, roof) |
| Injury / availability text | Public RSS feeds |
| **Posted prop lines** | **Entered by hand** — no free source exists, current or historical |

Fuzzy text parsing, where needed at all, runs on a local model through Ollama. The
pipeline makes no outbound LLM calls and keeps working without Ollama installed.

## Posted lines

There's no free source for prop lines, and scraping a sportsbook is the most brittle leg
available — they're far better defended than ESPN, whose public endpoint already returns
403. So: you copy the props table from wherever you already read odds into
`data/lines/inbox/`, and `make lines` parses it, stamps it with book and timestamp, and
appends it to an immutable archive.

Sixty seconds a week, nothing to break. And every week recorded is a week of real
validation data next season — you can't buy the past, but you can record the present.

## What the numbers have to clear

Break-even against a typical retail two-way market at −110/−110 is **52.4%**.
Demonstrating a true 55% win rate takes roughly **1,040 settled bets**; 54% takes
~1,760. Every game of three full seasons is ~816.

So every rate reported by this project carries a confidence interval, the pooled number
is the number, and sub-slices are labelled as hypotheses. A bare hit rate is not a
result.

## Scope

Research and analysis. It produces projections, prices, and ranked edges. It does not
size stakes, place bets, connect to a sportsbook, or touch any financial account, and
nothing in the build plan should add that.
