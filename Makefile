# CLI-only. No server, no proxy, no ports, no root, no container runtime.
.PHONY: setup check ingest signals features train calibrate lines ev report weekly backtest test clean-cache prune-cache prune-cache-yes

SEASONS ?= 2016,2017,2018,2019,2020,2021,2022,2023,2024,2025
SEASON  ?= 2026
WEEK    ?= 3

setup:
	uv sync
	@echo ""
	@echo "Ready. Next:  make ingest SEASON=2025"

check:
	@command -v uv >/dev/null || { echo "MISSING: uv -> https://docs.astral.sh/uv/"; exit 1; }
	@uv run python -c "import nflreadpy, polars, duckdb, scipy, sklearn, statsmodels" \
	  && echo "  core deps      OK" || { echo "  core deps      FAIL -> run 'make setup'"; exit 1; }
	@uv run python -c "import lightgbm" 2>/dev/null \
	  && echo "  lightgbm       OK" \
	  || { echo "  lightgbm       FAIL — needs OpenMP."; \
	       echo "                 macOS fix:  brew install libomp"; \
	       echo "                 (LightGBM wheels on Apple Silicon link against libomp"; \
	       echo "                  and it is not bundled. Nothing else in the stack needs it.)"; \
	       exit 1; }
	@test -d data || echo "  note: data/ will be created on first ingest"

# --- pipeline ---------------------------------------------------------------
ingest:
	uv run gridiron ingest --season $(SEASON)

ingest-history:
	uv run gridiron ingest --seasons $(SEASONS)

# Phase 2 — the availability model. Trains walk-forward over full warehouse history;
# --seasons only controls which seasons' rows get written to data/derived/signals/.
signals:
	uv run gridiron signals --seasons $(SEASONS)

features:
	uv run gridiron features --seasons $(SEASONS)

train:
	uv run gridiron train --seasons $(SEASONS)

# The gate. If this fails, nothing downstream is trustworthy.
calibrate:
	uv run gridiron calibrate --seasons $(SEASONS) --report reports/calibration.html

backtest:
	uv run gridiron backtest --seasons $(SEASONS) --report reports/backtest.html

# --- weekly use -------------------------------------------------------------
# Paste the week's posted lines into data/lines/inbox/ first, then:
lines:
	uv run gridiron lines parse --week-dir data/lines/inbox

ev:
	uv run gridiron ev --season $(SEASON) --report reports/ev_board.html

report:
	uv run gridiron report --season $(SEASON) --week $(WEEK) --out reports/week.html
	@echo "open reports/week.html"

weekly:
	uv run gridiron weekly --season $(SEASON)

test:
	uv run pytest -q

clean-cache:
	@echo "This removes the Parquet cache but NEVER the duckdb file or your line archive."
	rm -rf data/raw/.tmp

# Phase 1 migrated the raw cache to per-season files and deliberately left Phase 0's
# copies in place, so a half-finished migration could not lose data. Once Phase 1 is
# accepted those are ~167MB of dead weight. Dry-run by default.
prune-cache:
	uv run python -m gridiron.prune_cache

prune-cache-yes:
	uv run python -m gridiron.prune_cache --yes
