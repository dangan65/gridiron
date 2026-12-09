# CLI-only. No server, no proxy, no ports, no root, no container runtime.
.PHONY: setup check ingest ingest-history signals features train calibrate build report weekly test prune-cache prune-cache-yes

SEASONS ?= 2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026
# No SEASON/WEEK defaults: `report` and `weekly` build the next unplayed week of the
# current season unless told otherwise. A hard-coded WEEK ?= 3 used to produce a
# stale board under today's date (AUDIT.md H6). Pass SEASON=/WEEK= to override.
SEASON_ARG = $(if $(SEASON),--season $(SEASON),)
WEEK_ARG   = $(if $(WEEK),--week $(WEEK),)

setup:
	uv sync --locked
	@echo ""
	@echo "Ready. Next:  make build   (cold clone: ingest-history -> signals -> features -> train -> calibrate)"

check:
	@command -v uv >/dev/null || { echo "MISSING: uv -> https://docs.astral.sh/uv/"; exit 1; }
	@uv run python -c "import nflreadpy, polars, duckdb, scipy, sklearn" \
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
# The current season is always re-pulled; add --refresh via the CLI to re-pull history.
ingest:
	uv run gridiron ingest --seasons $(SEASONS) --sources nflverse,news

ingest-history:
	uv run gridiron ingest --seasons $(SEASONS)

# Phase 2 — the availability model. Trains walk-forward over full warehouse history;
# --seasons only controls which seasons' rows get written to data/derived/signals/.
# `features` reads these, so it must run first.
signals:
	uv run gridiron signals --seasons $(SEASONS)

features:
	uv run gridiron features --seasons $(SEASONS)

train:
	uv run gridiron train

# The gate. If this fails, nothing downstream is trustworthy.
calibrate:
	uv run gridiron calibrate --report reports/calibration.html

# Everything, in order, from the cached raw data.
build: ingest-history signals features train calibrate

# --- weekly use -------------------------------------------------------------
report:
	uv run gridiron report $(SEASON_ARG) $(WEEK_ARG)

# Re-pull the current season + news, rebuild signals and features, build the board.
# Run again after the Friday injury report publishes.
weekly:
	uv run gridiron weekly $(SEASON_ARG) $(WEEK_ARG)

test:
	uv run pytest -q

# Phase 1 migrated the raw cache to per-season files and left Phase 0's copies in
# place. Removes a flat file only when every season in it has its own file. Dry-run by
# default. Note: the flat files are the only local snapshot of the Phase-0 pull.
prune-cache:
	uv run python -m gridiron.prune_cache

prune-cache-yes:
	uv run python -m gridiron.prune_cache --yes

# --- cloud deployment (CSC478) -------------------------------------------------
# Separate from the CLI above: three FastAPI services plus a metrics sidecar (four images) on Kubernetes. See cloud/README.md.
.PHONY: cloud-test cloud-lint cloud-images cloud-cluster cloud-deploy cloud-demo cloud-down cloud-csv \
        cloud-reprovision cloud-troubleshoot cloud-fabric-bundle cloud-smoke cloud-restore
# ENV=local (k3d, local-path PVC) or ENV=fabric (RKE2 slice, NFS PV on 192.168.1.1:/opt/data)
ENV ?= local

cloud-test:
	uv run --no-project --python 3.12 --with-requirements cloud/services/requirements.txt \
	  --with pytest==8.4.2 pytest -q -p no:cacheprovider cloud/tests

cloud-csv:
	uv run python cloud/scripts/build_stats_csv.py --seasons 2025,2026

cloud-images:
	cloud/scripts/images.sh

cloud-cluster:
	cloud/scripts/local-cluster.sh

cloud-lint:
	uvx --quiet yamllint==1.37.1 -c cloud/.yamllint.yaml cloud/k8s
	@# Before the first deploy the namespace does not exist, and a server-side dry run of
	@# the objects inside it is rejected. Validate the namespace alone in that case.
	@if kubectl get namespace gridiron >/dev/null 2>&1; then \
	  kubectl apply --dry-run=server -f cloud/k8s/bootstrap/ >/dev/null && echo "bootstrap: server dry-run OK"; \
	else \
	  kubectl apply --dry-run=server -f cloud/k8s/bootstrap/00-namespace.yaml >/dev/null \
	    && echo "namespace: server dry-run OK (quota and RBAC are validated once the namespace exists)"; \
	fi

cloud-deploy:
	cloud/scripts/deploy.sh $(ENV)

# Cross-build the images for linux/amd64 and pack them with the manifests into cloud/dist/.
cloud-fabric-bundle:
	cloud/scripts/fabric-bundle.sh

cloud-reprovision:
	cloud/scripts/reprovision.sh $(ENV)

cloud-troubleshoot:
	cloud/scripts/troubleshoot.sh $(or $(SVC),inference)

cloud-demo:
	cloud/scripts/demo.sh

cloud-smoke:
	cloud/scripts/smoke.sh

cloud-restore:
	cloud/scripts/restore.sh $(BACKUP)

cloud-down:
	cloud/scripts/local-cluster.sh delete
