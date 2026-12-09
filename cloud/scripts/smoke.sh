#!/usr/bin/env bash
# Post-deploy smoke test: is a freshly built cluster actually serving? Exits non-zero on
# any FAIL, so a rebuild can stop on it. WARN lines don't fail (they settle in a minute).
#   ./smoke.sh                                         local k3d
#   GRIDIRON_URL=http://192.168.1.1:30080 ./smoke.sh   FABRIC (run on node1)
set -uo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
URL="${GRIDIRON_URL:-http://localhost:30080}"
NS=gridiron
fails=0
pass() { printf '  PASS  %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; fails=$((fails + 1)); }
check() { if eval "$2"; then pass "$1"; else fail "$1"; fi; }

echo "smoke test against $URL"
total=$(kubectl get nodes --no-headers 2>/dev/null | wc -l | tr -d ' ')
ready=$(kubectl get nodes --no-headers 2>/dev/null | grep -c ' Ready ')
check "nodes Ready: $ready of $total" '[[ "$total" -gt 0 && "$ready" == "$total" ]]'

for d in preprocess storage inference; do
  want=$(kubectl -n $NS get deploy "$d" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  got=$(kubectl -n $NS get deploy "$d" -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
  check "deployment/$d: ${got:-0}/${want:-?} Ready" '[[ -n "$want" && "${got:-0}" == "$want" ]]'
done

pvc=$(kubectl -n $NS get pvc storage-data -o jsonpath='{.status.phase}' 2>/dev/null)
check "pvc/storage-data: ${pvc:-missing}" '[[ "$pvc" == Bound ]]'

if kubectl -n $NS get hpa inference >/dev/null 2>&1; then
  cpu=$(kubectl -n $NS get hpa inference -o jsonpath='{.status.currentMetrics[0].containerResource.current.averageUtilization}')
  if [[ -n "$cpu" ]]; then pass "hpa/inference reading CPU: ${cpu}% of request"
  else warn "hpa/inference has no CPU reading yet (metrics-server needs ~1 min after a deploy)"; fi
else
  fail "hpa/inference missing"
fi

sched=$(kubectl -n $NS get cronjob storage-backup -o jsonpath='{.spec.schedule} suspend={.spec.suspend}' 2>/dev/null)
check "cronjob/storage-backup: ${sched:-missing}" '[[ "$sched" == *"*/15"* && "$sched" != *"suspend=true"* ]]'

if [[ -s "$CLOUD/.api-key" ]]; then
  KEY="$(tr -d '\n' < "$CLOUD/.api-key")"
  resp=$(curl -s -m 10 -w '\n%{http_code}' -X POST "$URL/projections" -H "X-API-Key: $KEY" \
    -H 'Content-Type: application/json' -d '{"player_id": "00-0036900", "week": 8}')
  code=${resp##*$'\n'}
  id=$(printf '%s' "${resp%$'\n'*}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])' 2>/dev/null)
  check "POST /projections: HTTP $code" '[[ "$code" == 201 && -n "$id" ]]'
  code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$URL/projections/${id:-0}" -H "X-API-Key: $KEY")
  check "GET /projections/${id:-?}: HTTP $code (read back from storage)" '[[ "$code" == 200 ]]'
  code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$URL/projections/${id:-0}")
  check "GET without the key: HTTP $code" '[[ "$code" == 401 ]]'
else
  fail "cloud/.api-key missing: run scripts/deploy.sh first"
fi

if (( fails == 0 )); then echo "SMOKE: PASS"; else echo "SMOKE: FAIL ($fails)"; exit 1; fi
