#!/usr/bin/env bash
# The Deliverable 1 test plan (section 2.6), run against the live cluster.
#   ./demo.sh            run every step
#   ./demo.sh 4          run one step (1-7)
#   PAUSE=1 ./demo.sh    wait for Enter between steps (for recording)
#
# The API key is read from cloud/.api-key and never printed: commands show it as $KEY.
set -uo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
URL="${GRIDIRON_URL:-http://localhost:30080}"
KEY="$(tr -d '\n' < "$CLOUD/.api-key")"
NS=gridiron
CHASE=00-0036900        # Ja'Marr Chase
BROWN=00-0038597        # Chase Brown

bold() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
show() { printf '\033[2m$ %s\033[0m\n' "$*"; }
pause() { [[ -n "${PAUSE:-}" ]] && read -rp "  (Enter to continue) " _; true; }
api() {  # api METHOD PATH [JSON]  -> prints body + status, hides the key
  local method=$1 path=$2 data=${3:-} resp
  show "curl -X $method $URL$path -H 'X-API-Key: \$KEY' ${data:+-d '$data'}"
  if [[ -n "$data" ]]; then
    resp=$(curl -s -w '\n%{http_code}' -X "$method" "$URL$path" -H "X-API-Key: $KEY" -H 'Content-Type: application/json' -d "$data")
  else
    resp=$(curl -s -w '\n%{http_code}' -X "$method" "$URL$path" -H "X-API-Key: $KEY")
  fi
  echo "${resp%$'\n'*}" | python3 -m json.tool | sed 's/^/  /'
  echo "  HTTP ${resp##*$'\n'}"
}
# POST /projections and print only the status code. Extra args go to curl.
post_code() { curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/projections" -H 'Content-Type: application/json' "$@"; }

step1() {
  bold "1. Happy path: valid player, week, and key -> 201 + projection"
  api POST /projections "{\"player_id\": \"$CHASE\", \"week\": 8}"
}

step2() {
  bold "2. Invalid input: unknown player -> 404, bad week -> 422"
  local c
  show "curl -X POST $URL/projections -H 'X-API-Key: \$KEY' -d '{\"player_id\": \"00-9999999\", \"week\": 8}'"
  c=$(post_code -H "X-API-Key: $KEY" -d '{"player_id": "00-9999999", "week": 8}'); echo "  HTTP $c"
  show "curl -X POST $URL/projections -H 'X-API-Key: \$KEY' -d '{\"player_id\": \"$CHASE\", \"week\": 25}'"
  c=$(post_code -H "X-API-Key: $KEY" -d "{\"player_id\": \"$CHASE\", \"week\": 25}"); echo "  HTTP $c"
}

step3() {
  bold "3. Bad key: missing or wrong X-API-Key -> 401"
  local c
  show "curl -X POST $URL/projections -d '{\"player_id\": \"$CHASE\", \"week\": 8}'   (no key)"
  c=$(post_code -d "{\"player_id\": \"$CHASE\", \"week\": 8}"); echo "  HTTP $c"
  show "curl -X POST $URL/projections -H 'X-API-Key: wrong-key' -d '{\"player_id\": \"$CHASE\", \"week\": 8}'"
  c=$(post_code -H 'X-API-Key: wrong-key' -d "{\"player_id\": \"$CHASE\", \"week\": 8}"); echo "  HTTP $c"
}

step4() {
  bold "4. Look it up later: GET by id, and list the week"
  api GET /projections/1
  api POST /projections "{\"player_id\": \"$BROWN\", \"week\": 8}" >/dev/null
  show "curl $URL/projections?week=8 -H 'X-API-Key: \$KEY'   (summary)"
  curl -s "$URL/projections?week=8" -H "X-API-Key: $KEY" | python3 "$CLOUD/scripts/fmt.py" week
}

step5() {
  bold "5. Many requests: 50 in a row, spread across the inference replicas"
  show "for i in \$(seq 50); do curl -X POST $URL/projections ...; done"
  for _ in $(seq 50); do
    curl -s -X POST "$URL/projections" -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
      -d "{\"player_id\": \"$CHASE\", \"week\": 9}" -w '\n'
  done | python3 "$CLOUD/scripts/fmt.py" spread
  bold "   ...and each pod's metrics sidecar counted its share"
  for pod in $(kubectl -n $NS get pods -l app.kubernetes.io/name=inference -o name); do
    show "kubectl -n $NS exec ${pod#pod/} -c metrics-sidecar -- python -c '...GET /metrics...'"
    kubectl -n $NS exec "${pod#pod/}" -c metrics-sidecar -- python -c \
      "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8080/metrics').read().decode())" \
      | grep -E 'path="/predict"|latency_seconds_(sum|count)' | sed 's/^/    /'
  done
}

step6() {
  bold "6. Self-healing: delete an inference pod, Kubernetes recreates it"
  local victim
  victim=$(kubectl -n $NS get pods -l app.kubernetes.io/name=inference -o jsonpath='{.items[0].metadata.name}')
  show "kubectl -n $NS get pods -l app.kubernetes.io/name=inference"
  kubectl -n $NS get pods -l app.kubernetes.io/name=inference
  show "kubectl -n $NS delete pod $victim --wait=false"
  kubectl -n $NS delete pod "$victim" --wait=false
  local c
  c=$(post_code -H "X-API-Key: $KEY" -d "{\"player_id\": \"$CHASE\", \"week\": 10}")
  echo "  requests keep working while it is replaced: HTTP $c"
  sleep 1
  kubectl -n $NS get pods -l app.kubernetes.io/name=inference
  show "kubectl -n $NS rollout status deployment/inference"
  kubectl -n $NS rollout status deployment/inference --timeout=120s
  kubectl -n $NS get pods -l app.kubernetes.io/name=inference
}

step7() {
  bold "7. Persistence: delete the storage pod, saved projections are still there"
  show "curl $URL/projections/1   (before)"
  local before after
  before=$(curl -s "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  $before"
  show "kubectl -n $NS delete pod -l app.kubernetes.io/name=storage"
  kubectl -n $NS delete pod -l app.kubernetes.io/name=storage
  kubectl -n $NS rollout status deployment/storage --timeout=120s
  kubectl -n $NS wait --for=condition=Ready pod -l app.kubernetes.io/name=storage --timeout=60s >/dev/null
  kubectl -n $NS get pods -l app.kubernetes.io/name=storage
  show "curl $URL/projections/1   (after, served by a brand-new pod)"
  after=$(curl -s "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  $after"
  [[ "$before" == "$after" ]] && echo "  SAME RECORD: the data lived on the PersistentVolume, not in the pod." \
                              || echo "  MISMATCH: persistence check failed"
}

if [[ -n "${1:-}" ]]; then "step$1"; exit; fi
for i in 1 2 3 4 5 6 7; do "step$i"; pause; done
