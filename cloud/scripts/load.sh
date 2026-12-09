#!/usr/bin/env bash
# Sustained load against the NodePort, for the autoscaling test (lesson 10).
#   ./load.sh                      8 workers for 120 s
#   WORKERS=16 SECONDS_=180 ./load.sh
#   ./load.sh > /dev/null &        run in the background; touch $STOP to end early
#
# Each worker sends POST /projections back to back (Ja'Marr Chase, week 12, so the load
# never mixes with the weeks the demo reads). Only bash and curl: it runs on a FABRIC
# node as-is. At the end it prints the request count, the rate, and every status code.
set -uo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
URL="${GRIDIRON_URL:-http://localhost:30080}"
WORKERS="${WORKERS:-8}"
DURATION="${SECONDS_:-120}"
WEEK="${WEEK:-12}"
STOP="${STOP:-/tmp/gridiron-load.stop}"
[[ -s "$CLOUD/.api-key" ]] || { echo "cloud/.api-key is missing. Run scripts/deploy.sh first."; exit 1; }
KEY="$(tr -d '\n' < "$CLOUD/.api-key")"
OUT="$(mktemp -d)"
rm -f "$STOP"

worker() {  # worker N: loop until the deadline or the stop file, one status code per line
  local end=$(( $(date +%s) + DURATION ))
  while (( $(date +%s) < end )) && [[ ! -f "$STOP" ]]; do
    curl -s -o /dev/null -w '%{http_code}\n' --max-time 10 -X POST "$URL/projections" \
      -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
      -d "{\"player_id\": \"00-0036900\", \"week\": $WEEK}" >> "$OUT/$1"
  done
}

echo "load: $WORKERS workers for up to ${DURATION}s against $URL (stop early: touch $STOP)"
start=$(date +%s)
for i in $(seq "$WORKERS"); do worker "$i" & done
wait
elapsed=$(( $(date +%s) - start )); (( elapsed > 0 )) || elapsed=1
total=$(cat "$OUT"/* | wc -l | tr -d ' ')
ok=$(cat "$OUT"/* | grep -c '^201$')
echo "load: $total requests in ${elapsed}s ($(( total / elapsed ))/s), $ok x HTTP 201, $(( total - ok )) failed"
cat "$OUT"/* | sort | uniq -c | sed 's/^/  /'
rm -rf "$OUT" "$STOP"
