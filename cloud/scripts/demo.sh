#!/usr/bin/env bash
# The Deliverable 1 test plan (section 2.6, steps 1-7) plus the lecture topics it now
# implements (steps 8-12), run against the live cluster. Steps 11 (autoscaling) and 12
# (backup and restore) were added after the midpoint.
#   ./demo.sh            run every step
#   ./demo.sh 4          run one step (1-12)
#   PAUSE=1 ./demo.sh    wait for Enter between steps (for recording)
#
# The API key is read from cloud/.api-key and never printed: commands show it as $KEY.
set -uo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
URL="${GRIDIRON_URL:-http://localhost:30080}"
NS=gridiron
# Without the key every step would print 401s and the run would still exit 0.
[[ -s "$CLOUD/.api-key" ]] || { echo "cloud/.api-key is missing. Run scripts/deploy.sh first: it creates the key, or restores it from the cluster's Secret."; exit 1; }
KEY="$(tr -d '\n' < "$CLOUD/.api-key")"
code="$(curl -s -o /dev/null -w '%{http_code}' "$URL/projections?week=8" -H "X-API-Key: $KEY")"
[[ "$code" == 200 ]] || { echo "preflight: GET $URL/projections?week=8 returned HTTP $code, expected 200. Is the app deployed, and does cloud/.api-key match the cluster's Secret?"; exit 1; }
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
# First pod of a tier that is not being deleted. After a rollout or a pod delete the old
# pod stays listed as Terminating for up to a minute, and exec into it fails.
pod_of() {
  kubectl -n $NS get pod -l app.kubernetes.io/name="$1" \
    -o go-template='{{range .items}}{{if not .metadata.deletionTimestamp}}{{.metadata.name}}{{"\n"}}{{end}}{{end}}' | head -n 1
}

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
  victim=$(pod_of inference)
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

# A replaced storage pod is Ready a few seconds before the Service and NetworkPolicy
# route to it. Wait until the API answers, so the before/after check is not a race.
wait_storage() {
  local c i
  for i in $(seq 30); do
    c=$(curl -s -o /dev/null -w '%{http_code}' "$URL/projections/1" -H "X-API-Key: $KEY")
    [[ "$c" == 200 || "$c" == 404 ]] && return 0
    (( i == 1 )) && echo "  (waiting for the Service to route to the new storage pod)"
    sleep 1
  done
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
  wait_storage
  show "curl $URL/projections/1   (after, served by a brand-new pod)"
  after=$(curl -s "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  $after"
  [[ "$before" == *'"id"'* && "$before" == "$after" ]] && echo "  SAME RECORD: the data lived on the PersistentVolume, not in the pod." \
                              || echo "  MISMATCH: persistence check failed"
}

# Runs a one-line Python HTTP check from inside a container (the images have no curl).
probe() {  # probe POD CONTAINER URL
  kubectl -n $NS exec "$1" -c "$2" -- python -c "
import sys, urllib.request
try:
    r = urllib.request.urlopen(sys.argv[1], timeout=3); print('ALLOWED', r.status)
except Exception as e:
    print('BLOCKED', type(e).__name__)" "$3"
}

step8() {
  bold "8. Resource observation -> control (lessons 09-10)"
  wait_metrics
  show "kubectl -n $NS top pods --containers        # current usage, from Metrics Server"
  kubectl -n $NS top pods --containers
  show "kubectl -n $NS get pods -o custom-columns=POD:..,QOS:.status.qosClass,NODE:.spec.nodeName"
  kubectl -n $NS get pods --field-selector=status.phase=Running -o custom-columns='POD:.metadata.name,QOS:.status.qosClass,NODE:.spec.nodeName'
  echo "  Guaranteed (requests == limits) for the single-copy tiers, Burstable for replicated inference."
  show "kubectl -n $NS describe resourcequota gridiron-quota   # admission: what the namespace may reserve"
  kubectl -n $NS describe resourcequota gridiron-quota | sed -n '/Resource/,$p'
}

step9() {
  bold "9. Zero-downtime rolling update: traffic keeps flowing while every inference pod is replaced"
  local log; log=$(mktemp)
  ( while [[ ! -f "$log.stop" ]]; do
      post_code -H "X-API-Key: $KEY" -d "{\"player_id\": \"$CHASE\", \"week\": 11}" >> "$log"; echo >> "$log"
    done ) &
  local loop=$!
  show "kubectl -n $NS rollout restart deployment/inference    # while requests run in the background"
  kubectl -n $NS rollout restart deployment/inference
  kubectl -n $NS rollout status deployment/inference --timeout=180s
  touch "$log.stop"; wait "$loop" 2>/dev/null
  python3 "$CLOUD/scripts/fmt.py" codes < "$log"
  rm -f "$log" "$log.stop"
  show "kubectl -n $NS rollout history deployment/inference"
  kubectl -n $NS rollout history deployment/inference
  echo "  Roll back with: kubectl -n $NS rollout undo deployment/inference"
}

step10() {
  bold "10a. Pod Security Standards: the namespace enforces 'restricted'"
  show "kubectl -n $NS run pss-test --image=busybox:1.36 --restart=Never --dry-run=server -- sleep 1"
  kubectl -n $NS run pss-test --image=busybox:1.36 --restart=Never --dry-run=server -- sleep 1 2>&1 \
    | fold -s -w 110 | sed 's/^/  /' | head -6

  bold "10b. RBAC: workloads have no API access; the viewer role is read-only and can't see Secrets"
  local q
  for q in "list pods --as system:serviceaccount:gridiron:inference" \
           "get secrets --as system:serviceaccount:gridiron:preprocess" \
           "list pods --as gridiron-viewer" \
           "get pods/log --as gridiron-viewer" \
           "get secrets --as gridiron-viewer" \
           "delete pods --as gridiron-viewer" \
           "create pods/exec --as gridiron-viewer"; do
    # shellcheck disable=SC2086
    printf '  %-72s %s\n' "kubectl auth can-i $q" "$(kubectl auth can-i $q -n $NS 2>/dev/null)"
  done
  show "kubectl -n $NS exec <inference-pod> -c app -- ls /var/run/secrets/kubernetes.io/serviceaccount"
  kubectl -n $NS exec "$(pod_of inference)" -c app -- ls /var/run/secrets/kubernetes.io/serviceaccount 2>&1 \
    | sed 's/^/  /' | head -2
  echo "  (no token mounted: automountServiceAccountToken: false)"

  bold "10c. NetworkPolicy: only the arrows in the architecture diagram are open"
  local pre inf sto
  pre=$(pod_of preprocess) inf=$(pod_of inference) sto=$(pod_of storage)
  printf '  %-44s %s\n' "preprocess -> inference   (designed path)" "$(probe "$pre" app http://inference/healthz)"
  printf '  %-44s %s\n' "inference  -> storage     (designed path)" "$(probe "$inf" app http://storage/healthz)"
  printf '  %-44s %s\n' "storage    -> inference   (not in design)" "$(probe "$sto" app http://inference/healthz)"
  printf '  %-44s %s\n' "inference  -> preprocess  (not in design)" "$(probe "$inf" app http://preprocess/healthz)"
  printf '  %-44s %s\n' "inference  -> internet    (not in design)" "$(probe "$inf" app http://1.1.1.1/)"
}

# Metrics Server needs 30-60 s to report a pod that was just replaced. Wait for it so
# kubectl top and the HPA show numbers instead of gaps or <unknown>.
wait_metrics() { # wait_metrics [label-selector]; returns 10 if it had to wait
  local sel=${1:-} want have i
  for i in $(seq 40); do
    want=$(kubectl -n $NS get pods ${sel:+-l $sel} -o go-template='{{range .items}}{{if and (eq .status.phase "Running") (not .metadata.deletionTimestamp)}}{{.metadata.name}}{{"\n"}}{{end}}{{end}}' 2>/dev/null | sort)
    have=$(kubectl -n $NS top pods ${sel:+-l $sel} --no-headers 2>/dev/null | awk '{print $1}' | sort)
    if [[ -n "$want" && -z "$(comm -23 <(echo "$want") <(echo "$have"))" ]]; then
      (( i == 1 )) && return 0 || return 10
    fi
    (( i == 1 )) && echo "  (waiting for Metrics Server to report the pods that were just replaced)"
    sleep 3
  done
  return 10
}
hpa_cpu() { kubectl -n $NS get hpa inference -o jsonpath='{.status.currentMetrics[0].containerResource.current.averageUtilization}' 2>/dev/null; }

hpa_line() {  # one status line: elapsed, CPU vs target, replicas the HPA wants, Pods Ready
  local t=$1 cpu want ready
  cpu=$(kubectl -n $NS get hpa inference -o jsonpath='{.status.currentMetrics[0].containerResource.current.averageUtilization}' 2>/dev/null)
  want=$(kubectl -n $NS get hpa inference -o jsonpath='{.status.desiredReplicas}' 2>/dev/null)
  ready=$(kubectl -n $NS get deploy inference -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
  printf '  t=%4ss   app CPU %4s%% of request (target 80%%)   HPA wants %s   Ready %s\n' \
    "$t" "${cpu:-?}" "${want:-?}" "${ready:-?}"
}

step11() {
  bold "11. Autoscaling: load goes in, inference scales out; load stops, it scales back in"
  wait_metrics app.kubernetes.io/name=inference
  if (( $? == 10 )); then sleep 20; fi  # one more HPA sync (every 15 s) so it reads the new pods
  for _ in $(seq 20); do [[ -n "$(hpa_cpu)" ]] && break; sleep 3; done
  local load_s=${LOAD_S:-90} log t=0 start
  show "kubectl -n $NS get hpa inference"
  kubectl -n $NS get hpa inference
  log=$(mktemp)
  show "WORKERS=${WORKERS:-8} SECONDS_=$load_s scripts/load.sh &     # sustained POSTs in the background"
  WORKERS=${WORKERS:-8} SECONDS_=$load_s "$CLOUD/scripts/load.sh" > "$log" 2>&1 &
  local loop=$!
  start=$(date +%s)
  while kill -0 "$loop" 2>/dev/null; do
    hpa_line "$t"; sleep 10; t=$(( $(date +%s) - start ))
  done
  wait "$loop" 2>/dev/null
  sed 's/^/  /' "$log"; rm -f "$log"
  show "kubectl -n $NS get pods -l app.kubernetes.io/name=inference -o wide"
  kubectl -n $NS get pods -l app.kubernetes.io/name=inference \
    -o custom-columns='POD:.metadata.name,READY:.status.containerStatuses[*].ready,NODE:.spec.nodeName,AGE:.metadata.creationTimestamp'
  [[ "${SCALE_IN:-1}" == 1 ]] || return 0
  bold "   ...load stopped: the HPA waits 60 s (stabilization window), then removes 1 Pod per 30 s"
  start=$(date +%s); t=0
  while (( t < ${SCALE_IN_TIMEOUT:-300} )); do
    hpa_line "$t"
    [[ "$(kubectl -n $NS get deploy inference -o jsonpath='{.spec.replicas}')" == 3 ]] && break
    sleep 15; t=$(( $(date +%s) - start ))
  done
  show "kubectl -n $NS describe hpa inference   (events)"
  kubectl -n $NS describe hpa inference | sed -n '/^Events:/,$p' | grep -vE '^[[:space:]]+Warning' | tail -8
}

week8_count() { curl -s "$URL/projections?week=8" -H "X-API-Key: $KEY" | python3 -c 'import json,sys; print(json.load(sys.stdin)["count"])' 2>/dev/null || echo "?"; }

step12() {
  bold "12. Backups: a CronJob snapshots the database; a restore undoes a disaster"
  local job before after code
  show "kubectl -n $NS get cronjob storage-backup"
  kubectl -n $NS get cronjob storage-backup
  job="backup-now-$(date +%s)"
  show "kubectl -n $NS create job $job --from=cronjob/storage-backup    # don't wait 15 min"
  kubectl -n $NS create job "$job" --from=cronjob/storage-backup >/dev/null
  kubectl -n $NS wait --for=condition=complete "job/$job" --timeout=120s >/dev/null
  kubectl -n $NS logs "job/$job" | sed 's/^/  /'
  before=$(curl -s "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  week 8 has $(week8_count) projections; projection 1 is saved"

  bold "   ...disaster: every saved projection is deleted"
  show "kubectl -n $NS exec deploy/storage -- python -c '...DELETE FROM projections...'"
  kubectl -n $NS exec deploy/storage -c app -- python -c "import os, sqlite3
c = sqlite3.connect(os.environ['DB_PATH']); n = c.execute('DELETE FROM projections').rowcount; c.commit()
print(f'  deleted {n} rows')"
  code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  projection 1 now: HTTP $code; week 8 has $(week8_count) projections"

  bold "   ...restore the newest backup"
  show "scripts/restore.sh"
  "$CLOUD/scripts/restore.sh" 2>&1 | grep -v -E '^Waiting|^deployment.apps' | sed 's/^/  /'
  wait_storage
  after=$(curl -s "$URL/projections/1" -H "X-API-Key: $KEY")
  echo "  week 8 has $(week8_count) projections again"
  [[ "$before" == *'"id"'* && "$before" == "$after" ]] && echo "  SAME RECORD: projection 1 is back, byte for byte." \
                                || echo "  MISMATCH: restore check failed"
  kubectl -n $NS delete job "$job" --wait=false >/dev/null
}

if [[ -n "${1:-}" ]]; then "step$1"; exit; fi
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do "step$i"; pause; done
