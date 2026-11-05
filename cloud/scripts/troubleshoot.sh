#!/usr/bin/env bash
# Lesson 06 layered troubleshooting, one layer at a time, for one Service.
#   ./troubleshoot.sh inference     (or storage, preprocess)
# The first layer that fails is where the problem is. Don't tweak firewalls or MTU blindly.
#
# The probes run from inside the preprocess Pod: the NetworkPolicies allow it to reach
# inference and storage, so it's the right vantage point. The images have no curl, so
# Python's urllib stands in.
set -uo pipefail
SVC="${1:-inference}"
NS=gridiron
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
PROBE_FROM=$(kubectl -n $NS get pod -l app.kubernetes.io/name=preprocess -o jsonpath='{.items[0].metadata.name}')
fetch() {  # fetch URL, from inside the preprocess Pod
  kubectl -n $NS exec "$PROBE_FROM" -- python -c "
import sys, urllib.request
try:
    r = urllib.request.urlopen(sys.argv[1], timeout=3); print('  OK', r.status, r.read(120).decode())
except Exception as e:
    print('  FAIL', type(e).__name__, e)" "$1"
}
bold() { printf '\n\033[1m[%s] %s\033[0m\n' "$1" "$2"; }

bold 1 "Is the app running?  (pods, restarts, recent logs)"
kubectl -n $NS get pods -l app.kubernetes.io/name="$SVC" -o wide
POD=$(kubectl -n $NS get pod -l app.kubernetes.io/name="$SVC" -o jsonpath='{.items[0].metadata.name}')
kubectl -n $NS logs "$POD" --all-containers --tail=3 | sed 's/^/  /'

bold 2 "Pod IP directly  (fail here = CNI / routing / NetworkPolicy, not the Service)"
POD_IP=$(kubectl -n $NS get pod "$POD" -o jsonpath='{.status.podIP}')
if [[ "$SVC" == preprocess ]]; then echo "  (skipped: preprocess is the probe pod)"; else fetch "http://$POD_IP:8080/healthz"; fi

bold 3 "EndpointSlices  (empty = the Service selector matches no ready Pod labels)"
kubectl -n $NS get endpointslices -l kubernetes.io/service-name="$SVC" -o wide

bold 4 "ClusterIP and DNS name  (Pod OK but this fails = kube-proxy / Service rules / DNS)"
CIP=$(kubectl -n $NS get svc "$SVC" -o jsonpath='{.spec.clusterIP}')
if [[ "$SVC" == preprocess ]]; then
  echo "  (skipped: tested from outside in layer 5)"
else
  fetch "http://$CIP:80/healthz"
  fetch "http://$SVC.$NS.svc.cluster.local/healthz"
fi

bold 5 "NodePort from outside  (earlier layers OK but this fails = NodePort rules / host firewall)"
if [[ "$SVC" == preprocess ]]; then
  URL="${GRIDIRON_URL:-http://localhost:30080}"
  curl -sS -o /dev/null -w "  HTTP %{http_code} from $URL/healthz\n" --connect-timeout 5 "$URL/healthz"
else
  echo "  (not applicable: $SVC is ClusterIP only, by design)"
fi
