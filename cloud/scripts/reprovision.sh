#!/usr/bin/env bash
# Lesson 04 reproducibility check: delete the whole app, apply it again, and confirm it
# comes back cleanly. The bootstrap layer (namespace, quota, Secret) is kept.
#   ./reprovision.sh [local|fabric]
#
# What happens to saved projections shows the reclaim-policy difference (lesson 07):
#   local  : local-path PVs use Delete. The data goes with the PVC, so the count drops to 0.
#   fabric : the NFS PV uses Retain. The file stays on /opt/data and the count survives.
set -uo pipefail
ENVIRONMENT="${1:-local}"
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
URL="${GRIDIRON_URL:-http://localhost:30080}"
[[ -s "$CLOUD/.api-key" ]] || { echo "cloud/.api-key is missing. Run scripts/deploy.sh first: it creates the key, or restores it from the cluster's Secret."; exit 1; }
KEY="$(tr -d '\n' < "$CLOUD/.api-key")"
count() { curl -s "$URL/projections?week=8" -H "X-API-Key: $KEY" | python3 -c 'import json,sys; print(json.load(sys.stdin)["count"])' 2>/dev/null || echo "?"; }

echo "saved projections for week 8 before: $(count)"
echo '$ kubectl delete -R -f k8s/app -f k8s/storage/'"$ENVIRONMENT"' --wait'
kubectl delete -R -f "$CLOUD/k8s/app" -f "$CLOUD/k8s/storage/$ENVIRONMENT" --wait
kubectl -n gridiron get all,pvc 2>&1 | sed 's/^/  /'
echo '$ kubectl apply -R -f k8s/app -f k8s/storage/'"$ENVIRONMENT"
kubectl apply -R -f "$CLOUD/k8s/app" -f "$CLOUD/k8s/storage/$ENVIRONMENT"
for d in storage inference preprocess; do kubectl -n gridiron rollout status "deployment/$d" --timeout=180s; done
sleep 2
echo "saved projections for week 8 after:  $(count)"
