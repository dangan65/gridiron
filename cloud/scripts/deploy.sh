#!/usr/bin/env bash
# Deploy Gridiron to whatever cluster kubectl points at.
#   ./deploy.sh            local k3d cluster  (storage: local-path PVC)
#   ./deploy.sh fabric     FABRIC RKE2 slice  (storage: static NFS PV on 192.168.1.1:/opt/data)
#
# Order: bootstrap (namespace, quota, viewer RBAC) -> Secret -> validate -> app + storage.
# The API key comes from $GRIDIRON_API_KEY or a generated key saved to cloud/.api-key
# (gitignored, mode 600). It is never printed.
set -euo pipefail
ENVIRONMENT="${1:-local}"
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
K8S="$CLOUD/k8s"
KEY_FILE="$CLOUD/.api-key"
[[ -d "$K8S/storage/$ENVIRONMENT" ]] || { echo "unknown environment: $ENVIRONMENT (local|fabric)"; exit 1; }

echo "==> validate (lesson 06: lint, then let the API server check it, then apply)"
if command -v yamllint >/dev/null; then LINT=(yamllint); else LINT=(uvx --quiet yamllint==1.37.1); fi
"${LINT[@]}" -c "$CLOUD/.yamllint.yaml" "$K8S"
kubectl apply --dry-run=server -f "$K8S/bootstrap/" >/dev/null

echo "==> bootstrap"
kubectl apply -f "$K8S/bootstrap/"

if ! kubectl -n gridiron get secret gridiron-api-key >/dev/null 2>&1; then
  if [[ -n "${GRIDIRON_API_KEY:-}" ]]; then
    printf '%s' "$GRIDIRON_API_KEY" > "$KEY_FILE"
  elif [[ ! -s "$KEY_FILE" ]]; then
    openssl rand -hex 24 > "$KEY_FILE"
  fi
  chmod 600 "$KEY_FILE"
  kubectl -n gridiron create secret generic gridiron-api-key \
    --from-literal=API_KEY="$(tr -d '\n' < "$KEY_FILE")" >/dev/null
  echo "secret/gridiron-api-key created (key in cloud/.api-key, not shown)"
fi

echo "==> app + storage/$ENVIRONMENT"
kubectl apply --dry-run=server -R -f "$K8S/app" -f "$K8S/storage/$ENVIRONMENT" >/dev/null
kubectl apply -R -f "$K8S/app" -f "$K8S/storage/$ENVIRONMENT"
for d in storage inference preprocess; do
  kubectl -n gridiron rollout status "deployment/$d" --timeout=180s
done
kubectl -n gridiron get pods,svc,pvc -o wide
