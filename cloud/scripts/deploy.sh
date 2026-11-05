#!/usr/bin/env bash
# Deploy Gridiron to whatever cluster kubectl points at (local k3d or FABRIC).
# The API key Secret is created here, from $GRIDIRON_API_KEY or a generated key saved
# to cloud/.api-key (gitignored, mode 600). The key itself is never printed.
set -euo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
KEY_FILE="$CLOUD/.api-key"

kubectl apply -f "$CLOUD/k8s/00-namespace.yaml"

if ! kubectl -n gridiron get secret gridiron-api-key >/dev/null 2>&1; then
  if [[ -n "${GRIDIRON_API_KEY:-}" ]]; then
    printf '%s' "$GRIDIRON_API_KEY" > "$KEY_FILE"
  elif [[ ! -s "$KEY_FILE" ]]; then
    openssl rand -hex 24 > "$KEY_FILE"
  fi
  chmod 600 "$KEY_FILE"
  kubectl -n gridiron create secret generic gridiron-api-key \
    --from-literal=API_KEY="$(tr -d '\n' < "$KEY_FILE")"
  echo "secret/gridiron-api-key created (key saved to cloud/.api-key, not shown)"
fi

kubectl apply -f "$CLOUD/k8s/"
for d in storage inference preprocess; do
  kubectl -n gridiron rollout status "deployment/$d" --timeout=180s
done
kubectl -n gridiron get pods,svc,pvc -o wide
