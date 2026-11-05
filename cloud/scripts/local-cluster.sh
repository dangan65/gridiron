#!/usr/bin/env bash
# A local K3s cluster in Docker (k3d) that mirrors the FABRIC plan: 1 server + 2 agents.
# NodePort 30080 on the cluster is published to localhost:30080.
#   ./local-cluster.sh         create the cluster and load the images into it
#   ./local-cluster.sh delete  tear it down
set -euo pipefail
CLUSTER=gridiron
TAG="${TAG:-0.2.0}"

if [[ "${1:-}" == "delete" ]]; then k3d cluster delete "$CLUSTER"; exit; fi

if ! k3d cluster list "$CLUSTER" >/dev/null 2>&1; then
  k3d cluster create "$CLUSTER" --servers 1 --agents 2 \
    -p "30080:30080@agent:0" --wait
fi

# No registry needed locally: copy the images straight into every node's containerd.
k3d image import -c "$CLUSTER" \
  "ghcr.io/dangan65/gridiron-preprocess:$TAG" \
  "ghcr.io/dangan65/gridiron-inference:$TAG" \
  "ghcr.io/dangan65/gridiron-metrics-sidecar:$TAG" \
  "ghcr.io/dangan65/gridiron-storage:$TAG"

kubectl config use-context "k3d-$CLUSTER"
kubectl get nodes -o wide
