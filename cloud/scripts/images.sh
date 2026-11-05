#!/usr/bin/env bash
# Build all four Gridiron images with pinned tags.
#   ./images.sh            build
#   ./images.sh push       build, then push to GHCR (needs `docker login ghcr.io` first)
set -euo pipefail
cd "$(dirname "$0")/../services"

TAG="${TAG:-0.1.0}"
REGISTRY="${REGISTRY:-ghcr.io/dangan65}"
# image name : source directory
SERVICES=(preprocess:preprocess inference:inference metrics-sidecar:metrics_sidecar storage:storage)

for s in "${SERVICES[@]}"; do
  name="${s%%:*}" dir="${s##*:}"
  echo "==> building $REGISTRY/gridiron-$name:$TAG"
  docker build -f "$dir/Dockerfile" -t "$REGISTRY/gridiron-$name:$TAG" .
done

if [[ "${1:-}" == "push" ]]; then
  for s in "${SERVICES[@]}"; do docker push "$REGISTRY/gridiron-${s%%:*}:$TAG"; done
fi
