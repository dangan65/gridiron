#!/usr/bin/env bash
# Build everything the FABRIC cluster needs into cloud/dist/, ready to copy to the nodes.
#
# FABRIC nodes are x86-64 (amd64). Images built on an Apple Silicon Mac are arm64 and
# fail there with "exec format error", so this cross-builds for linux/amd64. It exports
# straight to a tarball: the local arm64 images that k3d uses are left untouched.
#
#   ./fabric-bundle.sh
# Output:
#   cloud/dist/gridiron-images-amd64.tar   the four images; import on EVERY node
#   cloud/dist/gridiron-deploy.tar.gz      k8s/ + scripts/; unpack on node1 only
#   cloud/dist/fabric-import-images.sh     run on every node to load the images
#   cloud/dist/fabric-upload.py            run in the course notebook: uploads + imports on all nodes
# The API key is not bundled. deploy.sh generates one on node1.
set -euo pipefail
CLOUD="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-0.2.0}"
REGISTRY="${REGISTRY:-ghcr.io/dangan65}"
DIST="$CLOUD/dist"
SERVICES=(preprocess:preprocess inference:inference metrics-sidecar:metrics_sidecar storage:storage)
mkdir -p "$DIST/images"

cd "$CLOUD/services"
for s in "${SERVICES[@]}"; do
  name="${s%%:*}" dir="${s##*:}"
  echo "==> building $REGISTRY/gridiron-$name:$TAG for linux/amd64"
  docker buildx build --platform linux/amd64 -f "$dir/Dockerfile" \
    -t "$REGISTRY/gridiron-$name:$TAG" \
    --output "type=docker,dest=$DIST/images/$name.tar" .
done

# One tarball of the four image tarballs; fabric-import-images.sh unpacks and imports it.
# COPYFILE_DISABLE + --no-xattrs: macOS tar otherwise writes Apple extended attributes
# that GNU tar on the nodes reports as "Ignoring unknown extended header keyword".
export COPYFILE_DISABLE=1
tar -C "$DIST/images" --no-xattrs -cf "$DIST/gridiron-images-amd64.tar" .
rm -rf "$DIST/images"
tar -C "$CLOUD" --no-xattrs --exclude '__pycache__' -czf "$DIST/gridiron-deploy.tar.gz" k8s scripts .yamllint.yaml
cp "$CLOUD/scripts/fabric-import-images.sh" "$CLOUD/scripts/fabric-upload.py" "$DIST/"
ls -lh "$DIST"
