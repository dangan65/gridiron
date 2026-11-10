#!/usr/bin/env bash
# Run ON EACH FABRIC NODE (server and agents): load the Gridiron images into RKE2's
# containerd, so Pods can start on any node with imagePullPolicy: IfNotPresent.
#   sudo ./fabric-import-images.sh gridiron-images-amd64.tar
#
# RKE2 ships its own ctr and runs containerd on a non-default socket. Without --address,
# ctr looks for /run/containerd/containerd.sock, which does not exist on an RKE2 node.
set -euo pipefail
BUNDLE="${1:?usage: fabric-import-images.sh gridiron-images-amd64.tar}"
CTR=(/var/lib/rancher/rke2/bin/ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io)
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
tar -C "$TMP" -xf "$BUNDLE"
for image in "$TMP"/*.tar; do
  "${CTR[@]}" images import "$image"
done
"${CTR[@]}" images ls -q | grep gridiron
