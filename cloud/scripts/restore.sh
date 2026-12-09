#!/usr/bin/env bash
# Restore the projection database from a backup taken by the storage-backup CronJob.
#   ./restore.sh                                  the newest backup
#   ./restore.sh gridiron-20261209T190000Z.db     a specific one
#   ./restore.sh --list                           list the backups, change nothing
#
# SQLite allows one writer, so storage is stopped (scaled to 0) while the file is
# replaced, then started again. Saving projections pauses for that time (~15-20 s);
# anything saved after the chosen backup is lost (up to 15 minutes, the backup interval).
# The contents being replaced are kept as prerestore-*.db, so a restore can be undone.
set -euo pipefail
NS=gridiron
NAME="${1:-}"
IMAGE="$(kubectl -n $NS get cronjob storage-backup -o jsonpath='{.spec.jobTemplate.spec.template.spec.containers[0].image}')"

list() {
  kubectl -n $NS exec deploy/storage -c app -- python -c '
import os, pathlib
d = pathlib.Path("/data/gridiron-backups")
files = sorted(d.glob("*.db")) if d.exists() else []
for f in files: print(f"  {f.name}  {f.stat().st_size:>9} bytes")
print(f"  ({len(files)} files in {d})")'
}
if [[ "$NAME" == "--list" ]]; then list; exit; fi

JOB="storage-restore-$(date +%s)"
started=0
cleanup() {  # whatever happens, storage comes back
  kubectl -n $NS delete job "$JOB" --ignore-not-found --wait=false >/dev/null 2>&1 || true
  if (( started == 0 )); then
    kubectl -n $NS scale deployment/storage --replicas=1 >/dev/null
    kubectl -n $NS rollout status deployment/storage --timeout=120s >/dev/null || true
  fi
}
trap cleanup EXIT

echo "==> stop storage: one writer, so nothing may touch the file while it is replaced"
kubectl -n $NS scale deployment/storage --replicas=0
kubectl -n $NS wait --for=delete pod -l app.kubernetes.io/name=storage --timeout=90s 2>/dev/null || true

echo "==> restore ${NAME:-the newest backup} (job/$JOB)"
kubectl apply -f - >/dev/null <<YAML
apiVersion: batch/v1
kind: Job
metadata:
  name: $JOB
  namespace: $NS
  labels: { app.kubernetes.io/name: storage-restore, app.kubernetes.io/part-of: gridiron }
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 120
  template:
    metadata:
      labels: { app.kubernetes.io/name: storage-restore, app.kubernetes.io/part-of: gridiron }
    spec:
      restartPolicy: Never
      serviceAccountName: storage-backup
      automountServiceAccountToken: false
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        runAsGroup: 10001
        fsGroup: 10001
        seccompProfile: { type: RuntimeDefault }
      containers:
        - name: restore
          image: $IMAGE
          imagePullPolicy: IfNotPresent
          command: [python, /scripts/restore.py, "$NAME"]
          envFrom: [{ configMapRef: { name: gridiron-config } }]
          env: [{ name: BACKUP_DIR, value: /data/gridiron-backups }]
          resources:
            requests: { cpu: 50m, memory: 64Mi }
            limits: { cpu: 50m, memory: 64Mi }
          volumeMounts:
            - { name: data, mountPath: /data }
            - { name: scripts, mountPath: /scripts, readOnly: true }
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities: { drop: [ALL] }
      volumes:
        - { name: data, persistentVolumeClaim: { claimName: storage-data } }
        - { name: scripts, configMap: { name: storage-backup-scripts } }
YAML
if ! kubectl -n $NS wait --for=condition=complete "job/$JOB" --timeout=120s >/dev/null 2>&1; then
  echo "restore FAILED; the database was not changed. Job output:"
  kubectl -n $NS logs "job/$JOB" 2>&1 | sed 's/^/  /'
  exit 1
fi
kubectl -n $NS logs "job/$JOB" | sed 's/^/  /'

echo "==> start storage"
kubectl -n $NS scale deployment/storage --replicas=1
kubectl -n $NS rollout status deployment/storage --timeout=120s
started=1
