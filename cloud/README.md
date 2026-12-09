# Gridiron on Kubernetes (CSC478/581)

The cloud deployment of Gridiron from Project Deliverable 1: send a player and a week,
get back projected receptions, receiving yards, rushing yards and touchdowns. Three
FastAPI services plus a metrics sidecar (four images) run as Kubernetes Deployments, on the FABRIC RKE2 cluster built by the
course template (`ngo-classes/fabric`). The same manifests run on a local k3d cluster.

```
                  X-API-Key (Secret)          ClusterIP :80             ClusterIP :80
 user ──► NodePort 30080 ──► preprocess ───────────────► inference ─────────────► storage ──► PVC
          (only way in)      1 replica   POST /predict   3-6 (HPA)    POST         1 replica   local: local-path
                             Guaranteed                  Burstable    /projections Guaranteed  FABRIC: NFS PV
                                                         pod = sidecar :8080                   (Retain)
                                                             └► app 127.0.0.1:8001
       GET /projections/{id}, ?week= ─── preprocess ───────────────────────────► storage
```

NetworkPolicies allow exactly the arrows above and nothing else.

## Layout (lesson 04 milestone structure)

| Path | What it holds |
|---|---|
| `k8s/bootstrap/` | Created once: namespace (Pod Security `restricted`), ResourceQuota + LimitRange, read-only viewer Role |
| `k8s/app/config/` | ConfigMap (non-secret settings) and one ServiceAccount per component |
| `k8s/app/deployments/` | preprocess, inference (+ sidecar), storage |
| `k8s/app/services/` | one NodePort (preprocess), two ClusterIP |
| `k8s/app/policy/` | NetworkPolicies: default deny, plus the designed paths |
| `k8s/app/autoscaling/` | HorizontalPodAutoscaler for inference: 3-6 replicas on the app container's CPU (added after the midpoint) |
| `k8s/app/backup/` | Backup CronJob (every 15 min), its scripts as a ConfigMap, and its ServiceAccount (added after the midpoint) |
| `k8s/storage/local/` | k3d: dynamic `local-path` PVC |
| `k8s/storage/fabric/` | FABRIC: static NFS PV + PVC on the course export `192.168.1.1:/opt/data` |
| `services/` | the four images' source and Dockerfiles (pinned base, non-root) |
| `scripts/` | build, cluster, deploy, demo, reprovision, troubleshoot |

The API-key Secret is created by `deploy.sh` and never written to a manifest.

## Run it

Prerequisites: Docker, k3d, kubectl and uv. `make cloud-lint` needs a running cluster, so
run it after `make cloud-cluster`.

```bash
make cloud-test                  # 12 tests: the services wired together in one process
make cloud-images                # 4 images, ghcr.io/dangan65/gridiron-*:0.2.0
make cloud-cluster               # local only: k3d, 1 server + 2 agents, images imported
make cloud-deploy                # ENV=local (default) or ENV=fabric
make cloud-demo                  # the 12-step demo below
cloud/scripts/load.sh            # sustained load (WORKERS=8, SECONDS_=120) for the autoscaling test
make cloud-smoke                 # post-deploy check: nodes, rollouts, PVC, HPA, CronJob, API
make cloud-restore               # restore the newest backup (cloud/scripts/restore.sh --list to see them)
make cloud-reprovision           # lesson 04: delete the app, apply it, check it comes back
make cloud-troubleshoot SVC=inference   # lesson 06 layered checks for one Service
make cloud-down                  # delete the local cluster
```

`deploy.sh` validates before it applies, in lesson 06's order: `yamllint`, then
`kubectl apply --dry-run=server`, then the real apply, then `rollout status` per Deployment.

## Demo (`scripts/demo.sh N` runs one step; `PAUSE=1` waits between steps)

All twelve were last run against the local k3d cluster on 2026-12-09, with the autoscaler and backups in place.

After `make cloud-reprovision` on the local cluster the saved projections are gone
(local-path reclaim policy is Delete), so run demo step 1 again before steps 4 and 7.

| # | What it shows | Result |
|---|---|---|
| 1 | Valid request | 201 + projection |
| 2 | Unknown player / week 25 | 404 / 422 |
| 3 | Missing / wrong key | 401 / 401 |
| 4 | GET by id, list a week | 200 + saved rows |
| 5 | 50 requests | 50/50, spread 24/13/13 over 3 pods; each sidecar's count matches |
| 6 | Delete an inference pod | recreated and Ready (2/2) in ~7 s; a request during replacement still gets 201 |
| 7 | Delete the storage pod | new pod Ready in ~6 s; it returns the identical record |
| 8 | `kubectl top`, QoS classes, quota usage | Guaranteed / Burstable as designed; quota 1,070m of 2 CPU requested at rest |
| 9 | Rolling restart under load | 445/445 on 2026-12-09; before that 0 failed in 4 consecutive runs (360, 405, 376, 420 requests), after the startup-probe fix below |
| 10 | PSS, RBAC, NetworkPolicy | privileged pod rejected; can-i answers as designed; 2 paths allowed, 3 blocked |
| 11 | Autoscaling under load (new since the midpoint) | 8 workers for 90 s: 5,832/5,832 at 64 req/s; HPA 3 → 5 → 6, all 6 Ready ~40 s after load began; back to 3 about 140 s after it stopped |
| 12 | Backup, disaster, restore (new since the midpoint) | backup verified (10,843 rows); all rows deleted -> 404; `restore.sh` (17 s, storage stopped) -> all 10,843 back, projection 1 identical |

## Lecture concepts and where they are used

| Lesson | Concept | Where it shows up |
|---|---|---|
| 01, 03 | FABRIC slice, RKE2 server/agent, L2 dataplane | Deployment target. Built by the course template; NodePort tested on `192.168.1.x` |
| 02 | Desired state in YAML, controllers reconcile | Every Deployment; step 6 is the ReplicaSet restoring 3 replicas |
| 04 | ≥2 pods, a multi-container pod, one external entry, delete/apply reprovision | 3 tiers; inference = app + sidecar; quota enforces `services.nodeports: 1`; `reprovision.sh` |
| 05 | Deployment vs bare Pod, release engineering | Pinned image tags (0.1.0 → 0.2.0); `maxUnavailable: 0` + `preStop` + graceful shutdown; step 9; `rollout history` / `undo` |
| 06 | ClusterIP vs NodePort, port vocabulary, DNS names, EndpointSlices, layered debugging | `nodePort 30080 → port 80 → targetPort 8080`; apps call `http://inference`, never an IP; `troubleshoot.sh` follows the lesson's layer order |
| 06 | Validate before apply | `yamllint` + `--dry-run=server` in `deploy.sh` and `make cloud-lint` |
| 07 | ConfigMap vs Secret | `gridiron-config` for settings, `gridiron-api-key` Secret for the key |
| 07 | PV/PVC, access modes, reclaim policy, static vs dynamic | local: dynamic local-path (Delete). FABRIC: static NFS PV (Retain, `storageClassName: ""`, pre-bound). Reprovision shows the difference |
| 07 | Backups vs persistence; Jobs and CronJobs | `app/backup/`: SQLite online-backup API every 15 min, integrity-checked, newest 12 kept; `restore.sh` stops the single writer first and keeps a pre-restore copy |
| 07 | SQLite needs a single writer, even on NFS | storage = 1 replica + `Recreate` (same as the stateful-web lab); RWOP not usable, since in-tree NFS isn't CSI; rollback journal, not WAL |
| 09 | Observe before you size | `kubectl top` under 300 requests set every request/limit; the measurements are in the manifest comments |
| 10 | Requests vs limits, QoS, ResourceQuota, LimitRange | Guaranteed for single-copy tiers, Burstable for replicated inference; quota + defaults in `bootstrap/01-quota.yaml` |
| 10 | Horizontal Pod Autoscaling (observe → control) | `app/autoscaling/inference-hpa.yaml`: ContainerResource CPU on the app container, 3-6 replicas, max sized to fit the quota; step 11 |
| 13 | NodePort as a proto-LoadBalancer, `externalTrafficPolicy` | Kept at `Cluster`: with one preprocess replica, `Local` would make other nodes refuse |
| 14 | Core RBAC: users → roles → permissions, least privilege | `gridiron-viewer` Role: read-only, no Secrets, no exec; checked with `kubectl auth can-i` |
| 15 | 4C defense in depth | Code: constant-time key check. Container: non-root, read-only rootfs, drop ALL. Cluster: PSS restricted, no SA tokens, NetworkPolicy |

## What observation changed (lessons 09-10)

- **The exec probe was the inference app's biggest CPU cost.** Idle, the app used 60-77m,
  because Kubernetes started a Python process every 5 s (readiness) and 10 s (liveness).
  Readiness now comes from the sidecar, whose `/healthz` is forwarded to the app and so
  checks both containers. Liveness moved to every 30 s with a 5 s timeout. Idle CPU fell
  from 60-77m to 4-16m per inference app container.
- **Limits sized from steady state were too small for startup.** On 2026-11-10 the
  rollout test that had passed once (786 requests, 0 failed) failed 46 of 544. Events
  showed liveness probes killing brand-new sidecar containers, and new pods took 39 s to
  3 min to become Ready. `cpu.stat` in the container showed the sidecar throttled in 410
  of 1,617 CPU periods at its 100m limit: enough for steady state (5-15m), not for
  starting Python. Fixes: a `startupProbe` on every HTTP container, sidecar limit 200m,
  preprocess 500m (it was throttled in 502 of 2,138 periods), storage 300m, probe
  timeouts 3 s, and the app's `preStop` longer than the sidecar's. New pods are now
  Ready in 4-6 s. This also explains the two restarts seen on 2026-11-05, which were
  never diagnosed at the time because the events had expired.
- **Sizing:** preprocess ~45Mi / 140m at 15 requests/s, storage ~34Mi / 50m, inference
  app ~40Mi / 100m, sidecar ~36Mi / 15m. Requests sit just above steady state; limits
  leave room for startup and bursts.

## Since the midpoint

- **Autoscaling.** A HorizontalPodAutoscaler now sizes inference between 3 and 6
  replicas on the app container's CPU (target 80% of its 50m request). Before it, the
  replica count was fixed at 3 whatever the load. Demo step 11 and `scripts/load.sh`
  show it: on k3d, 8 workers for 90 s (64 req/s, 5,832 requests, 0 failed) took it from
  3 to 6 Ready replicas in about 40 s, and it returned to 3 about 140 s after the load
  stopped (60 s stabilization window, then one Pod per 30 s).
- **What the load test found.** At 53 req/s preprocess used 447m of its 500m limit,
  while each inference app used 85-179m. Inference now scales; preprocess is a single
  Guaranteed replica, so it is the throughput ceiling. See "Known limits".
- **Backups.** A CronJob (`k8s/app/backup/`) takes a consistent SQLite snapshot every
  15 minutes with the online-backup API, checks it with `PRAGMA integrity_check`, and
  keeps the newest 12. `scripts/restore.sh` stops storage, restores, keeps the replaced
  file as `prerestore-*.db`, and starts storage again (17 s on k3d). Demo step 12 deletes
  every row and brings all 10,843 back. Six tests (`tests/test_backup.py`) run the exact
  scripts from the manifest.
- **One-cell rebuild.** `fabric-upload.py` now deploys and verifies too: after the
  template's RKE2 cell, one cell uploads, imports the images on every node, runs
  `deploy.sh fabric` and `smoke.sh`, and prints each phase's time. On k3d a rebuild
  from an empty namespace took 11 s to deploy and passed all 10 smoke checks.
- **Measured again.** Every demo step was re-run on 2026-12-09 with the HPA in place.

## FABRIC deployment

The cluster comes from the course template: `csc478/00_rke2_ssh/rke2.ipynb` creates the
slice and runs `playbook-prereqs.yml`, `playbook-nfs.yml` (node1 exports `/opt/data`)
and `playbook-rke2.yml`. Gridiron adds nothing to the nodes' setup. It uses the NFS
export as-is and only writes `/opt/data/gridiron-projections.db`.

**On the Mac:**

1. `make cloud-fabric-bundle` writes four files to `cloud/dist/`:
   `gridiron-images-amd64.tar` (the four images, cross-built for `linux/amd64`: FABRIC
   nodes are x86-64, and images built natively on an Apple Silicon Mac fail there with
   "exec format error"), `gridiron-deploy.tar.gz` (`k8s/` and `scripts/`),
   `fabric-import-images.sh` and `fabric-upload.py`.
2. Copy all four into the template's `home/fabric/workspace/`, which the `fabric` container
   mounts at `/home/fabric/workspace`.

**In the template notebook, after the RKE2 cell succeeds**, one cell rebuilds everything:
it uploads the bundle, imports the images on every node (and stops if any node is
missing one), then on node1 runs `scripts/deploy.sh fabric` and `scripts/smoke.sh`, and
prints how long each phase took. `-i` shares the notebook's `slice`; set
`GRIDIRON_DEPLOY = False` first to upload and import only:

```python
%run -i /home/fabric/workspace/fabric-upload.py
```

It is the same as doing this by hand:

```python
bundle = "/home/fabric/workspace/gridiron-images-amd64.tar"
deploy = "/home/fabric/workspace/gridiron-deploy.tar.gz"
node1 = slice.get_node("node1")
node1.upload_file(deploy, "gridiron-deploy.tar.gz")
node1.execute("mkdir -p gridiron && tar -C gridiron -xzf gridiron-deploy.tar.gz")
for node in slice.get_nodes():                     # every node: any of them may run a pod
    node.upload_file(bundle, "gridiron-images-amd64.tar")
    node.upload_file("/home/fabric/workspace/fabric-import-images.sh", "fabric-import-images.sh")
    node.execute("sudo bash fabric-import-images.sh gridiron-images-amd64.tar")
```

(`fabric-import-images.sh` calls RKE2's own `ctr` with `--address /run/k3s/containerd/containerd.sock`; without that
flag `ctr` looks for a socket that does not exist on an RKE2 node.)

**On node1** (SSH in with the command the notebook prints):

```bash
cd gridiron
scripts/deploy.sh fabric                                   # NFS PV, Secret, app
GRIDIRON_URL=http://192.168.1.1:30080 scripts/demo.sh      # dataplane IP, not 127.0.0.1
GRIDIRON_URL=http://192.168.1.1:30080 scripts/reprovision.sh fabric   # count should survive (Retain)
```

`deploy.sh` removes the template's `default/nginx-demo` smoke-test Service first: it
holds NodePort 30080, and the API server refuses a second claim on a port. It skips
`yamllint` when the node doesn't have it; the server-side dry run still runs.

**Status: deployed and demonstrated on a three-node FABRIC RKE2 slice for the midpoint
(November 2026), using the pinned RKE2 version below.** Before that, three template
runs have not produced a cluster: GATECH (2026-10-27) lost both agents' SSH connections
during `Install RKE2 agent`; GPN (2026-11-06) failed at `Install RKE2 server` because
`update.rke2.io` returned 404 for the "stable" channel, so the installer asked GitHub
for a release named "stable". That lookup failed again on 2026-11-10 and recovered
within the hour. The local copy of the template now pins
`INSTALL_RKE2_VERSION="v1.36.6+rke2r1"` on the server and agent install tasks.

## Known limits

- The model is a baseline (last-4-game average), not the calibrated LightGBM pipeline in
  `src/gridiron/`. Its numbers have not been through the calibration gate.
- preprocess and storage are single replicas, so each is a single point of failure.
  Storage can't scale out on SQLite; that would need a network database (PostgreSQL).
- preprocess is the throughput ceiling: 447m of its 500m limit at 53 req/s. Scaling it
  needs a lower Guaranteed size per replica, or a larger namespace quota, and its own HPA.
- `kubectl apply` resets inference to `replicas: 3` while the HPA has it higher. With
  min 3 that never goes below the floor, and the HPA restores the count on its next sync.
- `kubectl top` is current-state only. The sidecar already emits Prometheus-format
  metrics, but nothing scrapes them yet, so there is no history.
- Backups sit on the same volume as the database. They cover deleted rows, corruption and
  bad deploys, not losing the volume (the NFS export on node1). Next: copy each backup
  off the cluster. Anything saved after the newest backup (up to 15 min) is lost on restore.
