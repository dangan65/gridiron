# Gridiron on Kubernetes (CSC478/581)

The cloud deployment of Gridiron from Project Deliverable 1: send a player and a week,
get back projected receptions, receiving yards, rushing yards and touchdowns. Three
FastAPI services run as Kubernetes Deployments, on the FABRIC RKE2 cluster built by the
course template (`ngo-classes/fabric`). The same manifests run on a local k3d cluster.

```
                  X-API-Key (Secret)          ClusterIP :80             ClusterIP :80
 user ──► NodePort 30080 ──► preprocess ───────────────► inference ─────────────► storage ──► PVC
          (only way in)      1 replica   POST /predict   3 replicas   POST         1 replica   local: local-path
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
| `k8s/storage/local/` | k3d: dynamic `local-path` PVC |
| `k8s/storage/fabric/` | FABRIC: static NFS PV + PVC on the course export `192.168.1.1:/opt/data` |
| `services/` | the four images' source and Dockerfiles (pinned base, non-root) |
| `scripts/` | build, cluster, deploy, demo, reprovision, troubleshoot |

The API-key Secret is created by `deploy.sh` and never written to a manifest.

## Run it

```bash
make cloud-test                  # 12 tests: the services wired together in one process
make cloud-images                # 4 images, ghcr.io/dangan65/gridiron-*:0.2.0
make cloud-cluster               # local only: k3d, 1 server + 2 agents, images imported
make cloud-deploy                # ENV=local (default) or ENV=fabric
make cloud-demo                  # the 10-step demo below
make cloud-reprovision           # lesson 04: delete the app, apply it, check it comes back
make cloud-troubleshoot SVC=inference   # lesson 06 layered checks for one Service
make cloud-down                  # delete the local cluster
```

`deploy.sh` validates before it applies, in lesson 06's order: `yamllint`, then
`kubectl apply --dry-run=server`, then the real apply, then `rollout status` per Deployment.

## Demo (`scripts/demo.sh N` runs one step; `PAUSE=1` waits between steps)

All ten were run against the local cluster on 2026-11-05.

| # | What it shows | Result |
|---|---|---|
| 1 | Valid request | 201 + projection |
| 2 | Unknown player / week 25 | 404 / 422 |
| 3 | Missing / wrong key | 401 / 401 |
| 4 | GET by id, list a week | 200 + saved rows |
| 5 | 50 requests | 50/50, spread 20/17/13 over 3 pods; each sidecar's count matches |
| 6 | Delete an inference pod | recreated; a request during replacement still gets 201 |
| 7 | Delete the storage pod | the new pod returns the identical record |
| 8 | `kubectl top`, QoS classes, quota usage | Guaranteed / Burstable as designed; quota 725m of 2 CPU requested |
| 9 | Rolling restart under load | 786 requests during the rollout, 0 failed |
| 10 | PSS, RBAC, NetworkPolicy | privileged pod rejected; can-i answers as designed; 2 paths allowed, 3 blocked |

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
| 07 | SQLite needs a single writer, even on NFS | storage = 1 replica + `Recreate` (same as the stateful-web lab); RWOP not usable, since in-tree NFS isn't CSI; rollback journal, not WAL |
| 09 | Observe before you size | `kubectl top` under 300 requests set every request/limit; the measurements are in the manifest comments |
| 10 | Requests vs limits, QoS, ResourceQuota, LimitRange | Guaranteed for single-copy tiers, Burstable for replicated inference; quota + defaults in `bootstrap/01-quota.yaml` |
| 13 | NodePort as a proto-LoadBalancer, `externalTrafficPolicy` | Kept at `Cluster`: with one preprocess replica, `Local` would make other nodes refuse |
| 14 | Core RBAC: users → roles → permissions, least privilege | `gridiron-viewer` Role: read-only, no Secrets, no exec; checked with `kubectl auth can-i` |
| 15 | 4C defense in depth | Code: constant-time key check. Container: non-root, read-only rootfs, drop ALL. Cluster: PSS restricted, no SA tokens, NetworkPolicy |

## What observation changed (lessons 09-10)

- **The exec probe was the inference app's biggest CPU cost.** Idle, the app used 60-77m,
  because Kubernetes started a Python process every 5 s (readiness) and 10 s (liveness).
  Readiness now comes from the sidecar, whose `/healthz` is forwarded to the app and so
  checks both containers. Liveness moved to every 30 s with a 5 s timeout. Idle CPU fell
  from 60-77m to 4-16m per inference app container.
- **Unexplained restarts, most likely the default 1 s probe timeout.** An inference pod
  from the first deployment showed 2 restarts around the time of a 300-request burst. An
  exec probe that starts Python can take over 1 s on a busy CPU, and the kubelet counts
  that as a failure. The events had expired before this was investigated, so the cause
  is inferred, not confirmed. The new probe allows 5 s, and no restarts have been seen
  since, including during the 786-request rollout.
- **Sizing:** preprocess ~45Mi / 140m peak, storage ~34Mi / 50m, inference app ~40Mi /
  100m, sidecar ~36Mi / 15m. Requests sit just above steady state and limits above peak.

## FABRIC deployment

The cluster comes from the course template: `csc478/00_rke2_ssh/rke2.ipynb` creates the
slice and runs `playbook-prereqs.yml`, `playbook-nfs.yml` (node1 exports `/opt/data`)
and `playbook-rke2.yml`. Gridiron adds nothing to the nodes' setup. It uses the NFS
export as-is and only writes `/opt/data/gridiron-projections.db`.

1. **Images.** FABRIC nodes can't see the Mac's Docker. Either push to GHCR
   (`scripts/images.sh push`; this makes the images public) or copy them over:
   `docker save` the four images, copy the tarball to each node through the bastion, and
   `sudo /var/lib/rancher/rke2/bin/ctr -n k8s.io images import gridiron.tar`.
2. **Deploy** from node1 (or anywhere with its kubeconfig): `scripts/deploy.sh fabric`.
3. **Demo:** `GRIDIRON_URL=http://192.168.1.1:30080 scripts/demo.sh`.
4. **Persistence on NFS:** `scripts/reprovision.sh fabric`. With Retain, the count of
   saved projections should be the same before and after.

Status: not yet run on FABRIC. The template's earlier runs (GPN, GATECH) stopped at
`Install RKE2 agent`, so the agents still need to join before step 2.

## Known limits

- The model is a baseline (last-4-game average), not the calibrated LightGBM pipeline in
  `src/gridiron/`. Its numbers have not been through the calibration gate.
- preprocess and storage are single replicas, so each is a single point of failure.
  Storage can't scale out on SQLite; that would need a network database (PostgreSQL).
- `kubectl top` is current-state only. The sidecar already emits Prometheus-format
  metrics, but nothing scrapes them yet, so there is no history.
- A PVC is not a backup, and Retain is not a backup. Nothing backs up the database.
