# Gridiron on Kubernetes (CSC478/581)

The cloud deployment of Gridiron from Project Deliverable 1: send a player and a week,
get back projected receptions, receiving yards, rushing yards and touchdowns. Three
FastAPI services run as Kubernetes Deployments:

```
            X-API-Key                 ClusterIP               ClusterIP
 user ──► preprocess ───────────────► inference ─────────────► storage ──► PVC (1Gi)
  NodePort 30080      POST /predict   3 replicas    POST       1 replica   /data/projections.db
  (only way in)                       each pod:     /projections Recreate
                                      sidecar :8080 ─► app 127.0.0.1:8001
  GET /projections/{id}, ?week=  ─────────────────────────────► storage
```

| Component | Where | What it does |
|---|---|---|
| preprocess | `services/preprocess/` | Checks `X-API-Key` (from a Secret), builds features from the pinned CSV, calls inference, forwards reads to storage |
| inference | `services/inference/` | Baseline model `baseline-last4-v1`: average of the player's last four games. Saves via storage |
| metrics sidecar | `services/metrics_sidecar/` | Second container in each inference pod. Proxies every request to the app over localhost, counts and times it, serves `/metrics` (Prometheus format) |
| storage | `services/storage/` | SQLite on the PersistentVolumeClaim. Only stateful component |
| stats CSV | `services/preprocess/stats.csv` | 2025 + 2026 (thru week 7) regular-season games, QB/RB/WR/TE, from public nflverse data. Rebuilt by `scripts/build_stats_csv.py` |
| manifests | `k8s/` | Namespace, Deployments, Services, PVC. Applied in filename order |

## Run it locally (k3d = K3s in Docker)

Needs Docker, `kubectl`, `k3d` (`brew install k3d`) and `uv`.

```bash
make cloud-test      # 12 tests: the three services wired together in-process
make cloud-images    # build the 4 images, tagged ghcr.io/dangan65/gridiron-*:0.1.0
make cloud-cluster   # 1 server + 2 agents, images imported, NodePort -> localhost:30080
make cloud-deploy    # Secret + manifests, waits for every rollout
make cloud-demo      # the Deliverable 1 test plan against the live cluster
make cloud-down      # delete the cluster
```

`deploy.sh` generates the API key into `cloud/.api-key` (gitignored, mode 600) and creates
the `gridiron-api-key` Secret from it. Nothing prints the key. `demo.sh` shows it as `$KEY`.

## Demo steps (`scripts/demo.sh N` runs one; `PAUSE=1` waits between steps)

| # | Test (Deliverable 1, 2.6) | Expected | Verified locally |
|---|---|---|---|
| 1 | Valid player, week, key | 201 + projection | yes |
| 2 | Unknown player / week 25 | 404 / 422 | yes |
| 3 | Missing / wrong key | 401 / 401 | yes |
| 4 | GET by id, list a week | 200, saved rows | yes |
| 5 | 50 requests | all 201, spread over 3 pods, sidecars count them | yes (e.g. 20/17/13) |
| 6 | Delete an inference pod | replaced, requests keep working | yes |
| 7 | Delete the storage pod | same record returned by the new pod | yes |

## Design notes

- **Why the sidecar is a proxy.** Containers in one pod share a network namespace. The app
  binds 127.0.0.1:8001, so the only way in is through the sidecar on :8080, and metrics
  need no code in the model app.
- **Why requests spread evenly.** Services balance *connections* (kube-proxy, L4). Preprocess
  opens a new connection per call, so each call can land on a different replica. A pooled
  keep-alive client would pin most traffic to one pod.
- **Why storage is 1 replica with `Recreate`.** SQLite is one file with one writer, and a
  ReadWriteOnce volume attaches to one node. Rolling updates would briefly run two writers.
- **Security.** Non-root UID 10001, read-only root filesystem, all capabilities dropped,
  no privilege escalation, `RuntimeDefault` seccomp. The key is compared with
  `hmac.compare_digest`. Only preprocess is reachable from outside the cluster.

## FABRIC deployment

The course template (`ngo-classes/fabric`, `csc478/00_rke2_ssh`) builds a 3-node **RKE2**
cluster, not K3s. The manifests are portable apart from two things:

1. **Storage class.** RKE2 has no built-in `local-path` provisioner. Install it once
   (`kubectl apply -f https://raw.githubusercontent.com/rancher/local-path-provisioner/v0.0.36/deploy/local-path-storage.yaml`)
   and `10-storage.yaml` works unchanged.
2. **Images.** FABRIC nodes can't see the Mac's Docker. Either `scripts/images.sh push` to
   GHCR, or `docker save` the images, copy them to each node, and
   `ctr -n k8s.io images import` them.

Then point `kubectl` at the RKE2 kubeconfig and run `scripts/deploy.sh`, then
`GRIDIRON_URL=http://<node-ip>:30080 scripts/demo.sh`.
