"""metrics sidecar: runs as a second container in every inference pod.

Containers in one pod share a network namespace, so this proxy can reach the model app
on localhost:8001 while the pod's Service sends traffic to this container on 8080.
Every request passes through here, which lets the sidecar count and time requests
without one line of metrics code in the model app.

  GET /metrics  -> Prometheus text format (request count, latency) for this pod
  anything else -> forwarded unchanged to the app container
"""

from __future__ import annotations

import logging
import os
import socket
import time
from collections import Counter

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, Response

POD = socket.gethostname()
UPSTREAM = os.environ.get("UPSTREAM_URL", "http://127.0.0.1:8001")
TIMEOUT_S = float(os.environ.get("UPSTREAM_TIMEOUT_S", "10"))
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s metrics-sidecar %(message)s")
log = logging.getLogger("sidecar")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per probe is noise

requests_total: Counter[tuple[str, str, int]] = Counter()
latency_buckets: Counter[float] = Counter()
latency_sum = 0.0
latency_count = 0

app = FastAPI(title="gridiron-metrics-sidecar")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=TIMEOUT_S)


def observe(method: str, path: str, status: int, seconds: float) -> None:
    global latency_sum, latency_count
    requests_total[(method, path, status)] += 1
    latency_sum += seconds
    latency_count += 1
    for b in BUCKETS:
        if seconds <= b:
            latency_buckets[b] += 1


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines = [
        "# HELP gridiron_inference_requests_total Requests proxied to the inference app.",
        "# TYPE gridiron_inference_requests_total counter",
    ]
    for (method, path, status), n in sorted(requests_total.items()):
        lines.append(
            f'gridiron_inference_requests_total{{pod="{POD}",method="{method}",'
            f'path="{path}",status="{status}"}} {n}'
        )
    lines += [
        "# HELP gridiron_inference_latency_seconds Time to answer, measured at the sidecar.",
        "# TYPE gridiron_inference_latency_seconds histogram",
    ]
    for b in BUCKETS:
        lines.append(
            f'gridiron_inference_latency_seconds_bucket{{pod="{POD}",le="{b}"}} '
            f"{latency_buckets[b]}"
        )
    lines += [
        f'gridiron_inference_latency_seconds_bucket{{pod="{POD}",le="+Inf"}} {latency_count}',
        f'gridiron_inference_latency_seconds_sum{{pod="{POD}"}} {latency_sum:.6f}',
        f'gridiron_inference_latency_seconds_count{{pod="{POD}"}} {latency_count}',
    ]
    return "\n".join(lines) + "\n"


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy(path: str, request: Request) -> Response:
    start = time.perf_counter()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
    try:
        upstream = await client.request(
            request.method,
            f"/{path}",
            params=request.query_params,
            content=await request.body(),
            headers=headers,
        )
        status, body = upstream.status_code, upstream.content
        out_headers = {
            k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP
        }
    except httpx.HTTPError as exc:
        log.warning("upstream error on %s /%s: %s", request.method, path, exc)
        status, body, out_headers = 503, b'{"detail":"inference app unavailable"}', {
            "content-type": "application/json"
        }
    seconds = time.perf_counter() - start
    observe(request.method, f"/{path}", status, seconds)
    return Response(content=body, status_code=status, headers=out_headers)
