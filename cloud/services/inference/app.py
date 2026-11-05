"""inference: turns model inputs into a projection, then hands it to storage.

This is the scaled tier (3 replicas). It keeps no state, so any replica can serve any
request and Kubernetes can kill or add pods freely.

Model (Deliverable 1, Table 1): baseline, the average of the player's last four games.
Deliberately simple: the project is about the orchestration, and the full calibrated
LightGBM pipeline in src/gridiron/ is too heavy (391 MB warehouse) to ship in a pod.

In the pod this app listens on localhost:8001 only. The metrics sidecar listens on the
pod's 8080, counts and times each request, and forwards it here.
"""

from __future__ import annotations

import logging
import os
import socket
import time

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

POD = socket.gethostname()
STORAGE_URL = os.environ.get("STORAGE_URL", "http://storage")
TIMEOUT_S = float(os.environ.get("DOWNSTREAM_TIMEOUT_S", "5"))
MODEL_VERSION = "baseline-last4-v1"
STATS = ("receptions", "rec_yds", "rush_yds", "td")

logging.basicConfig(level=logging.INFO, format="%(asctime)s inference %(message)s")
log = logging.getLogger("inference")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per probe is noise

app = FastAPI(title="gridiron-inference")


class Game(BaseModel):
    season: int
    week: int
    receptions: float
    rec_yds: float
    rush_yds: float
    td: float


class Features(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    season: int
    week: int
    recent_games: list[Game] = Field(min_length=1, max_length=4)


def project(features: Features) -> dict[str, float]:
    games = features.recent_games
    return {s: round(sum(getattr(g, s) for g in games) / len(games), 1) for s in STATS}


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "pod": POD, "model_version": MODEL_VERSION}


@app.post("/predict", status_code=201)
async def predict(features: Features):
    record = {
        "player_id": features.player_id,
        "player_name": features.player_name,
        "position": features.position,
        "team": features.team,
        "season": features.season,
        "week": features.week,
        **project(features),
        "games_used": len(features.recent_games),
        "model_version": MODEL_VERSION,
        "served_by": POD,
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            resp = await client.post(f"{STORAGE_URL}/projections", json=record)
    except httpx.HTTPError as exc:
        log.warning("could not save to storage: %s", exc)
        raise HTTPException(status_code=502, detail="could not reach storage")
    log.info("projected %s %s wk%d -> id %s", features.player_id, features.player_name,
             features.week, resp.json().get("id") if resp.status_code == 201 else "-")
    return JSONResponse(status_code=resp.status_code, content=resp.json())
