"""preprocess: the only component users can reach (NodePort Service).

Responsibilities (Deliverable 1, Table 1):
  * check the caller's X-API-Key against the key mounted from a Kubernetes Secret
  * look the player up in the pinned stats CSV baked into this image
  * build the model inputs (the player's last four regular-season games before the
    requested week) and call the inference Service
  * forward read requests (GET) to the storage Service
"""

from __future__ import annotations

import csv
import hmac
import logging
import os
import socket
import time
from collections import defaultdict
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

POD = socket.gethostname()
STATS_CSV = Path(os.environ.get("STATS_CSV", Path(__file__).with_name("stats.csv")))
INFERENCE_URL = os.environ.get("INFERENCE_URL", "http://inference")
STORAGE_URL = os.environ.get("STORAGE_URL", "http://storage")
CURRENT_SEASON = int(os.environ.get("CURRENT_SEASON", "2026"))
TIMEOUT_S = float(os.environ.get("DOWNSTREAM_TIMEOUT_S", "5"))
LOOKBACK_GAMES = 4

logging.basicConfig(level=logging.INFO, format="%(asctime)s preprocess %(message)s")
log = logging.getLogger("preprocess")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per probe is noise


def load_games(path: Path) -> dict[str, list[dict]]:
    """player_id -> that player's games, oldest first."""
    games: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            games[row["player_id"]].append(
                {
                    "player_name": row["player_name"],
                    "position": row["position"],
                    "team": row["team"],
                    "season": int(row["season"]),
                    "week": int(row["week"]),
                    "receptions": float(row["receptions"]),
                    "rec_yds": float(row["rec_yds"]),
                    "rush_yds": float(row["rush_yds"]),
                    "td": float(row["td"]),
                }
            )
    for rows in games.values():
        rows.sort(key=lambda g: (g["season"], g["week"]))
    return dict(games)


GAMES = load_games(STATS_CSV)
log.info("loaded %d players from %s", len(GAMES), STATS_CSV.name)

app = FastAPI(title="gridiron-preprocess")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("API_KEY", "")
    # compare_digest: constant-time, so response timing does not leak the key.
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="missing or invalid API key")


class ProjectionRequest(BaseModel):
    player_id: str = Field(min_length=1, max_length=20, examples=["00-0036900"])
    week: int = Field(ge=1, le=18, description="regular-season week to project")
    season: int = Field(default=CURRENT_SEASON, ge=2000, le=2100)


def build_features(player_id: str, season: int, week: int) -> dict:
    games = GAMES.get(player_id)
    if games is None:
        raise HTTPException(status_code=404, detail=f"unknown player_id {player_id}")
    prior = [g for g in games if (g["season"], g["week"]) < (season, week)]
    if not prior:
        raise HTTPException(
            status_code=404, detail=f"no games for {player_id} before {season} week {week}"
        )
    recent = prior[-LOOKBACK_GAMES:]
    latest = recent[-1]
    return {
        "player_id": player_id,
        "player_name": latest["player_name"],
        "position": latest["position"],
        "team": latest["team"],
        "season": season,
        "week": week,
        "recent_games": [
            {k: g[k] for k in ("season", "week", "receptions", "rec_yds", "rush_yds", "td")}
            for g in recent
        ],
    }


async def downstream(method: str, url: str, **kwargs) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            return await client.request(method, url, **kwargs)
    except httpx.TimeoutException:
        log.warning("timeout calling %s %s", method, url)
        raise HTTPException(status_code=504, detail=f"timed out calling {url}")
    except httpx.HTTPError as exc:
        log.warning("error calling %s %s: %s", method, url, exc)
        raise HTTPException(status_code=502, detail=f"could not reach {url}")


def relay(resp: httpx.Response) -> JSONResponse:
    return JSONResponse(status_code=resp.status_code, content=resp.json())


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "pod": POD, "players_loaded": len(GAMES)}


@app.post("/projections", status_code=201, dependencies=[Depends(require_api_key)])
async def create_projection(body: ProjectionRequest):
    features = build_features(body.player_id, body.season, body.week)
    resp = await downstream("POST", f"{INFERENCE_URL}/predict", json=features)
    if resp.status_code != 201:
        log.warning("inference returned %d: %s", resp.status_code, resp.text[:200])
    return relay(resp)


@app.get("/projections/{projection_id}", dependencies=[Depends(require_api_key)])
async def get_projection(projection_id: int):
    return relay(await downstream("GET", f"{STORAGE_URL}/projections/{projection_id}"))


@app.get("/projections", dependencies=[Depends(require_api_key)])
async def list_projections(
    week: int = Query(ge=1, le=18), season: int = Query(default=CURRENT_SEASON)
):
    params = {"week": week, "season": season}
    return relay(await downstream("GET", f"{STORAGE_URL}/projections", params=params))
