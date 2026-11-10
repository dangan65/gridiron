"""storage: the only stateful component.

Saves projections to SQLite at /data/projections.db. In Kubernetes /data is a 1Gi
PersistentVolumeClaim (K3s local-path), so saved projections survive the pod being
deleted and recreated. Runs as a single replica with the Recreate strategy: SQLite is
one file with one writer, and a ReadWriteOnce volume can't be shared by two pods anyway.
"""

from __future__ import annotations

import logging
import os
import socket
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

POD = socket.gethostname()
DB_PATH = Path(os.environ.get("DB_PATH", "/data/projections.db"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s storage %(message)s")
log = logging.getLogger("storage")

SCHEMA = """
CREATE TABLE IF NOT EXISTS projections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id     TEXT    NOT NULL,
    player_name   TEXT    NOT NULL,
    position      TEXT    NOT NULL,
    team          TEXT    NOT NULL,
    season        INTEGER NOT NULL,
    week          INTEGER NOT NULL,
    receptions    REAL    NOT NULL,
    rec_yds       REAL    NOT NULL,
    rush_yds      REAL    NOT NULL,
    td            REAL    NOT NULL,
    games_used    INTEGER NOT NULL,
    model_version TEXT    NOT NULL,
    served_by     TEXT    NOT NULL,
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS projections_season_week ON projections (season, week);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as conn:
        conn.executescript(SCHEMA)
        n = conn.execute("SELECT count(*) FROM projections").fetchone()[0]
    log.info("database ready at %s with %d saved projections", DB_PATH, n)


init_db()
app = FastAPI(title="gridiron-storage")


class Projection(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    season: int
    week: int
    receptions: float
    rec_yds: float
    rush_yds: float
    td: float
    games_used: int
    model_version: str
    served_by: str


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.get("/healthz")
def healthz() -> dict:
    # Readiness means the volume is mounted and the database answers.
    with closing(connect()) as conn:
        n = conn.execute("SELECT count(*) FROM projections").fetchone()[0]
    return {"status": "ok", "pod": POD, "db": str(DB_PATH), "saved": n}


@app.post("/projections", status_code=201)
def save(p: Projection) -> dict:
    fields = list(Projection.model_fields)
    with closing(connect()) as conn, conn:
        cur = conn.execute(
            f"INSERT INTO projections ({', '.join(fields)}) "
            f"VALUES ({', '.join('?' for _ in fields)})",
            [getattr(p, f) for f in fields],
        )
        row = conn.execute("SELECT * FROM projections WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


@app.get("/projections/{projection_id}")
def get_one(projection_id: int) -> dict:
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM projections WHERE id = ?", (projection_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"projection {projection_id} not found")
    return dict(row)


@app.get("/projections")
def list_week(week: int = Query(ge=1, le=18), season: int = Query()) -> dict:
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM projections WHERE season = ? AND week = ? ORDER BY id",
            (season, week),
        ).fetchall()
    return {"season": season, "week": week, "count": len(rows), "projections": [dict(r) for r in rows]}
