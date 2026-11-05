"""End-to-end tests of the three services wired together in one process.

Each service's outbound HTTP client is redirected to the other services' ASGI apps, so a
request takes the same path it takes in the cluster:

    client -> preprocess -> metrics sidecar -> inference -> storage

The cases mirror the test plan in Deliverable 1, section 2.6.

Run:  make cloud-test
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

SERVICES = Path(__file__).resolve().parents[1] / "services"
API_KEY = "test-key-not-a-secret"
CHASE = "00-0036900"  # Ja'Marr Chase, present in the pinned CSV


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, SERVICES / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def stack(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "projections.db"))

    storage = load("gridiron_storage", "storage/app.py")
    inference = load("gridiron_inference", "inference/app.py")
    sidecar = load("gridiron_sidecar", "metrics_sidecar/app.py")
    preprocess = load("gridiron_preprocess", "preprocess/app.py")

    # The sidecar forwards to the inference app on localhost:8001 in the pod.
    sidecar.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=inference.app), base_url="http://127.0.0.1:8001"
    )
    routes = {
        "inference:8080": httpx.ASGITransport(app=sidecar.app),
        "storage:8080": httpx.ASGITransport(app=storage.app),
    }

    class RoutedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return await routes[request.url.netloc.decode()].handle_async_request(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=RoutedTransport(), **kw)
    )

    client = TestClient(preprocess.app, headers={"X-API-Key": API_KEY})
    return {"client": client, "sidecar": TestClient(sidecar.app), "real_client": real}


def post(client, player_id=CHASE, week=8, **kw):
    return client.post("/projections", json={"player_id": player_id, "week": week, **kw})


def test_happy_path_returns_projection(stack):
    r = post(stack["client"])
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["id"] == 1
    assert body["player_name"] == "Ja'Marr Chase"
    assert body["season"] == 2026 and body["week"] == 8
    assert body["games_used"] == 4
    assert body["model_version"] == "baseline-last4-v1"
    for stat in ("rec_yds", "rush_yds", "receptions", "td"):
        assert body[stat] >= 0


def test_projection_is_average_of_last_four_games(stack):
    # Week 1 of 2026 must reach back into the 2025 season's final games.
    r = post(stack["client"], week=1)
    assert r.status_code == 201
    assert r.json()["games_used"] == 4


def test_unknown_player_is_404(stack):
    assert post(stack["client"], player_id="00-9999999").status_code == 404


@pytest.mark.parametrize("week", [0, 19, -3])
def test_bad_week_is_422(stack, week):
    assert post(stack["client"], week=week).status_code == 422


def test_missing_key_is_401(stack):
    r = stack["client"].post(
        "/projections", json={"player_id": CHASE, "week": 8}, headers={"X-API-Key": ""}
    )
    assert r.status_code == 401


def test_wrong_key_is_401(stack):
    r = stack["client"].get("/projections?week=8", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_lookup_by_id_and_by_week(stack):
    c = stack["client"]
    first = post(c).json()
    post(c, player_id="00-0038597")  # Chase Brown
    assert c.get(f"/projections/{first['id']}").json() == first
    assert c.get("/projections/999").status_code == 404
    week = c.get("/projections?week=8").json()
    assert week["count"] == 2
    assert c.get("/projections?week=9").json()["count"] == 0


def test_fifty_requests_all_succeed_and_are_counted(stack):
    codes = [post(stack["client"]).status_code for _ in range(50)]
    assert codes == [201] * 50
    metrics = stack["sidecar"].get("/metrics").text
    assert 'path="/predict",status="201"} 50' in metrics
    assert "gridiron_inference_latency_seconds_count" in metrics


def test_saved_projection_survives_storage_restart(stack, monkeypatch):
    saved = post(stack["client"]).json()
    # "Restart": a fresh storage process on the same volume.
    storage2 = load("gridiron_storage_restarted", "storage/app.py")
    r = TestClient(storage2.app).get(f"/projections/{saved['id']}")
    assert r.status_code == 200
    assert r.json() == saved


def test_storage_down_gives_502_not_a_crash(stack, monkeypatch):
    class Refused(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise httpx.ConnectError("connection refused", request=request)

    real = stack["real_client"]
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=Refused(), **kw))
    r = stack["client"].get("/projections/1")
    assert r.status_code == 502
    assert "could not reach" in r.json()["detail"]
