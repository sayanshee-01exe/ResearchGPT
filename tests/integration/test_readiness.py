"""/api/ready (readiness) answers 200 only when the checkpoint store answers a
real query and the app is not draining; /api/health (liveness) never looks
at the database, so an outage never gets the process restarted."""

import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import lifecycle
from backend.checkpointer import Checkpoints, DatabaseUnavailable


def sqlite_store(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS t (x)")
    conn.commit()
    conn.close()
    return Checkpoints(saver=None, kind="sqlite", target=str(path))


@pytest.fixture
def client():
    from backend import api

    return api, TestClient(api.app)


@pytest.mark.parametrize("name", ["checkpoints.db", "with space/check points.db"])
def test_ready_when_the_sqlite_file_answers_read_only(client, tmp_path, monkeypatch, name):
    api, http = client
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    store = sqlite_store(path)
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(api, "checkpoints", store)
    response = http.get("/api/ready")
    assert response.status_code == 200 and response.json() == {"status": "ready"}
    assert path.stat().st_mtime_ns == before  # opened read-only: nothing written
    assert not os.path.exists(str(path) + "-journal")


def test_not_ready_when_the_file_is_missing_and_it_is_not_created(client, tmp_path, monkeypatch):
    api, http = client
    path = tmp_path / "missing.db"
    monkeypatch.setattr(api, "checkpoints", Checkpoints(saver=None, kind="sqlite", target=str(path)))
    response = http.get("/api/ready")
    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
    assert response.json()["code"] == "service_unavailable"
    assert not path.exists()


def test_not_ready_when_the_file_is_unreadable_or_not_a_database(client, tmp_path, monkeypatch):
    api, http = client
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a database file at all" * 100)
    monkeypatch.setattr(api, "checkpoints", Checkpoints(saver=None, kind="sqlite", target=str(garbage)))
    assert http.get("/api/ready").status_code == 503
    locked = tmp_path / "locked.db"
    sqlite_store(locked)
    locked.chmod(0)
    try:
        monkeypatch.setattr(api, "checkpoints", Checkpoints(saver=None, kind="sqlite", target=str(locked)))
        assert http.get("/api/ready").status_code == 503
    finally:
        locked.chmod(0o600)


def test_not_ready_while_draining(client, tmp_path, monkeypatch):
    api, http = client
    monkeypatch.setattr(api, "checkpoints", sqlite_store(tmp_path / "cp.db"))
    lifecycle.running.drain()
    response = http.get("/api/ready")
    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
    assert response.json() == api.DRAINING_BODY


def test_postgres_readiness_is_a_pool_query(client, monkeypatch):
    api, http = client
    calls = []
    store = Checkpoints(saver=None, kind="postgres", target="pg", pool=object())
    monkeypatch.setattr(store, "check_available", lambda: calls.append("pool"))
    monkeypatch.setattr(api, "checkpoints", store)
    assert http.get("/api/ready").status_code == 200 and calls == ["pool"]

    def down():
        raise DatabaseUnavailable("unreachable")

    monkeypatch.setattr(store, "check_available", down)
    assert http.get("/api/ready").status_code == 503


def test_health_stays_200_while_the_store_is_down(client, monkeypatch):
    api, http = client

    def down():
        raise DatabaseUnavailable("unreachable")

    store = Checkpoints(saver=None, kind="postgres", target="pg", pool=object())
    monkeypatch.setattr(store, "check_available", down)
    monkeypatch.setattr(store, "check_ready", down)
    monkeypatch.setattr(api, "checkpoints", store)
    assert http.get("/api/health").status_code == 200
    assert http.get("/api/ready").status_code == 503
