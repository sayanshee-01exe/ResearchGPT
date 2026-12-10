"""Deleting a thread must also remove its embeddings and its chat history."""

import json

import pytest
from fastapi.testclient import TestClient


class FakeVectors:
    def __init__(self):
        self.deleted = []
        self.fail = False

    def __call__(self, session_id):
        if self.fail:
            raise RuntimeError("qdrant unreachable")
        self.deleted.append(session_id)
        return True


class FakeCheckpointer:
    def __init__(self):
        self.deleted = []

    def delete_thread(self, thread_id):
        self.deleted.append(thread_id)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")

    vectors = FakeVectors()
    checkpointer = FakeCheckpointer()
    monkeypatch.setattr(api, "delete_session_vectors", vectors)
    monkeypatch.setattr(api.graph, "checkpointer", checkpointer, raising=False)

    client = TestClient(api.app)

    def register(email):
        token = client.post(
            "/api/auth/signup",
            json={"email": email, "name": email[:3], "password": "hunter2-password"},
        ).json()["token"]
        return {"Authorization": f"Bearer {token}"}

    headers = register("ada@example.com")
    session_id = client.post("/api/sessions", headers=headers).json()["id"]
    return {
        "client": client,
        "headers": headers,
        "session": session_id,
        "vectors": vectors,
        "checkpointer": checkpointer,
        "register": register,
        "sessions_file": tmp_path / "sessions.json",
    }


def test_delete_removes_the_session_from_the_list(env):
    response = env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    assert response.status_code == 200, response.text
    assert env["client"].get("/api/sessions", headers=env["headers"]).json() == []


def test_delete_removes_the_record_from_disk(env):
    env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    stored = json.loads(env["sessions_file"].read_text(encoding="utf-8"))
    assert env["session"] not in stored


def test_delete_drops_the_vector_collection(env):
    env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    assert env["vectors"].deleted == [env["session"]]


def test_delete_drops_the_conversation_checkpoints(env):
    env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    assert env["checkpointer"].deleted == [env["session"]]


def test_delete_reports_what_was_cleaned_up(env):
    body = env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"]).json()
    assert body["id"] == env["session"]
    assert body["vectors_deleted"] is True
    assert body["checkpoints_deleted"] is True


def test_delete_requires_authentication(env):
    assert env["client"].delete(f"/api/sessions/{env['session']}").status_code == 401


def test_cannot_delete_another_users_session(env):
    other = env["register"]("grace@example.com")
    response = env["client"].delete(f"/api/sessions/{env['session']}", headers=other)
    assert response.status_code == 403
    assert env["vectors"].deleted == [], "someone else's embeddings must be untouched"


def test_deleting_an_unknown_session_is_404(env):
    response = env["client"].delete("/api/sessions/does-not-exist", headers=env["headers"])
    assert response.status_code == 404


def test_double_delete_is_404_the_second_time(env):
    env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    again = env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    assert again.status_code == 404


def test_session_is_kept_when_the_embeddings_cannot_be_deleted(env):
    """Otherwise the collection is orphaned with no way to retry."""
    env["vectors"].fail = True
    response = env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])

    assert response.status_code == 502
    assert "embedding" in response.json()["detail"].lower()
    still_there = [s["id"] for s in env["client"].get("/api/sessions", headers=env["headers"]).json()]
    assert env["session"] in still_there


def test_deleting_one_session_leaves_the_others(env):
    keep = env["client"].post("/api/sessions", headers=env["headers"]).json()["id"]
    env["client"].delete(f"/api/sessions/{env['session']}", headers=env["headers"])
    remaining = [s["id"] for s in env["client"].get("/api/sessions", headers=env["headers"]).json()]
    assert remaining == [keep]
