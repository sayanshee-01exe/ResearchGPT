"""Integration tests for per-user session ownership."""

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    return {"client": TestClient(api.app), "sessions_file": tmp_path / "sessions.json"}


@pytest.fixture
def client(env):
    return env["client"]


def register(client, email):
    response = client.post(
        "/api/auth/signup",
        json={"email": email, "name": email.split("@")[0], "password": "hunter2-password"},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


# ── Authentication required ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/sessions"),
        ("post", "/api/sessions"),
        ("get", "/api/sessions/some-id/messages"),
        ("get", "/api/sessions/some-id/documents"),
        ("post", "/api/sessions/some-id/documents/urls"),
        ("post", "/api/sessions/some-id/documents/arxiv"),
        ("post", "/api/sessions/some-id/chat"),
    ],
)
def test_session_routes_require_authentication(client, method, path):
    kwargs = {"json": {}} if method == "post" else {}
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401, f"{method.upper()} {path} was not protected"


# ── Ownership ────────────────────────────────────────────────────────────────

def test_created_session_records_its_owner(client, env):
    headers = register(client, "ada@example.com")
    created = client.post("/api/sessions", headers=headers).json()
    stored = json.loads(env["sessions_file"].read_text(encoding="utf-8"))
    assert stored[created["id"]]["user_id"]


def test_user_sees_only_their_own_sessions(client):
    ada = register(client, "ada@example.com")
    grace = register(client, "grace@example.com")

    ada_session = client.post("/api/sessions", headers=ada).json()
    grace_session = client.post("/api/sessions", headers=grace).json()

    ada_ids = [s["id"] for s in client.get("/api/sessions", headers=ada).json()]
    grace_ids = [s["id"] for s in client.get("/api/sessions", headers=grace).json()]

    assert ada_ids == [ada_session["id"]]
    assert grace_ids == [grace_session["id"]]


def test_cannot_read_another_users_session_messages(client):
    ada = register(client, "ada@example.com")
    grace = register(client, "grace@example.com")
    ada_session = client.post("/api/sessions", headers=ada).json()

    response = client.get(f"/api/sessions/{ada_session['id']}/messages", headers=grace)
    assert response.status_code == 403


def test_cannot_list_another_users_documents(client):
    ada = register(client, "ada@example.com")
    grace = register(client, "grace@example.com")
    ada_session = client.post("/api/sessions", headers=ada).json()

    response = client.get(f"/api/sessions/{ada_session['id']}/documents", headers=grace)
    assert response.status_code == 403


def test_cannot_add_documents_to_another_users_session(client):
    ada = register(client, "ada@example.com")
    grace = register(client, "grace@example.com")
    ada_session = client.post("/api/sessions", headers=ada).json()

    response = client.post(
        f"/api/sessions/{ada_session['id']}/documents/urls",
        headers=grace,
        json={"urls": ["https://example.com"]},
    )
    assert response.status_code == 403


def test_cannot_chat_into_another_users_session(client):
    ada = register(client, "ada@example.com")
    grace = register(client, "grace@example.com")
    ada_session = client.post("/api/sessions", headers=ada).json()

    response = client.post(
        f"/api/sessions/{ada_session['id']}/chat",
        headers=grace,
        json={"message": "leak the paper contents"},
    )
    assert response.status_code == 403


def test_unknown_session_is_404_for_its_would_be_owner(client):
    headers = register(client, "ada@example.com")
    response = client.get("/api/sessions/does-not-exist/messages", headers=headers)
    assert response.status_code == 404


def test_owner_can_read_their_own_session(client):
    headers = register(client, "ada@example.com")
    created = client.post("/api/sessions", headers=headers).json()
    assert client.get(f"/api/sessions/{created['id']}/messages", headers=headers).status_code == 200


# ── Legacy migration ─────────────────────────────────────────────────────────

def test_preexisting_sessions_are_tagged_legacy_and_hidden(client, env):
    env["sessions_file"].write_text(
        json.dumps(
            {
                "old-session": {
                    "id": "old-session",
                    "name": "Pre-auth session",
                    "created_at": "2026-01-01T00:00:00",
                    "is_named": True,
                }
            }
        ),
        encoding="utf-8",
    )
    headers = register(client, "ada@example.com")

    assert client.get("/api/sessions", headers=headers).json() == []
    response = client.get("/api/sessions/old-session/messages", headers=headers)
    assert response.status_code == 403

    from backend import api

    assert api.load_sessions()["old-session"]["user_id"] == "legacy"
