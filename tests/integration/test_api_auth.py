"""Integration tests for the /api/auth endpoints."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    return TestClient(api.app)


SIGNUP = {"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}


def signup(client, **overrides):
    return client.post("/api/auth/signup", json={**SIGNUP, **overrides})


# ── Signup ───────────────────────────────────────────────────────────────────

def test_signup_returns_token_and_user(client):
    response = signup(client)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["token"]
    assert body["user"]["email"] == "ada@example.com"
    assert body["user"]["name"] == "Ada"


def test_signup_never_returns_password_hash(client):
    assert "password_hash" not in signup(client).text


def test_signup_rejects_duplicate_email(client):
    signup(client)
    duplicate = signup(client, name="Impostor")
    assert duplicate.status_code == 409
    assert "already" in duplicate.json()["detail"].lower()


def test_signup_duplicate_check_is_case_insensitive(client):
    signup(client)
    assert signup(client, email="ADA@EXAMPLE.COM").status_code == 409


def test_signup_rejects_invalid_email(client):
    assert signup(client, email="not-an-email").status_code == 422


def test_signup_rejects_short_password(client):
    assert signup(client, password="short").status_code == 422


def test_signup_rejects_password_over_72_bytes(client):
    """Must be a clean 422, not a 500 from bcrypt raising."""
    assert signup(client, password="a" * 73).status_code == 422


# ── Login ────────────────────────────────────────────────────────────────────

def test_login_returns_token(client):
    signup(client)
    response = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "hunter2-password"},
    )
    assert response.status_code == 200
    assert response.json()["token"]


def test_login_rejects_wrong_password(client):
    signup(client)
    response = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "wrong-password"},
    )
    assert response.status_code == 401


def test_login_rejects_unknown_email(client):
    response = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "hunter2-password"},
    )
    assert response.status_code == 401


def test_login_error_does_not_reveal_whether_email_exists(client):
    """Same message either way, so the endpoint is not a user enumeration oracle."""
    signup(client)
    wrong_password = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "wrong-password"},
    )
    unknown_email = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "hunter2-password"},
    )
    assert wrong_password.json()["detail"] == unknown_email.json()["detail"]


def test_login_with_overlong_password_is_401_not_500(client):
    signup(client)
    response = client.post(
        "/api/auth/login",
        json={"email": "ada@example.com", "password": "a" * 200},
    )
    assert response.status_code in (401, 422)


# ── /api/auth/me ─────────────────────────────────────────────────────────────

def test_me_returns_current_user(client):
    token = signup(client).json()["token"]
    response = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["email"] == "ada@example.com"
    assert "password_hash" not in response.text


def test_me_requires_a_token(client):
    assert client.get("/api/auth/me").status_code == 401


def test_me_rejects_invalid_token(client):
    response = client.get("/api/auth/me", headers={"Authorization": "Bearer garbage"})
    assert response.status_code == 401


def test_me_rejects_malformed_authorization_header(client):
    token = signup(client).json()["token"]
    response = client.get("/api/auth/me", headers={"Authorization": token})
    assert response.status_code == 401


def test_me_rejects_token_for_deleted_user(client):
    """A validly signed token for a user no longer on disk must not authenticate."""
    from backend import auth

    orphan = auth.make_token("no-such-user-id")
    response = client.get("/api/auth/me", headers={"Authorization": f"Bearer {orphan}"})
    assert response.status_code == 401
