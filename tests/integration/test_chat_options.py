"""The chat endpoint must thread Deep and Corpus through to the graph."""

import pytest
from fastapi.testclient import TestClient


class FakeGraph:
    """Captures the state the API hands to LangGraph."""

    def __init__(self):
        self.captured = None

    def stream(self, input_state, config, stream_mode=None):
        self.captured = input_state
        return iter(())

    def get_state(self, config):
        class State:
            values = {"answer": "stubbed"}

        return State()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    fake = FakeGraph()
    monkeypatch.setattr(api, "graph", fake)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Named")

    client = TestClient(api.app)
    response = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    )
    headers = {"Authorization": f"Bearer {response.json()['token']}"}
    session_id = client.post("/api/sessions", headers=headers).json()["id"]
    return {"client": client, "headers": headers, "session": session_id, "graph": fake}


def send(env, body):
    with env["client"].stream(
        "POST",
        f"/api/sessions/{env['session']}/chat",
        headers=env["headers"],
        json=body,
    ) as response:
        assert response.status_code == 200
        for _ in response.iter_lines():
            pass
    return env["graph"].captured


def test_deep_and_corpus_reach_the_graph(env):
    captured = send(env, {"message": "what is attention?", "deep": True, "corpus": ["Paper A"]})
    assert captured["deep"] is True
    assert captured["corpus"] == ["Paper A"]


def test_defaults_preserve_pre_existing_behaviour(env):
    """Omitting the new fields must behave exactly as before they existed."""
    captured = send(env, {"message": "what is attention?"})
    assert captured["deep"] is False
    assert captured["corpus"] == []


def test_corpus_entries_must_be_strings(env):
    response = env["client"].post(
        f"/api/sessions/{env['session']}/chat",
        headers=env["headers"],
        json={"message": "hi", "corpus": [{"not": "a string"}]},
    )
    assert response.status_code == 422


def test_corpus_list_is_length_limited(env):
    response = env["client"].post(
        f"/api/sessions/{env['session']}/chat",
        headers=env["headers"],
        json={"message": "hi", "corpus": [f"paper-{i}" for i in range(500)]},
    )
    assert response.status_code == 422
