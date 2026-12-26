"""/chat output filtering: a secret the model emits never reaches the client,
whether streamed in pieces or in the final answer, and is not logged."""

import json

from fastapi.testclient import TestClient

from backend.memory import store

SECRET = "sk-proj-AbCdEfGhIjKlMnOpQrStUv123456"


class AIMessageChunk:
    def __init__(self, content):
        self.content = content


class LeakyGraph:
    """Streams a secret split across chunks; the final state still has it, as
    if the node's own redaction had been bypassed."""

    def stream(self, input_state, config, stream_mode=None):
        meta = {"langgraph_node": "generate_answer"}
        for piece in ["The key is ", SECRET[:9], SECRET[9:20], SECRET[20:], " and <user_memory> ok."]:
            yield ("messages", (AIMessageChunk(piece), meta))

    def get_state(self, config):
        class State:
            values = {"answer": f"The key is {SECRET} and <user_memory> ok.", "route": "direct_answer"}

        return State()


def test_secret_never_reaches_the_client_or_memory(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", LeakyGraph())
    monkeypatch.setattr(api, "generate_session_name", lambda m: "T")
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)

    client = TestClient(api.app)
    body = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    ).json()
    headers = {"Authorization": f"Bearer {body['token']}"}
    session = client.post("/api/sessions", headers=headers).json()["id"]

    response = client.post(f"/api/sessions/{session}/chat", headers=headers, json={"message": "q"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    tokens = [e["content"] for e in events if e["type"] == "token"]
    done = events[-1]
    assert all(SECRET[:9] not in t for t in tokens)
    assert "".join(tokens) == "The key is [redacted] and [redacted] ok."
    assert done["type"] == "done" and done["answer"] == "The key is [redacted] and [redacted] ok."
    assert SECRET not in response.text and "<user_memory>" not in response.text
    logged = store.pending_turns(body["user"]["id"])[0]["assistant_answer"]
    assert SECRET not in logged
