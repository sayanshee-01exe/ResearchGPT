"""The streamed answer must not contain the text twice.

LangGraph's "messages" stream emits incremental AIMessageChunks *and* the
completed AIMessage for the same LLM call. Appending both concatenated the
whole answer onto itself.
"""

import json

import pytest
from fastapi.testclient import TestClient


class AIMessageChunk:
    def __init__(self, content):
        self.content = content


class AIMessage:
    def __init__(self, content):
        self.content = content


class StreamingThenCompleteGraph:
    """Streams three chunks, then repeats the whole thing as a complete message."""

    def stream(self, input_state, config, stream_mode=None):
        meta = {"langgraph_node": "generate_answer"}
        yield ("debug", {"type": "task", "payload": {"name": "generate_answer"}})
        for piece in ["The answer ", "is forty ", "two."]:
            yield ("messages", (AIMessageChunk(piece), meta))
        yield ("messages", (AIMessage("The answer is forty two."), meta))

    def get_state(self, config):
        class State:
            values = {"answer": "The answer is forty two."}

        return State()


class CompleteOnlyGraph:
    """Some paths never stream — the answer must still come through once."""

    def stream(self, input_state, config, stream_mode=None):
        yield ("messages", (AIMessage("Only a complete message."), {"langgraph_node": "generate_answer"}))

    def get_state(self, config):
        class State:
            values = {"answer": "Only a complete message."}

        return State()


def make_client(tmp_path, monkeypatch, graph):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "generate_session_name", lambda m: "T")

    client = TestClient(api.app)
    token = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    session_id = client.post("/api/sessions", headers=headers).json()["id"]
    return client, headers, session_id


def collect(client, headers, session_id):
    events = []
    with client.stream(
        "POST", f"/api/sessions/{session_id}/chat", headers=headers, json={"message": "q"}
    ) as response:
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_streamed_answer_is_not_doubled(tmp_path, monkeypatch):
    client, headers, sid = make_client(tmp_path, monkeypatch, StreamingThenCompleteGraph())
    events = collect(client, headers, sid)

    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert streamed == "The answer is forty two."


def test_done_event_is_not_doubled(tmp_path, monkeypatch):
    client, headers, sid = make_client(tmp_path, monkeypatch, StreamingThenCompleteGraph())
    done = [e for e in collect(client, headers, sid) if e["type"] == "done"][0]
    assert done["answer"] == "The answer is forty two."
    assert done["answer"].count("The answer") == 1


def test_a_complete_message_alone_still_produces_the_answer(tmp_path, monkeypatch):
    """Guard against fixing the doubling by dropping complete messages entirely."""
    client, headers, sid = make_client(tmp_path, monkeypatch, CompleteOnlyGraph())
    events = collect(client, headers, sid)

    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    done = [e for e in events if e["type"] == "done"][0]
    assert streamed == "Only a complete message."
    assert done["answer"] == "Only a complete message."
