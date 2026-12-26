"""The chat stream should report which graph node is running.

Answers take 10-20s because the graph makes several sequential LLM calls; the
client needs progress to distinguish "working" from "hung".
"""

import json

import pytest
from fastapi.testclient import TestClient


class StagedGraph:
    """Mimics LangGraph's ["debug", "messages"] multi-mode stream."""

    def stream(self, input_state, config, stream_mode=None):
        yield ("debug", {"type": "checkpoint", "payload": {}})
        yield ("debug", {"type": "task", "payload": {"name": "router"}})
        yield ("debug", {"type": "task_result", "payload": {"name": "router"}})
        yield ("debug", {"type": "task", "payload": {"name": "retrieval"}})
        yield ("debug", {"type": "task", "payload": {"name": "generate_answer"}})

        class Chunk:
            content = "Because "

        yield ("messages", (Chunk(), {"langgraph_node": "generate_answer"}))

        class Ignored:
            content = "internal reasoning"

        yield ("messages", (Ignored(), {"langgraph_node": "router"}))

    def get_state(self, config):
        class State:
            values = {"answer": "Because reasons."}

        return State()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", StagedGraph())
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Timing Test")

    client = TestClient(api.app)
    token = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    session_id = client.post("/api/sessions", headers=headers).json()["id"]
    return {"client": client, "headers": headers, "session": session_id}


def events(env):
    collected = []
    with env["client"].stream(
        "POST",
        f"/api/sessions/{env['session']}/chat",
        headers=env["headers"],
        json={"message": "why?"},
    ) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data: "):
                collected.append(json.loads(line[6:]))
    return collected


def test_stage_events_are_emitted_for_each_node(env):
    stages = [e for e in events(env) if e["type"] == "stage"]
    assert [s["node"] for s in stages] == ["router", "retrieval", "generate_answer"]


def test_stage_events_carry_a_human_readable_label(env):
    stages = [e for e in events(env) if e["type"] == "stage"]
    assert all(s["label"] and not s["label"].startswith("_") for s in stages)
    assert "search" in next(s["label"] for s in stages if s["node"] == "retrieval").lower()


def test_task_result_and_checkpoint_events_are_not_forwarded(env):
    """Only one stage per node — no duplicates from task_result."""
    stages = [e for e in events(env) if e["type"] == "stage"]
    assert len(stages) == len({s["node"] for s in stages})


def test_tokens_still_stream_and_only_from_generate_answer(env):
    tokens = [e for e in events(env) if e["type"] == "token"]
    assert "".join(t["content"] for t in tokens) == "Because "


def test_done_event_still_closes_the_stream(env):
    done = [e for e in events(env) if e["type"] == "done"]
    assert len(done) == 1
    # The final answer comes from the graph state, which has been through the
    # citation check and redaction, not from the raw streamed tokens.
    assert done[0]["answer"] == "Because reasons."
