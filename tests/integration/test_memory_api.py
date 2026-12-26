"""Memory endpoints, session-delete cleanup, and turn logging from /chat."""

import json

import pytest
from fastapi.testclient import TestClient

from backend.memory import store, vectors


class FakeCheckpointer:
    def delete_thread(self, thread_id):
        pass


class AnswerGraph:
    """Minimal stand-in for the compiled graph's stream/get_state."""

    def __init__(self):
        self.inputs = []

    def stream(self, input_state, config, stream_mode=None):
        self.inputs.append(input_state)
        return iter(())

    def get_state(self, config):
        class State:
            values = {
                "answer": "Here you go.",
                "route": "retrieve",
                "memory_debug": {"fact_ids": ["f1"], "episode_ids": [], "skills": ["compare_papers"]},
            }

        return State()


@pytest.fixture
def env(tmp_path, monkeypatch, fake_backends, seed):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "delete_session_vectors", lambda session_id: True)
    monkeypatch.setattr(api.graph, "checkpointer", FakeCheckpointer(), raising=False)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Named")
    # Never start real consolidation threads from these tests.
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)

    client = TestClient(api.app)

    def register(email):
        body = client.post(
            "/api/auth/signup",
            json={"email": email, "name": email[:3], "password": "hunter2-password"},
        ).json()
        return body["user"]["id"], {"Authorization": f"Bearer {body['token']}"}

    a_id, a_headers = register("ada@example.com")
    b_id, b_headers = register("bob@example.com")
    return {
        "api": api, "client": client, "seed": seed, "qdrant": fake_backends[0],
        "a": (a_id, a_headers), "b": (b_id, b_headers),
    }


def points(env, collection, user_id):
    try:
        return env["qdrant"].count(collection, count_filter=vectors._user_filter(user_id)).count
    except Exception:
        return 0


# ── Auth ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method, path", [
    ("get", "/api/memory"), ("delete", "/api/memory"), ("delete", "/api/memory/facts/x"),
])
def test_memory_endpoints_require_auth(env, method, path):
    assert getattr(env["client"], method)(path).status_code == 401


# ── GET / DELETE ─────────────────────────────────────────────────────────────

def test_get_lists_only_your_own_memory(env):
    (a, ah), (b, _) = env["a"], env["b"]
    env["seed"].fact(a, "Works on robotics.", category="field")
    env["seed"].fact(b, "Bob's secret interest.")
    env["seed"].episode(a, "a-1", "Explored SLAM papers.")

    body = env["client"].get("/api/memory", headers=ah).json()
    assert [f["fact"] for f in body["facts"]] == ["Works on robotics."]
    assert body["facts"][0]["category"] == "field" and body["facts"][0]["created_at"]
    assert body["facts"][0]["verification_status"] == "verified"
    assert [e["summary"] for e in body["episodes"]] == ["Explored SLAM papers."]


def test_delete_fact_is_scoped_to_owner(env):
    (a, ah), (b, bh) = env["a"], env["b"]
    fact_id = env["seed"].fact(a, "Works on robotics.")

    assert env["client"].delete(f"/api/memory/facts/{fact_id}", headers=bh).status_code == 404
    assert len(store.active_facts(a)) == 1

    assert env["client"].delete(f"/api/memory/facts/{fact_id}", headers=ah).status_code == 200
    assert store.active_facts(a) == []
    assert points(env, vectors.SEMANTIC_COLLECTION, a) == 0
    assert env["client"].delete(f"/api/memory/facts/{fact_id}", headers=ah).status_code == 404


def test_forget_everything(env):
    (a, ah), (b, _) = env["a"], env["b"]
    env["seed"].fact(a, "Works on robotics.")
    env["seed"].episode(a, "a-1", "Explored SLAM papers.")
    env["seed"].turns(a, "a-1", ["hello"])
    env["seed"].fact(b, "Bob keeps this.")

    assert env["client"].delete("/api/memory", headers=ah).status_code == 200
    assert store.active_facts(a) == [] and store.list_episodes(a) == [] and store.pending_turns(a) == []
    assert points(env, vectors.SEMANTIC_COLLECTION, a) == 0
    assert points(env, vectors.EPISODIC_COLLECTION, a) == 0
    assert len(store.active_facts(b)) == 1 and points(env, vectors.SEMANTIC_COLLECTION, b) == 1


# ── Session delete ───────────────────────────────────────────────────────────

def test_deleting_a_session_removes_its_memory(env):
    a, ah = env["a"]
    client = env["client"]
    doomed = client.post("/api/sessions", headers=ah).json()["id"]
    kept = client.post("/api/sessions", headers=ah).json()["id"]
    env["seed"].fact(a, "Learned in doomed session.", session_id=doomed)
    keep_fact = env["seed"].fact(a, "Learned elsewhere.", session_id=kept)
    env["seed"].episode(a, doomed, "Doomed summary.")
    env["seed"].episode(a, kept, "Kept summary.")
    env["seed"].turns(a, doomed, ["one", "two"])
    env["seed"].turns(a, kept, ["three"])

    response = client.delete(f"/api/sessions/{doomed}", headers=ah)
    assert response.status_code == 200 and response.json()["memory_deleted"] is True

    assert [f["id"] for f in store.active_facts(a)] == [keep_fact]
    assert [e["session_id"] for e in store.list_episodes(a)] == [kept]
    assert {t["session_id"] for t in store.pending_turns(a)} == {kept}
    assert points(env, vectors.SEMANTIC_COLLECTION, a) == 1
    assert points(env, vectors.EPISODIC_COLLECTION, a) == 1


def test_a_memory_failure_keeps_the_deleted_chat_marked_and_hidden(env, monkeypatch):
    """B3: a partial delete is a failed delete; the chat stays hidden and
    marked, and maintenance retries its cleanup."""
    _, ah = env["a"]
    session_id = env["client"].post("/api/sessions", headers=ah).json()["id"]

    def boom(user_id, session_id):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(env["api"], "forget_session", boom)
    response = env["client"].delete(f"/api/sessions/{session_id}", headers=ah)
    assert response.status_code == 502
    assert response.json()["detail"] == env["api"].DELETE_INCOMPLETE
    assert env["client"].get("/api/sessions", headers=ah).json() == []
    assert env["api"].load_sessions()[session_id]["status"] == "deleting"


# ── Turn logging ─────────────────────────────────────────────────────────────

def chat(env, headers, session_id, message="Compare these papers"):
    events = []
    with env["client"].stream(
        "POST", f"/api/sessions/{session_id}/chat", headers=headers, json={"message": message}
    ) as response:
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_chat_logs_the_turn_and_resets_memory_state(env, monkeypatch):
    a, ah = env["a"]
    graph = AnswerGraph()
    monkeypatch.setattr(env["api"], "graph", graph)
    session_id = env["client"].post("/api/sessions", headers=ah).json()["id"]

    before = store.now_iso()
    events = chat(env, ah, session_id, "I study SLAM, email me at ada@example.com")

    sent = graph.inputs[0]
    assert (sent["user_id"], sent["memory_context"], sent["memory_debug"], sent["memory_hint"]) == (
        a, "", {}, ""
    )
    done = events[-1]
    assert done["graph_state"]["memory_debug"]["skills"] == ["compare_papers"]
    [turn] = store.pending_turns(a)
    assert turn["session_id"] == session_id and turn["route"] == "retrieve"
    assert turn["assistant_answer"] == "Here you go."
    assert "ada@example.com" not in turn["user_message"]
    # The statement time is when the message arrived, before the answer was logged.
    assert before <= turn["message_at"] <= turn["created_at"]


def test_chat_does_not_log_when_memory_disabled(env, monkeypatch):
    from backend import memory

    a, ah = env["a"]
    monkeypatch.setattr(env["api"], "graph", AnswerGraph())
    monkeypatch.setattr(memory, "MEMORY_ENABLED", False)
    session_id = env["client"].post("/api/sessions", headers=ah).json()["id"]
    chat(env, ah, session_id)
    assert store.pending_turns(a) == []


def test_btw_never_logs(env, monkeypatch):
    a, ah = env["a"]
    monkeypatch.setattr(env["api"], "handle_btw", lambda query: iter(["side answer"]))
    with env["client"].stream("POST", "/api/btw", headers=ah, json={"message": "I study SLAM"}) as r:
        list(r.iter_lines())
    assert store.pending_turns(a) == []
