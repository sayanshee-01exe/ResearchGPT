"""The Postgres checkpointer against a real, local Postgres (opt-in):

    docker compose -f docker-compose.dev.yml up -d
    TEST_DATABASE_URL=postgresql://papeer:papeer-local-only@127.0.0.1:54329/papeer_test \\
        uv run --offline python -m pytest -m postgres

Each test works in its own schema (the pg_url fixture), dropped afterwards.
"""

import json
import threading
import uuid
from datetime import datetime, timedelta, timezone

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from backend import maintenance, memory, rag_graph, sessions_store
from backend.checkpointer import make_checkpointer
from backend.models import RelevancyDecision, RouterDecision
from backend.recovery import INTERRUPTED_TEXT

pytestmark = pytest.mark.postgres

TABLES = {
    "checkpoint_migrations": ["v"],
    "checkpoints": ["thread_id", "checkpoint_ns", "checkpoint_id", "parent_checkpoint_id", "type", "checkpoint", "metadata"],
    "checkpoint_blobs": ["thread_id", "checkpoint_ns", "channel", "version", "type", "blob"],
    "checkpoint_writes": ["thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx", "channel", "type", "blob", "task_path"],
}


def columns(url):
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            "SELECT table_name, column_name FROM information_schema.columns"
            " WHERE table_schema = current_schema() ORDER BY table_name, ordinal_position"
        ).fetchall()
    found = {}
    for table, column in rows:
        found.setdefault(table, []).append(column)
    return found


def thread_rows(url, thread_id):
    with psycopg.connect(url) as conn:
        return {
            table: conn.execute(f"SELECT count(*) FROM {table} WHERE thread_id = %s", (thread_id,)).fetchone()[0]
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
        }


def test_setup_creates_exactly_the_expected_tables(pg_url):
    store = make_checkpointer(sqlite_path="unused.db", url=pg_url)
    try:
        assert columns(pg_url) == TABLES
        store.check_available()
    finally:
        store.close()


def test_two_workers_running_setup_at_once_both_start(pg_url):
    stores, errors = [], []

    def start():
        try:
            stores.append(make_checkpointer(sqlite_path="unused.db", url=pg_url))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    workers = [threading.Thread(target=start) for _ in range(2)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    for store in stores:
        store.close()
    assert errors == [] and len(stores) == 2
    assert columns(pg_url) == TABLES


def test_an_unreachable_database_stops_startup_clearly(pg_url):
    with pytest.raises(RuntimeError) as info:
        make_checkpointer(sqlite_path="unused.db", url="postgresql://papeer:not-this@127.0.0.1:1/papeer_test")
    assert "DATABASE_URL is set but Postgres at 127.0.0.1:1/papeer_test cannot be used" in str(info.value)
    assert "not-this" not in str(info.value)


# ── Through the API, real graph, stubbed models ──────────────────────────────

class Agent:
    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="I have enough context.")
        return AIMessage(content="", tool_calls=[{
            "name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 2}, "id": uuid.uuid4().hex}])


class Model:
    def __init__(self):
        self.calls = 0
        self.explode_on = None

    def invoke(self, messages):
        self.calls += 1
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten")
        if self.explode_on and self.explode_on in messages[-1]["content"]:
            raise RuntimeError("upstream 500 from the model provider")
        return AIMessage(content=f"Answer {self.calls}. [Source: Paper A]")


@pytest.fixture
def env(pg_url, tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    store = make_checkpointer(sqlite_path="unused.db", url=pg_url)
    graph = rag_graph.build_graph(checkpointer=store.saver)
    model = Model()
    monkeypatch.setattr(rag_graph, "retrieval_llm", Agent())
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", Agent())
    monkeypatch.setattr(rag_graph, "llm", model)
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {
        "invoke": staticmethod(lambda m: RelevancyDecision(is_relevant=True, reason="stub"))})())
    monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {
        "invoke": staticmethod(lambda q: RouterDecision(route="retrieve"))})())
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: [
        Document(page_content="chunk text", metadata={"title": "Paper A", "retrieval_score": 0.9})])
    monkeypatch.setattr(rag_graph, "recall", lambda *a, **k: ("", {}, ""))
    monkeypatch.setattr(memory, "MEMORY_ENABLED", True)
    monkeypatch.setattr(api, "log_turn", lambda *a, **k: None)
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "checkpoints", store)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Postgres Test")

    client = TestClient(api.app)
    token = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    class Env:
        pass

    env = Env()
    env.url, env.graph, env.model, env.sessions = pg_url, graph, model, tmp_path / "sessions.json"

    def new_chat():
        return client.post("/api/sessions", headers=headers).json()["id"]

    def chat(sid, message):
        response = client.post(f"/api/sessions/{sid}/chat", headers=headers, json={"message": message})
        assert response.status_code == 200, response.text
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def shown(sid):
        response = client.get(f"/api/sessions/{sid}/messages", headers=headers)
        assert response.status_code == 200
        return [m["content"] for m in response.json()]

    env.new_chat, env.chat, env.shown = new_chat, chat, shown
    yield env
    store.close()


def test_a_chat_is_stored_in_postgres(env):
    sid = env.new_chat()
    assert env.chat(sid, "which options are compared?")[-1]["type"] == "done"
    assert env.chat(sid, "what is Beta?")[-1]["type"] == "done"
    shown = env.shown(sid)
    assert shown[::2] == ["which options are compared?", "what is Beta?"]
    rows = thread_rows(env.url, sid)
    assert rows["checkpoints"] > 0 and rows["checkpoint_blobs"] > 0  # the messages live in blobs


def test_a_chat_without_a_postgres_checkpoint_starts_empty_and_works(env):
    """sessions.json still lists chats from the SQLite days; Postgres starts fresh."""
    sid = env.new_chat()
    assert thread_rows(env.url, sid)["checkpoints"] == 0
    assert env.shown(sid) == []
    assert env.chat(sid, "hello again")[-1]["type"] == "done"
    assert env.shown(sid)[0] == "hello again"


def test_an_interrupted_turn_is_repaired_on_postgres(env):
    sid = env.new_chat()
    env.chat(sid, "which options are compared?")
    env.model.explode_on = "what is Beta?"
    assert env.chat(sid, "what is Beta?")[-1]["type"] == "error"
    assert env.graph.get_state({"configurable": {"thread_id": sid}}).next  # stopped midway

    env.model.explode_on = None
    assert env.chat(sid, "what is Alpha?")[-1]["type"] == "done"
    shown = env.shown(sid)
    assert shown[::2] == ["which options are compared?", "what is Beta?", "what is Alpha?"]
    assert shown[3] == INTERRUPTED_TEXT


def test_expiry_removes_every_row_of_the_thread_and_nothing_else(env):
    idle, active = env.new_chat(), env.new_chat()
    env.chat(idle, "which options are compared?")
    env.chat(active, "what is Beta?")
    now = datetime.now(timezone.utc)
    sessions_store.update(env.sessions, lambda s: s[idle].__setitem__("last_active", (now - timedelta(days=40)).isoformat()))
    before_active = thread_rows(env.url, active)

    dry = maintenance.expire_on_postgres(
        env.url, env.sessions, ttl_days=30, now=now, apply=False, connect=psycopg.connect,
        delete_vectors=lambda sid: True, forget_memory_for=lambda *a: None,
    )
    assert [(r.thread_id, r.status) for r in dry] == [(idle, "would_expire")] and dry[0].rows > 0 and dry[0].bytes > 0
    assert thread_rows(env.url, idle)["checkpoints"] > 0  # the dry run changed nothing

    results = maintenance.expire_on_postgres(
        env.url, env.sessions, ttl_days=30, now=now, apply=True, connect=psycopg.connect,
        delete_vectors=lambda sid: True, forget_memory_for=lambda *a: None,
    )
    assert [(r.thread_id, r.status) for r in results] == [(idle, "expired")]
    assert thread_rows(env.url, idle) == {"checkpoints": 0, "checkpoint_blobs": 0, "checkpoint_writes": 0}
    assert thread_rows(env.url, active) == before_active
    assert set(sessions_store.load(env.sessions)) == {active}
