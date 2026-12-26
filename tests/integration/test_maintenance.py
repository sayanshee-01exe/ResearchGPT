"""python -m backend.maintenance: checkpoint pruning and chat expiry.

Everything runs on temporary files: a SqliteSaver database, a sessions.json,
an in-memory Qdrant or a recording fake, and a fixed clock.
"""

import hashlib
import json
import logging
import multiprocessing
import operator
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Annotated, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from backend import maintenance, memory, rag_graph, sessions_store
from backend.memory import store as memory_store
from backend.models import RelevancyDecision, RouterDecision
from backend.recovery import INTERRUPTED_TEXT
from backend.thread_lock import InProcessThreadLock, thread_locks

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
TTL = 30
SECRET = "sk-proj-" + "Z9" * 24


def ago(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat()


# ── A small graph that makes real SqliteSaver checkpoints ────────────────────

class Small(TypedDict):
    items: Annotated[list, operator.add]


def small_graph(path):
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    fail = {"on": False}

    def b(state):
        if fail["on"]:
            raise RuntimeError("node b failed")
        return {"items": ["b"]}

    graph = StateGraph(Small)
    graph.add_node("a", lambda state: {"items": ["a"]})
    graph.add_node("b", b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    return graph.compile(checkpointer=saver), fail


def run_turns(graph, thread_id, turns):
    for _ in range(turns):
        graph.invoke({"items": ["q"]}, {"configurable": {"thread_id": thread_id}})


@pytest.fixture
def db(tmp_path):
    """Two threads with three turns each; t2's last turn crashed in node b."""
    path = tmp_path / "checkpoints.db"
    graph, fail = small_graph(path)
    run_turns(graph, "t1", 3)
    run_turns(graph, "t2", 2)
    fail["on"] = True
    with pytest.raises(RuntimeError):
        run_turns(graph, "t2", 1)
    fail["on"] = False
    graph.checkpointer.conn.close()
    return path


def rows(path):
    with closing(sqlite3.connect(path)) as c:
        cps = c.execute("SELECT thread_id, checkpoint_id, checkpoint, metadata FROM checkpoints").fetchall()
        ws = c.execute("SELECT thread_id, checkpoint_id, task_id, idx, channel, value FROM writes").fetchall()
    return cps, ws


def size(value) -> int:
    return 0 if value is None else len(value)


def state_of(path, thread_id):
    graph, _ = small_graph(path)
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        return snapshot.values, snapshot.next, [t.error for t in snapshot.tasks]
    finally:
        graph.checkpointer.conn.close()


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── Schema guard ─────────────────────────────────────────────────────────────

def test_the_installed_saver_creates_exactly_the_expected_schema(db):
    with closing(sqlite3.connect(db)) as conn:
        maintenance.check_schema(conn)  # does not raise
        for table, columns in maintenance.SCHEMA.items():
            assert [r[1] for r in conn.execute(f"PRAGMA table_info({table})")] == columns


def test_a_changed_schema_is_refused(tmp_path, monkeypatch, capsys):
    path = tmp_path / "checkpoints.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_id TEXT, blob BLOB)")
        conn.execute("CREATE TABLE writes (thread_id TEXT)")
        conn.commit()
        with pytest.raises(maintenance.SchemaMismatch):
            maintenance.check_schema(conn)
    before = sha(path)
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(path))
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(tmp_path / "sessions.json"))
    assert maintenance.main(["--prune-checkpoints", "--apply"], now=NOW) == 1
    assert "refusing to run" in capsys.readouterr().out
    assert sha(path) == before


# ── Pruning ──────────────────────────────────────────────────────────────────

def test_pruning_keeps_only_the_latest_checkpoint_and_its_writes(db):
    cps, ws = rows(db)
    latest = {t: max(cid for tid, cid, *_ in cps if tid == t) for t in ("t1", "t2")}
    assert all(sum(1 for r in cps if r[0] == t) > 2 for t in latest)
    old_cps = [r for r in cps if r[1] < latest[r[0]]]
    old_ws = [r for r in ws if r[1] < latest[r[0]]]
    kept_ws = sorted(r for r in ws if r[1] == latest[r[0]])
    assert any(r[0] == "t2" and r[4] == "__error__" for r in kept_ws)  # the crash's write is on the latest
    expected = {
        t: (
            sum(1 for r in old_cps if r[0] == t) + sum(1 for r in old_ws if r[0] == t),
            sum(size(r[2]) + size(r[3]) for r in old_cps if r[0] == t) + sum(size(r[5]) for r in old_ws if r[0] == t),
        )
        for t in latest
    }
    states = {t: state_of(db, t) for t in latest}

    with closing(maintenance.connect(db, apply=True)) as conn:
        results = maintenance.prune_checkpoints(conn, apply=True)

    assert {r.thread_id: (r.status, r.rows, r.bytes) for r in results} == {
        t: ("pruned", *expected[t]) for t in latest
    }
    cps_after, ws_after = rows(db)
    assert sorted((r[0], r[1]) for r in cps_after) == sorted(latest.items())
    assert sorted(ws_after) == kept_ws
    assert {t: state_of(db, t) for t in latest} == states
    assert states["t2"][1] == ("b",)  # still waiting to redo the crashed node

    with closing(maintenance.connect(db, apply=True)) as conn:
        assert maintenance.prune_checkpoints(conn, apply=True) == []  # nothing left to prune


def test_a_thread_with_one_checkpoint_is_left_alone(tmp_path):
    path = tmp_path / "checkpoints.db"
    graph, _ = small_graph(path)
    graph.update_state({"configurable": {"thread_id": "solo"}}, {"items": ["x"]}, as_node="b")
    graph.checkpointer.conn.close()
    before = rows(path)
    with closing(maintenance.connect(path, apply=True)) as conn:
        assert maintenance.prune_checkpoints(conn, apply=True) == []
    assert rows(path) == before


def test_a_dry_run_reports_and_changes_nothing(db):
    before = sha(db), rows(db)
    # A writable connection, so only apply=False keeps the rows (the command also opens it read-only).
    with closing(maintenance.connect(db, apply=True)) as conn:
        results = maintenance.prune_checkpoints(conn, apply=False)
    assert {r.status for r in results} == {"would_prune"} and all(r.rows and r.bytes for r in results)
    assert (sha(db), rows(db)) == before


def test_a_read_only_connection_cannot_write(db):
    with closing(maintenance.connect(db, apply=False)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM writes")


def test_a_missing_database_is_never_created(tmp_path):
    for apply in (False, True):
        assert maintenance.connect(tmp_path / "nope.db", apply=apply) is None
    assert not (tmp_path / "nope.db").exists()


# ── Busy threads ─────────────────────────────────────────────────────────────

def test_a_busy_thread_is_skipped_and_its_lock_left_alone(db):
    token = thread_locks.acquire("t1")
    t1_before = [r for r in rows(db)[0] if r[0] == "t1"]

    with closing(maintenance.connect(db, apply=True)) as conn:
        results = maintenance.prune_checkpoints(conn, apply=True)

    assert {r.thread_id: r.status for r in results} == {"t1": "skipped_busy", "t2": "pruned"}
    assert [r for r in rows(db)[0] if r[0] == "t1"] == t1_before
    assert thread_locks.is_busy("t1")  # the holder's token still holds
    thread_locks.release("t1", "stale-token")  # a stale release does nothing
    assert thread_locks.is_busy("t1")
    thread_locks.release("t1", token)
    assert not thread_locks.is_busy("t1") and not thread_locks.is_busy("t2")  # maintenance left no lock


def test_one_failing_thread_does_not_stop_the_others(db, caplog):
    class Flaky:
        """Lets t1's transaction fail on its first statement."""

        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, *args):
            if args and args[0] and args[0][0] == "t1" and sql.startswith("SELECT MAX"):
                raise sqlite3.OperationalError(f"disk I/O error near {SECRET}")
            return self.conn.execute(sql, *args)

        @property
        def in_transaction(self):
            return self.conn.in_transaction

    caplog.set_level(logging.ERROR, logger="backend.maintenance")
    with closing(maintenance.connect(db, apply=True)) as conn:
        results = maintenance.prune_checkpoints(Flaky(conn), apply=True)
        assert not conn.in_transaction  # rolled back
    assert {r.thread_id: r.status for r in results} == {"t1": "failed", "t2": "pruned"}
    assert "OperationalError" in caplog.text and SECRET not in caplog.text
    assert SECRET not in results[0].detail
    assert not thread_locks.is_busy("t1")


# ── Expiry ───────────────────────────────────────────────────────────────────

class FakeVectors:
    def __init__(self, fail=(), gate=None):
        self.calls = []
        self.fail = set(fail)
        self.gate = gate
        self.entered = threading.Event()

    def __call__(self, session_id):
        self.calls.append(session_id)
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        if session_id in self.fail:
            raise RuntimeError(f"Qdrant refused the delete: api-key {SECRET}")
        return True


def forbid(*args):
    raise AssertionError(f"memory must not be forgotten: {args}")


def write_sessions(path, records):
    path.write_text(json.dumps({sid: {"id": sid, "name": sid, **r} for sid, r in records.items()}), encoding="utf-8")


@pytest.fixture
def chats(tmp_path):
    """A checkpoint database and sessions.json; every chat has checkpoints."""
    db_path = tmp_path / "checkpoints.db"
    sessions_path = tmp_path / "sessions.json"
    graph, _ = small_graph(db_path)

    def make(records):
        for sid in records:
            run_turns(graph, sid, 1)
        write_sessions(sessions_path, records)

    yield db_path, sessions_path, make
    graph.checkpointer.conn.close()


def thread_rows(db_path, thread_id):
    with closing(sqlite3.connect(db_path)) as c:
        return c.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (thread_id,)).fetchone()[0]


def expire(db_path, sessions_path, *, ttl=TTL, apply=True, **kwargs):
    kwargs.setdefault("forget_memory_for", forbid)
    with closing(maintenance.connect(db_path, apply=apply)) as conn:
        return maintenance.expire_chats(sessions_path, ttl_days=ttl, now=NOW, apply=apply, conn=conn, **kwargs)


def by_id(results):
    return {r.thread_id: r.status for r in results}


def test_idle_chats_expire_and_active_ones_never_do(chats):
    db_path, sessions_path, make = chats
    make({
        "active": {"user_id": "u", "last_active": ago(1), "created_at": "2020-01-01T00:00:00"},
        "idle": {"user_id": "u", "last_active": ago(TTL + 1)},
        "old-created": {"user_id": "u", "created_at": (NOW - timedelta(days=TTL + 5)).astimezone().replace(tzinfo=None).isoformat()},
        "new-created": {"user_id": "u", "created_at": (NOW - timedelta(days=2)).astimezone().replace(tzinfo=None).isoformat()},
        "no-dates": {"user_id": "u"},
    })
    memory_store.log_turn("u", "idle", "what is RAG?", "Retrieval-augmented generation.", "retrieve")
    vectors = FakeVectors()

    results = expire(db_path, sessions_path, delete_vectors=vectors)

    assert by_id(results) == {"idle": "expired", "old-created": "expired"}
    assert sorted(vectors.calls) == ["idle", "old-created"]
    assert set(sessions_store.load(sessions_path)) == {"active", "new-created", "no-dates"}
    assert thread_rows(db_path, "idle") == thread_rows(db_path, "old-created") == 0
    assert thread_rows(db_path, "active") > 0
    assert [t["session_id"] for t in memory_store.pending_turns("u")] == ["idle"]  # memory kept
    assert all(r.rows > 0 and r.bytes > 0 for r in results)


def test_ttl_zero_expires_nothing(chats):
    db_path, sessions_path, make = chats
    make({"ancient": {"user_id": "u", "last_active": ago(3650)}})
    vectors = FakeVectors()
    assert expire(db_path, sessions_path, ttl=0, delete_vectors=vectors) == []
    assert vectors.calls == [] and "ancient" in sessions_store.load(sessions_path)


def test_a_chat_whose_last_active_changed_is_skipped(chats):
    """The API touched the chat after expiry read sessions.json."""
    db_path, sessions_path, make = chats
    make({"idle": {"user_id": "u", "last_active": ago(TTL + 1)}})

    class TouchedMeanwhile(InProcessThreadLock):
        def acquire(self, sid):
            sessions_store.touch(sessions_path, sid, NOW.isoformat())
            return super().acquire(sid)

    vectors = FakeVectors()
    results = expire(db_path, sessions_path, delete_vectors=vectors, locks=TouchedMeanwhile())

    assert by_id(results) == {"idle": "skipped_changed"}
    assert vectors.calls == []
    record = sessions_store.load(sessions_path)["idle"]
    assert record["last_active"] == NOW.isoformat() and "status" not in record
    assert thread_rows(db_path, "idle") > 0


def test_a_busy_chat_is_skipped(chats):
    db_path, sessions_path, make = chats
    make({"idle": {"user_id": "u", "last_active": ago(TTL + 1)}})
    token = thread_locks.acquire("idle")
    vectors = FakeVectors()
    assert by_id(expire(db_path, sessions_path, delete_vectors=vectors)) == {"idle": "skipped_busy"}
    assert vectors.calls == [] and "status" not in sessions_store.load(sessions_path)["idle"]
    assert thread_locks.is_busy("idle")
    thread_locks.release("idle", token)


def test_a_failed_papers_delete_keeps_the_chat_marked_and_a_rerun_finishes_it(chats, caplog):
    """B3: a partial cleanup is a failure; the mark stays (the chat is
    hidden), the others go on, and the next run finishes it idempotently."""
    db_path, sessions_path, make = chats
    make({sid: {"user_id": "u", "last_active": ago(TTL + 1)} for sid in ("a", "b", "c")})
    caplog.set_level(logging.ERROR)
    results = expire(db_path, sessions_path, delete_vectors=FakeVectors(fail={"b"}))

    assert by_id(results) == {"a": "expired", "b": "failed", "c": "expired"}
    assert [r.detail for r in results if r.thread_id == "b"] == ["failed: papers"]
    sessions = sessions_store.load(sessions_path)
    assert set(sessions) == {"b"} and sessions["b"]["status"] == sessions_store.EXPIRING  # mark kept
    assert "delete of session b left marked (expiring): failed parts papers" in caplog.text
    assert "RuntimeError" in caplog.text and SECRET not in caplog.text
    assert SECRET not in maintenance.summary(results) and "failed 1" in maintenance.summary(results)
    assert not any(thread_locks.is_busy(s) for s in "abc")

    vectors = FakeVectors()
    again = expire(db_path, sessions_path, delete_vectors=vectors)
    assert by_id(again) == {"b": "finished_interrupted"}
    assert sessions_store.load(sessions_path) == {} and thread_rows(db_path, "b") == 0


def test_a_dry_run_lists_expiry_without_touching_anything(chats, fake_backends):
    qdrant, _ = fake_backends
    db_path, sessions_path, make = chats
    make({
        "idle": {"user_id": "u", "last_active": ago(TTL + 3)},
        "half-expired": {"user_id": "u", "status": sessions_store.EXPIRING, "last_active": ago(1)},
    })
    from backend import vector_store
    from qdrant_client.models import Distance, VectorParams

    qdrant.create_collection(vector_store.get_collection_name("idle"), vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    before = sha(db_path), sessions_path.read_bytes()
    vectors = FakeVectors()

    with closing(maintenance.connect(db_path, apply=True)) as conn:  # writable: only apply=False protects it
        results = maintenance.expire_chats(
            sessions_path, ttl_days=TTL, now=NOW, apply=False, conn=conn,
            delete_vectors=vectors, forget_memory_for=forbid,
        )

    assert by_id(results) == {"half-expired": "would_finish", "idle": "would_expire"}
    idle = next(r for r in results if r.thread_id == "idle")
    assert idle.rows > 0 and idle.bytes > 0 and "idle 33 d" in idle.detail
    assert (sha(db_path), sessions_path.read_bytes()) == before
    assert vectors.calls == []
    assert qdrant.collection_exists(vector_store.get_collection_name("idle"))


# ── Deletes a crash left half done ───────────────────────────────────────────

def test_an_interrupted_expiry_is_finished_and_memory_kept(chats):
    db_path, sessions_path, make = chats
    make({"x": {"user_id": "u", "status": sessions_store.EXPIRING, "last_active": ago(1)}})
    memory_store.log_turn("u", "x", "q", "a", "retrieve")
    vectors = FakeVectors()

    results = expire(db_path, sessions_path, ttl=0, delete_vectors=vectors)

    assert by_id(results) == {"x": "finished_interrupted"}
    assert vectors.calls == ["x"] and thread_rows(db_path, "x") == 0
    assert sessions_store.load(sessions_path) == {}
    assert [t["session_id"] for t in memory_store.pending_turns("u")] == ["x"]


def test_an_interrupted_user_delete_is_finished_with_its_memory(chats, fake_backends):
    db_path, sessions_path, make = chats
    make({
        "x": {"user_id": "u", "status": sessions_store.DELETING},
        "keep": {"user_id": "u", "last_active": ago(1)},
    })
    memory_store.log_turn("u", "x", "q", "a", "retrieve")
    memory_store.log_turn("u", "keep", "q", "a", "retrieve")
    from backend.memory.consolidate import forget_session

    forgotten = []

    def forget(user_id, session_id):
        forgotten.append((user_id, session_id))
        forget_session(user_id, session_id)

    results = expire(db_path, sessions_path, ttl=0, delete_vectors=FakeVectors(), forget_memory_for=forget)

    assert by_id(results) == {"x": "finished_interrupted"}
    assert forgotten == [("u", "x")]
    assert set(sessions_store.load(sessions_path)) == {"keep"}
    assert [t["session_id"] for t in memory_store.pending_turns("u")] == ["keep"]


def test_an_interrupted_delete_whose_papers_still_fail_stays_marked(chats):
    db_path, sessions_path, make = chats
    make({"x": {"user_id": "u", "status": sessions_store.EXPIRING}})
    results = expire(db_path, sessions_path, ttl=0, delete_vectors=FakeVectors(fail={"x"}))
    assert by_id(results) == {"x": "failed"}
    assert sessions_store.load(sessions_path)["x"]["status"] == sessions_store.EXPIRING  # retried next run
    assert by_id(expire(db_path, sessions_path, ttl=0, delete_vectors=FakeVectors())) == {"x": "finished_interrupted"}


# ── Same sessions.json, two processes ────────────────────────────────────────

def _api_side(path, started, stop, created):
    """What the API does to sessions.json: touches and new chats."""
    i = 0
    while True:
        sessions_store.touch(path, "active", f"2026-06-01T12:00:{i % 60:02d}+00:00")
        sessions_store.update(path, lambda s, i=i: s.__setitem__(f"new{i}", {"id": f"new{i}", "user_id": "u"}))
        i += 1
        started.set()
        if stop.is_set():
            break
    sessions_store.touch(path, "active", "final")
    created.value = i


def test_api_updates_and_expiry_on_the_same_file_lose_nothing(chats):
    db_path, sessions_path, make = chats
    idle = [f"idle{i}" for i in range(15)]
    make({"active": {"user_id": "u", "last_active": ago(1)},
          **{sid: {"user_id": "u", "last_active": ago(TTL + 1)} for sid in idle}})
    ctx = multiprocessing.get_context("spawn")
    started, stop, created = ctx.Event(), ctx.Event(), ctx.Value("i", 0)
    child = ctx.Process(target=_api_side, args=(sessions_path, started, stop, created))
    child.start()
    try:
        assert started.wait(30)
        results = expire(db_path, sessions_path, delete_vectors=FakeVectors())
    finally:
        stop.set()
        child.join(30)
    assert child.exitcode == 0

    assert by_id(results) == {sid: "expired" for sid in idle}
    sessions = sessions_store.load(sessions_path)
    assert created.value > 0
    assert set(sessions) == {"active"} | {f"new{i}" for i in range(created.value)}  # nothing lost or brought back
    assert sessions["active"]["last_active"] == "final"


# ── Through the API, with the real graph ─────────────────────────────────────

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
        self.on_call = None

    def invoke(self, messages):
        self.calls += 1
        if self.on_call:
            self.on_call()
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten")
        if self.explode_on and self.explode_on in messages[-1]["content"]:
            raise RuntimeError("upstream 500 from the model provider")
        return AIMessage(content=f"Answer {self.calls}. [Source: Paper A]")


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    db_path = tmp_path / "cp.db"
    graph = rag_graph.build_graph(db_path=str(db_path))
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
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Named Chat")

    client = TestClient(api.app)
    token = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    class Env:
        pass

    env = Env()
    env.api, env.graph, env.client, env.headers, env.model = api, graph, client, headers, model
    env.db, env.sessions = db_path, tmp_path / "sessions.json"
    env.new_chat = lambda: client.post("/api/sessions", headers=headers).json()["id"]
    yield env
    graph.checkpointer.conn.close()


def send(env, sid, message):
    return env.client.post(f"/api/sessions/{sid}/chat", headers=env.headers, json={"message": message})


def events(response):
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def messages(env, sid):
    response = env.client.get(f"/api/sessions/{sid}/messages", headers=env.headers)
    assert response.status_code == 200
    return response.json()


def test_pruning_a_real_chat_changes_nothing_it_shows(api_env):
    sid = api_env.new_chat()
    for question in ("which options are compared?", "what is Beta?", "and Alpha?"):
        assert events(send(api_env, sid, question))[-1]["type"] == "done"
    config = {"configurable": {"thread_id": sid}}
    shown, state = messages(api_env, sid), api_env.graph.get_state(config).values
    assert thread_rows(api_env.db, sid) > 3

    with closing(maintenance.connect(api_env.db, apply=True)) as conn:
        assert by_id(maintenance.prune_checkpoints(conn, apply=True)) == {sid: "pruned"}

    assert thread_rows(api_env.db, sid) == 1
    assert messages(api_env, sid) == shown
    assert api_env.graph.get_state(config).values == state
    assert events(send(api_env, sid, "and Gamma?"))[-1]["type"] == "done"
    assert [m["content"] for m in messages(api_env, sid)][::2][-1] == "and Gamma?"


def test_a_crashed_turn_is_repaired_after_pruning(api_env):
    sid = api_env.new_chat()
    events(send(api_env, sid, "which options are compared?"))
    api_env.model.explode_on = "what is Beta?"
    assert events(send(api_env, sid, "what is Beta?"))[-1]["type"] == "error"
    config = {"configurable": {"thread_id": sid}}
    assert api_env.graph.get_state(config).next  # stopped midway

    with closing(maintenance.connect(api_env.db, apply=True)) as conn:
        maintenance.prune_checkpoints(conn, apply=True)
    assert api_env.graph.get_state(config).next  # still midway: the latest checkpoint is kept

    api_env.model.explode_on = None
    assert events(send(api_env, sid, "what is Alpha?"))[-1]["type"] == "done"
    shown = [m["content"] for m in messages(api_env, sid)]
    assert shown[::2] == ["which options are compared?", "what is Beta?", "what is Alpha?"]
    assert shown[3] == INTERRUPTED_TEXT


def test_last_active_is_set_when_a_turn_starts_and_ends(api_env, monkeypatch):
    ticks = iter(f"2026-06-01T12:00:{i:02d}+00:00" for i in range(60))
    monkeypatch.setattr(sessions_store, "now_iso", lambda: next(ticks))
    sid = api_env.new_chat()
    seen = []
    api_env.model.on_call = lambda: seen.append(sessions_store.load(api_env.sessions)[sid].get("last_active"))

    events(send(api_env, sid, "which options are compared?"))
    assert seen and set(seen) == {"2026-06-01T12:00:00+00:00"}  # written before the graph ran
    assert sessions_store.load(api_env.sessions)[sid]["last_active"] == "2026-06-01T12:00:01+00:00"

    seen.clear()
    api_env.model.explode_on = "what is Beta?"
    assert events(send(api_env, sid, "what is Beta?"))[-1]["type"] == "error"
    assert set(seen) == {"2026-06-01T12:00:02+00:00"}
    assert sessions_store.load(api_env.sessions)[sid]["last_active"] == "2026-06-01T12:00:03+00:00"


def test_expiry_does_not_block_the_api_and_an_expiring_chat_is_gone(api_env):
    now = datetime.now(timezone.utc)
    sid, other = api_env.new_chat(), api_env.new_chat()
    events(send(api_env, sid, "which options are compared?"))
    sessions_store.update(api_env.sessions, lambda s: s[sid].__setitem__(
        "last_active", (now - timedelta(days=TTL + 1)).isoformat()))
    gate = threading.Event()
    vectors = FakeVectors(gate=gate)
    out = {}

    def run():
        with closing(maintenance.connect(api_env.db, apply=True)) as conn:
            out["results"] = maintenance.expire_chats(
                api_env.sessions, ttl_days=TTL, now=now, apply=True, conn=conn,
                delete_vectors=vectors, forget_memory_for=forbid,
            )

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert vectors.entered.wait(10)  # expiry is inside the slow papers delete
        assert sessions_store.load(api_env.sessions)[sid]["status"] == sessions_store.EXPIRING

        # The API is not blocked: another chat's touch, first answer and naming all complete.
        assert events(send(api_env, other, "what is Beta?"))[-1]["type"] == "done"
        record = sessions_store.load(api_env.sessions)[other]
        assert record["name"] == "Named Chat" and record["last_active"]

        # The expiring chat is gone to every request, and its thread is never written.
        calls = api_env.model.calls
        assert send(api_env, sid, "are you there?").status_code == 404
        assert api_env.client.get(f"/api/sessions/{sid}/messages", headers=api_env.headers).status_code == 404
        assert api_env.client.delete(f"/api/sessions/{sid}", headers=api_env.headers).status_code == 404
        assert sid not in [s["id"] for s in api_env.client.get("/api/sessions", headers=api_env.headers).json()]
        assert api_env.model.calls == calls
        assert worker.is_alive()
    finally:
        gate.set()
        worker.join(10)

    assert by_id(out["results"]) == {sid: "expired"}
    assert thread_rows(api_env.db, sid) == 0
    assert send(api_env, sid, "still there?").status_code == 404
    assert thread_rows(api_env.db, sid) == 0  # never recreated
    assert set(sessions_store.load(api_env.sessions)) == {other}


def test_a_failed_papers_delete_over_http_answers_502_and_keeps_the_chat_marked(api_env, monkeypatch):
    sid = api_env.new_chat()
    monkeypatch.setattr(api_env.api, "delete_session_vectors", FakeVectors(fail={sid}))
    monkeypatch.setattr(api_env.api, "forget_session", lambda user_id, session_id: None)
    response = api_env.client.delete(f"/api/sessions/{sid}", headers=api_env.headers)
    assert response.status_code == 502
    assert response.json()["detail"] == api_env.api.DELETE_INCOMPLETE
    assert sessions_store.load(api_env.sessions)[sid]["status"] == sessions_store.DELETING
    assert sid not in [s["id"] for s in api_env.client.get("/api/sessions", headers=api_env.headers).json()]


# ── The command ──────────────────────────────────────────────────────────────

@pytest.fixture
def cli(db, tmp_path, monkeypatch, fake_backends):
    """The db fixture plus sessions.json for t1 (idle) and t2 (active)."""
    from backend import vector_store
    from qdrant_client.models import Distance, VectorParams

    qdrant, _ = fake_backends
    sessions_path = tmp_path / "sessions.json"
    write_sessions(sessions_path, {
        "t1": {"user_id": "u", "last_active": ago(TTL + 10)},
        "t2": {"user_id": "u", "last_active": ago(1)},
    })
    qdrant.create_collection(vector_store.get_collection_name("t1"), vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(db))
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(sessions_path))
    monkeypatch.setenv("CHAT_TTL_DAYS", str(TTL))
    return db, sessions_path, qdrant, vector_store.get_collection_name("t1")


def test_the_command_is_a_dry_run_by_default(cli, capsys):
    db, sessions_path, qdrant, collection = cli
    before = sha(db), sessions_path.read_bytes()
    assert maintenance.main(["--prune-checkpoints", "--expire-chats"], now=NOW) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "would_prune" in out and "would_expire" in out and "t1" in out and "t2" in out
    assert "pruned 2 threads (" in out and "expired 1" in out and "failed 0" in out
    assert (sha(db), sessions_path.read_bytes()) == before
    assert qdrant.collection_exists(collection)


def test_the_command_applies_without_vacuuming(cli, capsys):
    db, sessions_path, qdrant, collection = cli
    assert maintenance.main(["--prune-checkpoints", "--expire-chats", "--apply"], now=NOW) == 0
    out = capsys.readouterr().out
    assert "pruned 2 threads" in out and "expired 1" in out and "vacuum" not in out
    assert set(sessions_store.load(sessions_path)) == {"t2"}
    assert not qdrant.collection_exists(collection)
    assert thread_rows(db, "t1") == 0 and thread_rows(db, "t2") == 1


def test_the_command_vacuums_when_asked(cli, capsys):
    db, *_ = cli
    assert maintenance.main(["--prune-checkpoints", "--apply", "--vacuum"], now=NOW) == 0
    out = capsys.readouterr().out
    assert "vacuum: done" in out
    before, after = out.split("checkpoint file: ")[1].removesuffix(" bytes after\n").split(" bytes before, ")
    assert int(after) < int(before)
    assert thread_rows(db, "t1") == thread_rows(db, "t2") == 1


def test_vacuum_is_skipped_while_another_connection_writes(db):
    writer = sqlite3.connect(db, isolation_level=None)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("DELETE FROM writes WHERE thread_id = 'nobody'")
    try:
        with closing(maintenance.connect(db, apply=True)) as conn:
            assert maintenance.vacuum(conn) == "skipped: database in use"
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    with closing(maintenance.connect(db, apply=True)) as conn:
        assert maintenance.vacuum(conn) == "done"


def test_the_command_exits_1_when_something_failed(cli, capsys, monkeypatch):
    from backend import vector_store

    monkeypatch.setattr(vector_store, "delete_session_vectors", FakeVectors(fail={"t1"}))
    assert maintenance.main(["--expire-chats", "--apply"], now=NOW) == 1
    out = capsys.readouterr().out
    assert "failed 1" in out and SECRET not in out


def test_the_command_rejects_bad_flags(cli):
    for argv in ([], ["--apply"], ["--prune-checkpoints", "--vacuum"]):
        with pytest.raises(SystemExit) as exit_info:
            maintenance.main(argv, now=NOW)
        assert exit_info.value.code == 2


def test_the_command_never_creates_a_missing_database(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(tmp_path / "nope.db"))
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(tmp_path / "sessions.json"))
    assert maintenance.main(["--prune-checkpoints", "--expire-chats", "--apply"], now=NOW) == 0
    assert "nothing to prune" in capsys.readouterr().out
    assert not (tmp_path / "nope.db").exists()


# ── DATABASE_URL set: Postgres (fake connection) ─────────────────────────────

class FakePg:
    """psycopg.connect stand-in: records SQL, answers the size queries (and
    the Postgres chat lock's: its self-check and advisory lock calls)."""

    def __init__(self):
        self.sql = []
        self.kwargs_seen = []

    def __call__(self, url, **kwargs):
        self.kwargs_seen.append(kwargs)
        return self

    def close(self):
        pass

    @property
    def data_sql(self):
        """The SQL of the expiry itself, without the chat lock's."""
        return [s for s in self.sql if "advisory" not in s and "pg_backend_pid" not in s]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.sql.append(" ".join(sql.split()))
        rows = {"ready": True, "rows": 7, "bytes": 900}
        return type("Cursor", (), {"fetchone": staticmethod(lambda: rows)})()


@pytest.fixture
def pg_cli(tmp_path, monkeypatch):
    from langgraph.checkpoint.postgres import PostgresSaver

    sessions_path = tmp_path / "sessions.json"
    write_sessions(sessions_path, {
        "idle": {"user_id": "u", "last_active": ago(TTL + 2)},
        "active": {"user_id": "u", "last_active": ago(1)},
    })
    deleted = []
    monkeypatch.setattr(PostgresSaver, "delete_thread", lambda self, thread_id: deleted.append(thread_id))
    monkeypatch.setattr(PostgresSaver, "setup", lambda self: pytest.fail("maintenance must never run setup()"))
    monkeypatch.setenv("DATABASE_URL", "postgresql://papeer:pw@db.internal:5432/papeer")
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(sessions_path))
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(tmp_path / "unused.db"))
    monkeypatch.setenv("CHAT_TTL_DAYS", str(TTL))
    # main() configures the chat lock itself (Postgres here, over the fake);
    # conftest installs a fresh in-process lock again after the test.
    thread_locks.install(None)
    return sessions_path, deleted, FakePg()


def test_postgres_pruning_is_refused_and_changes_nothing(pg_cli, capsys):
    sessions_path, deleted, pg = pg_cli
    before = sessions_path.read_bytes()
    assert maintenance.main(["--prune-checkpoints", "--expire-chats", "--apply"], now=NOW, pg_connect=pg) == 1
    assert "pruning is not supported on Postgres yet; nothing was changed" in capsys.readouterr().out
    assert pg.data_sql == [] and deleted == [] and sessions_path.read_bytes() == before


def test_postgres_vacuum_is_a_usage_error(pg_cli):
    with pytest.raises(SystemExit) as exit_info:
        maintenance.main(["--expire-chats", "--apply", "--vacuum"], now=NOW, pg_connect=pg_cli[2])
    assert exit_info.value.code == 2


def test_postgres_dry_run_is_read_only(pg_cli, capsys):
    sessions_path, deleted, pg = pg_cli
    before = sessions_path.read_bytes()
    assert maintenance.main(["--expire-chats"], now=NOW, pg_connect=pg) == 0
    out = capsys.readouterr().out
    assert "Postgres db.internal:5432/papeer" in out and "pw@" not in out
    assert "would_expire" in out and "rows=7 bytes=900" in out
    assert pg.data_sql[0] == "SET default_transaction_read_only = on"
    assert not any(s.split()[0] in ("DELETE", "INSERT", "UPDATE", "CREATE") for s in pg.data_sql)
    assert not any("pg_try_advisory_lock" in s for s in pg.sql)  # a dry run takes no chat lock
    assert deleted == [] and sessions_path.read_bytes() == before


def test_postgres_expiry_deletes_through_the_saver(pg_cli, monkeypatch):
    from backend import vector_store

    sessions_path, deleted, pg = pg_cli
    vectors = FakeVectors()
    monkeypatch.setattr(vector_store, "delete_session_vectors", vectors)
    assert maintenance.main(["--expire-chats", "--apply"], now=NOW, pg_connect=pg) == 0
    assert deleted == ["idle"] and vectors.calls == ["idle"]
    assert set(sessions_store.load(sessions_path)) == {"active"}
    assert "SET default_transaction_read_only = on" not in pg.sql
    assert any(k.get("autocommit") is True and k.get("prepare_threshold") == 0 for k in pg.kwargs_seen)
    # The chat was deleted under the shared Postgres chat lock, then unlocked.
    assert any("pg_try_advisory_lock" in s for s in pg.sql) and any("pg_advisory_unlock" in s for s in pg.sql)
