"""The Postgres chat lock against a real, local Postgres (opt-in, -m postgres;
see tests/integration/test_postgres_checkpointer.py for the command). Each
test has its own schema; advisory locks are database-wide, so every test uses
fresh chat ids (uuid4), which keeps their keys apart."""

import json
import logging
import os
import socket
import subprocess
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anyio
import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from backend import checkpointer, maintenance, memory, rag_graph, sessions_store
from backend.checkpointer import LEASE_KEY, DatabaseUnavailable, guard_writes, make_checkpointer
from backend.models import RelevancyDecision, RouterDecision
from backend.thread_lock import (
    PostgresThreadLock,
    key_parts,
    lock_key,
    make_thread_lock,
    thread_locks,
)

pytestmark = pytest.mark.postgres

LOCK_LOST = {"type": "error", "code": "lock_lost", "message": "This answer was interrupted. Please ask again."}


def wait_for(predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def held_in_pg_locks(url, sid) -> int:
    classid, objid = key_parts(lock_key(sid))
    with psycopg.connect(url, autocommit=True) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND classid = %s::bigint::oid"
            " AND objid = %s::bigint::oid AND objsubid = 1 AND granted"
            " AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
            (classid, objid),
        ).fetchone()[0]


def holder_pid(url, sid) -> int:
    classid, objid = key_parts(lock_key(sid))
    with psycopg.connect(url, autocommit=True) as conn:
        return conn.execute(
            "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND classid = %s::bigint::oid"
            " AND objid = %s::bigint::oid AND objsubid = 1 AND granted", (classid, objid),
        ).fetchone()[0]


def terminate(url, pid):
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("SELECT pg_terminate_backend(%s)", (pid,))


def checkpoint_count(url, sid) -> int:
    with psycopg.connect(url) as conn:
        return conn.execute("SELECT count(*) FROM checkpoints WHERE thread_id = %s", (sid,)).fetchone()[0]


@pytest.fixture
def make_lock(pg_url):
    made = []

    def make(**kwargs):
        kwargs.setdefault("heartbeat_s", 0.2)
        kwargs.setdefault("ttl_s", 30)
        lock = PostgresThreadLock(kwargs.pop("url", pg_url), **kwargs)
        made.append(lock)
        return lock

    yield make
    for lock in made:
        lock.reset()


# ── the lock itself ──────────────────────────────────────────────────────────

def test_the_lock_is_where_pg_locks_says_and_its_connection_has_our_settings(make_lock, pg_url):
    lock = make_lock()
    sid = str(uuid.uuid4())
    token = lock.acquire(sid)
    assert held_in_pg_locks(pg_url, sid) == 1
    conn = lock._holders[sid].conn
    show = {name: conn.execute(f"SHOW {name}").fetchone()[0] for name in (
        "idle_session_timeout", "idle_in_transaction_session_timeout", "statement_timeout",
        "tcp_keepalives_idle", "tcp_keepalives_interval", "tcp_keepalives_count", "search_path")}
    assert show["idle_session_timeout"] == "0" and show["idle_in_transaction_session_timeout"] == "0"
    assert show["statement_timeout"] == "200ms"
    assert show["search_path"].startswith("pgtest_")  # the URL's own options survive
    # Over TCP the server takes the keepalive settings (0 would mean a Unix socket).
    assert (show["tcp_keepalives_idle"], show["tcp_keepalives_interval"], show["tcp_keepalives_count"]) == ("30", "10", "3")
    lock.release(sid, token)
    assert held_in_pg_locks(pg_url, sid) == 0


def test_the_setup_lock_lives_in_another_key_space(pg_url, make_lock):
    lock = make_lock()
    sid = str(uuid.uuid4())
    token = lock.acquire(sid)
    with psycopg.connect(pg_url, autocommit=True) as conn:
        assert conn.execute("SELECT pg_try_advisory_lock(%s::int4, %s::int4)", checkpointer.SETUP_LOCK_KEYS).fetchone()[0]
        rows = conn.execute("SELECT objsubid FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid()").fetchall()
        assert rows == [(2,)]  # the two-integer form
        conn.execute("SELECT pg_advisory_unlock(%s::int4, %s::int4)", checkpointer.SETUP_LOCK_KEYS)
    lock.release(sid, token)


def test_connection_a_holds_so_b_gets_none(make_lock):
    a, b = make_lock(), make_lock()
    sid = str(uuid.uuid4())
    token = a.acquire(sid)
    assert token and b.acquire(sid) is None and b.is_busy(sid)
    a.release(sid, token)
    assert not b.is_busy(sid) and b.acquire(sid)


def test_a_terminated_lock_connection_is_flagged_lost_and_frees_the_lock(make_lock, pg_url, caplog):
    a, b = make_lock(), make_lock()
    sid = str(uuid.uuid4())
    token = a.acquire(sid)
    execution = a.execution(sid, token)
    assert a.begin(execution) and a.renew(sid, token)
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        terminate(pg_url, holder_pid(pg_url, sid))
        wait_for(lambda: not a.renew(sid, token), timeout=10)
    assert f"thread lock on {sid} lost" in caplog.text
    assert b.acquire(sid)  # Postgres freed it with the session
    assert not a.write_allowed(sid, token)  # and the old token never owns it again
    assert a.release(sid, token) is False  # its turn still runs: only its finisher releases it
    a.end(execution)
    assert a.release(sid, token)


def test_postgres_down_is_unavailable_and_never_falls_back(make_lock):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here once closed
    url = f"postgresql://papeer:x@127.0.0.1:{port}/papeer_test"
    lock = make_lock(url=url, connect_timeout_s=1)
    with pytest.raises(DatabaseUnavailable) as info:
        lock.acquire(str(uuid.uuid4()))
    assert info.value.reason == "unreachable" and lock._permits._value == lock.max_connections
    with pytest.raises(RuntimeError, match="Postgres thread lock at 127.0.0.1"):
        make_thread_lock(url)


def test_an_idle_holder_is_warned_about_and_kept(make_lock, pg_url, caplog):
    lock = make_lock(ttl_s=0.5, heartbeat_s=0.1)
    sid = str(uuid.uuid4())
    token = lock.acquire(sid)
    lock.begin(lock.execution(sid, token))
    time.sleep(0.6)
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        lock.check_idle()
    assert f"thread lock on {sid} has had no activity" in caplog.text
    assert lock.write_allowed(sid, token) and held_in_pg_locks(pg_url, sid) == 1
    lock.release(sid, token)


def our_backends(url) -> int:
    with psycopg.connect(url, autocommit=True) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
            " AND pid <> pg_backend_pid() AND backend_type = 'client backend'").fetchone()[0]


def test_repeated_start_and_close_leaks_no_connections_or_threads(pg_url):
    baseline_threads = threading.active_count()
    baseline = our_backends(pg_url)
    for _ in range(5):
        store = make_checkpointer(sqlite_path="unused.db", url=pg_url)
        lock = PostgresThreadLock(pg_url, query_connection=store.connection, heartbeat_s=0.2, ttl_s=30)
        lock.start_monitor()
        sid = str(uuid.uuid4())
        token = lock.acquire(sid)
        execution = lock.execution(sid, token)
        lock.begin(execution)
        assert lock.is_busy(sid)
        lock.end(execution)  # close refuses while a turn runs
        lock.close_writes()
        assert store.close()
        assert lock.close()
    wait_for(lambda: our_backends(pg_url) <= baseline)
    wait_for(lambda: threading.active_count() <= baseline_threads)


# ── the app on Postgres ──────────────────────────────────────────────────────

class Agent:
    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="I have enough context.")
        return AIMessage(content="", tool_calls=[{
            "name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 2}, "id": uuid.uuid4().hex}])


class Model:
    def __init__(self):
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.returned = threading.Event()

    def invoke(self, messages):
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten")
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(30)
        self.returned.set()
        return AIMessage(content="An answer. [Source: Paper A]")


@pytest.fixture
def app_env(pg_url, tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(checkpointer, "DB_POOL_TIMEOUT_S", 1.0)
    store = make_checkpointer(sqlite_path="unused.db", url=pg_url)
    lock = PostgresThreadLock(pg_url, query_connection=store.connection, heartbeat_s=0.2, ttl_s=30,
                              max_connections=4)
    thread_locks.install(lock)
    guard_writes(store.saver, thread_locks)
    graph = rag_graph.build_graph(checkpointer=store.saver)
    model = Model()
    calls = {"log_turn": 0}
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
    monkeypatch.setattr(api, "log_turn", lambda *a, **k: calls.__setitem__("log_turn", calls["log_turn"] + 1))
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "checkpoints", store)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Postgres Test")
    monkeypatch.setattr(api, "_active_streams", 0)

    client = TestClient(api.app)
    signup = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()
    headers = {"Authorization": f"Bearer {signup['token']}"}

    class Env:
        pass

    env = Env()
    env.api, env.url, env.store, env.lock, env.graph, env.model, env.calls = api, pg_url, store, lock, graph, model, calls
    env.client, env.headers, env.sessions = client, headers, tmp_path / "sessions.json"
    env.new_chat = lambda: client.post("/api/sessions", headers=headers).json()["id"]
    env.chat = lambda sid, message="hello": client.post(
        f"/api/sessions/{sid}/chat", headers=headers, json={"message": message})
    yield env
    if env.model.gate is not None:
        env.model.gate.set()
    wait_for(lambda: api.active_streams() == 0)
    store.close()
    lock.reset()


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def in_background(fn):
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault("result", fn()))
    thread.start()
    return thread, box


def test_a_chat_on_postgres_holds_and_frees_the_advisory_lock(app_env):
    sid = app_env.new_chat()
    response = app_env.chat(sid)
    assert response.status_code == 200 and events(response)[-1]["type"] == "done"
    assert held_in_pg_locks(app_env.url, sid) == 0
    with psycopg.connect(app_env.url) as conn:
        metadata = [row[0] for row in conn.execute("SELECT metadata::text FROM checkpoints WHERE thread_id = %s", (sid,))]
    assert metadata and not any(LEASE_KEY in m for m in metadata)


def test_another_app_instance_holding_the_chat_makes_this_one_answer_409(app_env, make_lock):
    other = make_lock()  # a second worker on the same database
    sid = app_env.new_chat()
    token = other.acquire(sid)
    response = app_env.chat(sid)
    assert response.status_code == 409 and response.json()["code"] == "thread_busy"
    other.release(sid, token)
    assert app_env.chat(sid).status_code == 200


def test_a_lock_terminated_mid_stream_ends_the_turn_and_nothing_more_is_written(app_env):
    sid = app_env.new_chat()
    assert app_env.chat(sid, "which options are compared?").status_code == 200
    app_env.model.gate = threading.Event()
    app_env.model.entered.clear()
    thread, box = in_background(lambda: app_env.chat(sid, "what is Beta?"))
    assert app_env.model.entered.wait(15)
    terminate(app_env.url, holder_pid(app_env.url, sid))
    wait_for(lambda: not app_env.lock.write_allowed(sid, app_env.lock._holders[sid].token))
    rows_at_detection = checkpoint_count(app_env.url, sid)
    app_env.model.gate.set()  # the step in flight returns; its write is refused
    thread.join(20)
    assert events(box["result"])[-1] == LOCK_LOST
    wait_for(lambda: sid not in app_env.lock._holders)
    assert checkpoint_count(app_env.url, sid) == rows_at_detection
    assert app_env.calls["log_turn"] == 1  # only the first, complete turn was logged
    assert held_in_pg_locks(app_env.url, sid) == 0
    app_env.model.gate = None
    assert events(app_env.chat(sid, "what is Alpha?"))[-1]["type"] == "done"  # repaired, then answered


def test_lock_capacity_gives_503_and_recovers(app_env, monkeypatch):
    lock = PostgresThreadLock(app_env.url, query_connection=app_env.store.connection, heartbeat_s=0.2, ttl_s=30,
                              max_connections=1)
    thread_locks.install(lock)
    try:
        first, second = app_env.new_chat(), app_env.new_chat()
        app_env.model.gate = threading.Event()
        thread, box = in_background(lambda: app_env.chat(first))
        assert app_env.model.entered.wait(15)
        response = app_env.chat(second)
        assert response.status_code == 503 and response.headers["Retry-After"] == "5"
        app_env.model.gate.set()
        thread.join(20)
        app_env.model.gate = None
        wait_for(lambda: lock._permits._value == 1)
        assert app_env.chat(second).status_code == 200
    finally:
        lock.reset()
        thread_locks.install(app_env.lock)


def test_checkpoint_pool_exhaustion_gives_503_and_recovers(app_env):
    sid = app_env.new_chat()
    held, release = [], threading.Event()

    def hold():
        with app_env.store.connection() as conn:
            held.append(conn)
            release.wait(30)

    holders = [threading.Thread(target=hold) for _ in range(checkpointer.DB_POOL_MAX)]
    for t in holders:
        t.start()
    wait_for(lambda: len(held) == checkpointer.DB_POOL_MAX)
    response = app_env.chat(sid)
    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
    assert held_in_pg_locks(app_env.url, sid) == 0  # the lock was given back
    release.set()
    for t in holders:
        t.join(10)
    assert app_env.chat(sid).status_code == 200


def test_maintenance_skips_a_chat_the_api_is_answering(app_env, make_lock):
    sid = app_env.new_chat()
    assert app_env.chat(sid, "which options are compared?").status_code == 200
    old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    app_env.model.gate = threading.Event()
    app_env.model.entered.clear()
    thread, _ = in_background(lambda: app_env.chat(sid, "what is Beta?"))
    assert app_env.model.entered.wait(15)
    sessions_store.update(app_env.sessions, lambda s: s[sid].__setitem__("last_active", old))
    cli_lock = make_lock()  # the maintenance process's own lock object
    results = maintenance.expire_on_postgres(
        app_env.url, app_env.sessions, ttl_days=30, now=datetime.now(timezone.utc), apply=True,
        connect=psycopg.connect, locks=cli_lock, delete_vectors=lambda s: True, forget_memory_for=lambda *a: None)
    assert [(r.thread_id, r.status) for r in results] == [(sid, "skipped_busy")]
    assert sid in sessions_store.load(app_env.sessions) and checkpoint_count(app_env.url, sid) > 0
    app_env.model.gate.set()
    thread.join(20)


def test_a_partial_delete_failure_is_retried_to_completion(app_env, make_lock):
    sid = app_env.new_chat()
    assert app_env.chat(sid).status_code == 200
    sessions_store.update(app_env.sessions, lambda s: s[sid].__setitem__("status", sessions_store.DELETING))
    attempts = []

    def vectors(s):
        attempts.append(s)
        if len(attempts) == 1:
            raise RuntimeError("qdrant timed out")
        return True

    kwargs = dict(ttl_days=0, now=datetime.now(timezone.utc), apply=True, connect=psycopg.connect,
                  delete_vectors=vectors, forget_memory_for=lambda *a: None)
    first = maintenance.expire_on_postgres(app_env.url, app_env.sessions, locks=make_lock(), **kwargs)
    assert [r.status for r in first] == ["failed"]
    assert sessions_store.load(app_env.sessions)[sid]["status"] == sessions_store.DELETING
    second = maintenance.expire_on_postgres(app_env.url, app_env.sessions, locks=make_lock(), **kwargs)
    assert [r.status for r in second] == ["finished_interrupted"]
    assert sid not in sessions_store.load(app_env.sessions) and checkpoint_count(app_env.url, sid) == 0
    assert held_in_pg_locks(app_env.url, sid) == 0


def test_shutdown_keeps_a_running_turns_lock_until_it_stops(app_env, caplog):
    sid = app_env.new_chat()
    app_env.model.gate = threading.Event()
    thread, box = in_background(lambda: app_env.chat(sid))
    assert app_env.model.entered.wait(15)
    with caplog.at_level(logging.ERROR, logger="backend.api"):
        anyio.run(app_env.api.shutdown, 0.2, 0.2)
    assert "stay held until the process exits" in caplog.text
    assert held_in_pg_locks(app_env.url, sid) == 1  # the lock connection was left open
    app_env.model.gate.set()
    thread.join(20)
    assert events(box["result"])[-1]["code"] == "shutting_down"
    wait_for(lambda: held_in_pg_locks(app_env.url, sid) == 0)  # freed once the turn stopped
    app_env.api._draining.clear()


def test_shutdown_with_a_checked_out_pool_connection_is_bounded(app_env):
    sid = app_env.new_chat()
    assert app_env.chat(sid).status_code == 200
    hold, held = threading.Event(), threading.Event()

    def borrow():
        with app_env.store.connection():
            held.set()
            hold.wait(30)

    borrower = threading.Thread(target=borrow)
    borrower.start()
    assert held.wait(10)
    started = time.monotonic()
    anyio.run(app_env.api.shutdown, 0.2, 0.2)
    assert time.monotonic() - started < 10
    assert app_env.lock._shut  # nothing was running: the lock connections were closed
    hold.set()
    borrower.join(10)
    app_env.api._draining.clear()


def test_a_client_disconnect_keeps_the_lock_until_the_execution_stops(app_env, monkeypatch):
    """A real uvicorn on loopback; the client reads one event, then hangs up
    while the router step runs."""
    import uvicorn

    sid = app_env.new_chat()
    gate, entered = threading.Event(), threading.Event()

    def route(query):
        entered.set()
        assert gate.wait(30)
        return RouterDecision(route="retrieve")

    monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {"invoke": staticmethod(route)})())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app_env.api.app, host="127.0.0.1", port=port, log_level="warning",
                                           lifespan="off"))
    runner = threading.Thread(target=server.run, daemon=True)
    runner.start()
    wait_for(lambda: server.started)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            with client.stream("POST", f"/api/sessions/{sid}/chat", headers=app_env.headers,
                               json={"message": "hello"}) as response:
                assert response.status_code == 200
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        break  # one event, then the client goes away
        assert entered.wait(15)
        time.sleep(1.0)
        assert held_in_pg_locks(app_env.url, sid) == 1  # the graph still runs
        gate.set()
        wait_for(lambda: held_in_pg_locks(app_env.url, sid) == 0)
        assert not app_env.model.entered.is_set()  # stopped at the next step: never reached the answer
    finally:
        server.should_exit = True
        runner.join(10)


@pytest.mark.skipif(os.environ.get("TEST_PG_ALLOW_RESTART") != "1",
                    reason="restarts the shared local test container: run alone with TEST_PG_ALLOW_RESTART=1")
def test_a_postgres_restart_during_a_turn_stops_it_and_the_chat_recovers(app_env):
    compose = Path(__file__).resolve().parents[2] / "docker-compose.dev.yml"
    sid = app_env.new_chat()
    app_env.model.gate = threading.Event()
    thread, box = in_background(lambda: app_env.chat(sid))
    assert app_env.model.entered.wait(15)
    subprocess.run(["docker", "compose", "-f", str(compose), "restart", "postgres"], check=True, timeout=180,
                   capture_output=True)
    thread.join(30)
    assert not thread.is_alive()
    assert events(box["result"])[-1] == LOCK_LOST  # the broken lock connection was noticed
    app_env.model.gate.set()
    wait_for(lambda: sid not in app_env.lock._holders, timeout=30)  # released once the turn stopped

    def ready():
        try:
            with psycopg.connect(app_env.url, connect_timeout=2):
                return True
        except psycopg.OperationalError:
            return False

    wait_for(ready, timeout=60)
    app_env.model.gate = None
    deadline = time.monotonic() + 30
    while True:  # the pool replaces its broken connections
        response = app_env.chat(sid, "after the restart")
        if response.status_code == 200 or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    assert response.status_code == 200 and events(response)[-1]["type"] == "done"
