"""Shutdown waits, for a bounded time, for answers still streaming, then
closes the checkpoint store; a turn cut off that way is repaired on the next
request (after a restart)."""

import json
import threading
import time
import uuid

import anyio
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from backend import lifecycle, memory, rag_graph
from backend.checkpointer import Checkpoints
from backend.models import RelevancyDecision, RouterDecision
from backend.recovery import INTERRUPTED_TEXT
from backend.thread_lock import InProcessThreadLock, thread_locks


class Agent:
    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="I have enough context.")
        return AIMessage(content="", tool_calls=[{
            "name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 2}, "id": uuid.uuid4().hex}])


class Model:
    def __init__(self):
        self.gate = None
        self.entered = threading.Event()

    def invoke(self, messages):
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten")
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        return AIMessage(content="An answer. [Source: Paper A]")


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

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
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Shutdown Test")

    db_path = str(tmp_path / "cp.db")

    def start_app():
        """A fresh graph and checkpoint store on the same file: a (re)started app."""
        lifecycle.running, api._shutdown = lifecycle.Registry(), None
        thread_locks.install(InProcessThreadLock())
        graph = rag_graph.build_graph(db_path=db_path)
        monkeypatch.setattr(api, "graph", graph)
        monkeypatch.setattr(api, "checkpoints", Checkpoints(graph.checkpointer, "sqlite", db_path, conn=graph.checkpointer.conn))
        return graph

    start_app()
    client = TestClient(api.app)
    token = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]

    def chat(message):
        response = client.post(f"/api/sessions/{sid}/chat", headers=headers, json={"message": message})
        assert response.status_code == 200
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def shown():
        return [m["content"] for m in client.get(f"/api/sessions/{sid}/messages", headers=headers).json()]

    return type("Env", (), dict(api=api, model=model, start_app=staticmethod(start_app),
                               chat=staticmethod(chat), shown=staticmethod(shown)))


def test_shutdown_with_nothing_streaming_closes_at_once(env):
    started = time.monotonic()
    anyio.run(env.api.shutdown, 5.0)
    assert time.monotonic() - started < 1
    with pytest.raises(Exception):
        env.api.graph.checkpointer.conn.execute("SELECT 1")  # closed


def test_shutdown_waits_for_a_stream_that_finishes_in_time(env):
    env.model.gate = threading.Event()
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("events", env.chat("which options are compared?")))
    worker.start()
    assert env.model.entered.wait(10)
    threading.Timer(0.3, env.model.gate.set).start()

    anyio.run(env.api.shutdown, 10.0)  # returns once the stream has ended, well before 10 s
    worker.join(10)
    assert out["events"][-1]["type"] == "done"
    assert len(lifecycle.running.operations()) == 0


def test_shutdown_with_an_active_stream_is_bounded_and_the_turn_is_repaired(env, monkeypatch):
    monkeypatch.setattr(env.api, "CLOSE_LOCK_WAIT_S", 1.0)
    env.chat("which options are compared?")
    env.model.gate = threading.Event()
    env.model.entered.clear()
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("events", env.chat("what is Beta?")))
    worker.start()
    try:
        assert env.model.entered.wait(10)
        assert len(lifecycle.running.operations()) == 1

        started = time.monotonic()
        anyio.run(env.api.shutdown, 0.3, 0.3)  # neither hangs nor raises
        # One deadline: grace + cancel wait + the lock wait (0.3 + 0.3 + 1),
        # with 2 s of slack for a slow machine.
        assert 0.6 <= time.monotonic() - started < 0.3 + 0.3 + 1.0 + 2.0
        # Asked to stop, the turn said so at once, while its step still runs.
        worker.join(10)
        assert out["events"][-1] == {"type": "error", "code": "shutting_down",
                                     "message": "The server is restarting. Please ask again in a moment."}
    finally:
        env.model.gate.set()  # the model returns; its checkpoint write fails on the closed store
        worker.join(10)
    deadline = time.monotonic() + 10
    while len(lifecycle.running.operations()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(lifecycle.running.operations()) == 0

    env.start_app()  # restart
    env.model.gate = None
    assert env.chat("what is Alpha?")[-1]["type"] == "done"
    shown = env.shown()
    assert shown[::2] == ["which options are compared?", "what is Beta?", "what is Alpha?"]
    assert shown[3] == INTERRUPTED_TEXT


# ── C2b: order, wedged turns, writes in flight, the lease ────────────────────

import logging  # noqa: E402

from backend.checkpointer import guard_writes  # noqa: E402


def record_shutdown(env, monkeypatch):
    """The order of shutdown's closing steps."""
    order = []
    lock = thread_locks.impl
    for name in ("close_writes", "close"):
        real = getattr(lock, name)
        monkeypatch.setattr(lock, name, lambda *a, real=real, name=name, **k: (
            order.append(f"locks.{name}"), real(*a, **k))[1])
    store = env.api.checkpoints
    real_close = store.close
    monkeypatch.setattr(store, "close", lambda *a, **k: (order.append("store.close"), real_close(*a, **k))[1])
    return order


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_shutdown_closes_the_write_guard_then_the_store_then_the_locks(env, monkeypatch):
    assert env.chat("which options are compared?")[-1]["type"] == "done"
    order = record_shutdown(env, monkeypatch)
    anyio.run(env.api.shutdown, 1.0, 1.0)
    assert order == ["locks.close_writes", "store.close", "locks.close"]


def test_a_wedged_turn_keeps_its_lock_past_shutdown_and_nothing_is_written_after_it_goes(env, monkeypatch, caplog):
    graph = env.start_app()
    guard_writes(graph.checkpointer, thread_locks)
    writes, releases = [], []
    lock = thread_locks.impl
    real_put = graph.checkpointer.put

    def put(config, *a, **k):
        result = real_put(config, *a, **k)
        writes.append(time.monotonic())
        return result

    monkeypatch.setattr(graph.checkpointer, "put", put)
    real_release = lock.release
    monkeypatch.setattr(lock, "release", lambda sid, token: (releases.append(time.monotonic()), real_release(sid, token))[1])
    order = record_shutdown(env, monkeypatch)

    env.model.gate = threading.Event()
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("events", env.chat("what is Beta?")))
    worker.start()
    try:
        assert env.model.entered.wait(10)
        sid = next(iter(lock._holders))
        with caplog.at_level(logging.ERROR, logger="backend.api"):
            started = time.monotonic()
            anyio.run(env.api.shutdown, 0.2, 0.2)
            assert time.monotonic() - started < 8
        assert order == ["locks.close_writes"]  # the store and the lock connections are left open
        assert "its chat locks stay held until the process exits" in caplog.text
        assert lock.is_busy(sid)
        worker.join(10)
        assert out["events"][-1]["code"] == "shutting_down"
    finally:
        env.model.gate.set()
        worker.join(10)
    wait_until(lambda: not lock.is_busy(sid))  # once the turn has really stopped
    assert releases and all(w < releases[0] for w in writes)


def test_shutdown_with_a_checkpoint_write_in_flight_keeps_the_locks(env, monkeypatch, caplog):
    graph = env.start_app()
    inside, leave = threading.Event(), threading.Event()
    real_put = graph.checkpointer.put
    calls = {"n": 0}

    def slow_put(config, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:  # a write of the turn below, authorised and in flight
            inside.set()
            assert leave.wait(10)
        return real_put(config, *a, **k)

    graph.checkpointer.put = slow_put
    guard_writes(graph.checkpointer, thread_locks)
    monkeypatch.setattr(env.api, "CLOSE_LOCK_WAIT_S", 0.3)
    order = record_shutdown(env, monkeypatch)
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("events", env.chat("what is Beta?")))
    worker.start()
    try:
        assert inside.wait(10)
        lock = thread_locks.impl
        assert lock.writes_in_flight() >= 1
        with caplog.at_level(logging.ERROR, logger="backend.api"):
            started = time.monotonic()
            anyio.run(env.api.shutdown, 0.2, 0.2)
            assert time.monotonic() - started < 8  # bounded although the write is stuck
        assert "locks.close" not in order and "stay held" in caplog.text
        sid = next(iter(lock._holders))
        assert lock.is_busy(sid)
    finally:
        leave.set()  # the admitted write completes (or fails on the closed store)
        worker.join(10)
    wait_until(lambda: thread_locks.impl.writes_in_flight() == 0)


def test_the_lease_never_reaches_responses_or_logs(env, monkeypatch, caplog):
    graph = env.start_app()
    guard_writes(graph.checkpointer, thread_locks)
    lock = thread_locks.impl
    tokens = []
    real_acquire = lock.acquire
    monkeypatch.setattr(lock, "acquire", lambda sid: (lambda t: (tokens.append(t), t)[1])(real_acquire(sid)))
    with caplog.at_level(logging.DEBUG):
        events = env.chat("which options are compared?")
        shown = env.shown()
    assert events[-1]["type"] == "done" and tokens
    assert shown
    for token in tokens:
        assert token not in json.dumps(events) and token not in json.dumps(shown)
        assert token not in caplog.text


# ── C2c: one deadline, computed once, for every step (fake clock) ────────────

@pytest.mark.parametrize("wedged", [False, True])
def test_every_shutdown_step_shares_one_deadline(env, monkeypatch, wedged):
    """The clock jumps 5 s per reading, so waits expire without real time
    passing. However many readings each step takes, the store, the locks and
    the lock threads all get the same deadline: start + grace + cancel +
    CLOSE_LOCK_WAIT_S, never a fresh timeout from their own start."""
    ticks = iter(range(1000, 10**6, 5))
    clock = lambda: float(next(ticks))  # noqa: E731
    lock = thread_locks.impl
    if wedged:  # a turn that ignores its cancel: the lock must stay held
        token = lock.acquire("wedged")
        assert lock.begin(lock.execution("wedged", token))
    seen = {}

    def record(name, result):
        return lambda *a, **k: (seen.__setitem__(name, k.get("deadline")), result)[1]

    monkeypatch.setattr(env.api.checkpoints, "close", record("store", True))
    monkeypatch.setattr(lock, "close", record("locks", True))
    monkeypatch.setattr(lock, "stop_threads", record("threads", None))
    grace, cancel = 30.0, 10.0
    anyio.run(lambda: env.api.shutdown(grace, cancel, clock=clock))
    expected = 1000 + grace + cancel + env.api.CLOSE_LOCK_WAIT_S
    # A wedged turn has neither its store nor its lock closed.
    assert seen == ({"threads": expected} if wedged else {"store": expected, "locks": expected})
