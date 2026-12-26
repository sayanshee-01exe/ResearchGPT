"""503 with Retry-After when the checkpoint database cannot serve a request;
409 stays for a busy chat only. The real Checkpoints.check_available runs over
a fake pool, so no Postgres is needed."""

from contextlib import contextmanager

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from backend.checkpointer import Checkpoints
from backend.thread_lock import thread_locks

BODY = {"code": "service_unavailable", "message": "The service is temporarily unavailable. Please try again in a moment."}


class Pool:
    def __init__(self):
        self.error = None

    @contextmanager
    def connection(self):
        if self.error:
            raise self.error

        class Conn:
            def execute(self, sql):
                return None

        yield Conn()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api, rag_graph
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    graph = rag_graph.build_graph(db_path=str(tmp_path / "cp.db"))
    monkeypatch.setattr(api, "graph", graph)
    pool = Pool()
    monkeypatch.setattr(api, "checkpoints", Checkpoints(graph.checkpointer, "postgres", "test", pool=pool))
    # The graph itself is not under test: a healthy database answers with a stub stream.
    monkeypatch.setattr(api, "_chat_events", lambda *a: iter(['data: {"type": "done"}\n\n']))

    client = TestClient(api.app)
    token = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]

    def chat():
        return client.post(f"/api/sessions/{sid}/chat", headers=headers, json={"message": "hello"})

    def messages():
        return client.get(f"/api/sessions/{sid}/messages", headers=headers)

    yield type("Env", (), dict(api=api, graph=graph, pool=pool, sid=sid, chat=staticmethod(chat),
                               messages=staticmethod(messages)))
    graph.checkpointer.conn.close()


def assert_503(response):
    assert response.status_code == 503, response.text
    assert response.json() == BODY
    assert response.headers["Retry-After"] == "5"


@pytest.mark.parametrize("error", [
    PoolTimeout("couldn't get a connection after 5.00 sec"),
    psycopg.OperationalError("connection to server at 127.0.0.1 failed"),
], ids=["pool exhausted", "unreachable"])
def test_chat_answers_503_before_streaming_and_frees_the_thread_and_slot(env, error):
    assert env.chat().status_code == 200  # healthy
    env.pool.error = error
    for _ in range(3):  # more than RATE_CHAT_CONCURRENT: each 503 gave its slot back
        assert_503(env.chat())
    assert not thread_locks.is_busy(env.sid)
    env.pool.error = None
    assert env.chat().status_code == 200


@pytest.mark.parametrize("error", [
    PoolTimeout("couldn't get a connection after 5.00 sec"),
    psycopg.OperationalError("server closed the connection unexpectedly"),
], ids=["pool exhausted", "unreachable"])
def test_messages_answer_503_when_the_database_is_down(env, monkeypatch, error):
    def fail(config):
        raise error

    monkeypatch.setattr(env.graph, "get_state", fail)
    assert_503(env.messages())


def test_messages_answer_500_on_other_errors_and_log_them(env, monkeypatch, caplog):
    """B1: an unexpected error is not passed off as an empty chat."""
    monkeypatch.setattr(env.graph, "get_state", lambda config: (_ for _ in ()).throw(ValueError("bad state")))
    response = env.messages()
    assert response.status_code == 500
    assert response.json()["detail"] == "Could not load this chat's messages. Please try again."
    assert f"reading the messages of session {env.sid} failed: ValueError at " in caplog.text
    assert "bad state" not in caplog.text


def test_messages_are_empty_only_when_the_chat_has_no_checkpoint(env):
    response = env.messages()
    assert response.status_code == 200 and response.json() == []


def test_a_busy_chat_is_still_409(env):
    token = thread_locks.acquire(env.sid)
    response = env.chat()
    assert response.status_code == 409 and response.json()["code"] == "thread_busy"
    thread_locks.release(env.sid, token)
