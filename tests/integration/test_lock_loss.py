"""A chat turn and its lock (hermetic, in-process lock): a lost lock stops
the turn at once with a lock_lost event; the lock and the concurrency slot
are released only after the turn's execution has stopped, exactly once,
however the stream ended; deletes and chats re-check the chat under the lock;
a draining server answers 503."""

import json
import logging
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from backend import lifecycle, sessions_store
from backend.guardrails import ratelimit
from backend.thread_lock import InProcessThreadLock, thread_locks

LOCK_LOST = {"type": "error", "code": "lock_lost", "message": "This answer was interrupted. Please ask again."}


class GateGraph:
    """A fake graph whose stream stops at `gate` after its first event, and
    whose get_state can stop at `state_gate`."""

    def __init__(self):
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.state_gate: threading.Event | None = None
        self.state_entered = threading.Event()
        self.streams = 0
        self.closed = threading.Event()

    def stream(self, input_state, config, stream_mode=None):
        self.streams += 1
        try:
            yield ("debug", {"type": "task", "payload": {"name": "router"}})
            if self.gate is not None:
                self.entered.set()
                assert self.gate.wait(10), "the test never opened the gate"
            yield ("debug", {"type": "task", "payload": {"name": "generate_answer"}})
        finally:
            self.closed.set()

    def get_state(self, config):
        if self.state_gate is not None:
            self.state_entered.set()
            assert self.state_gate.wait(10)

        class State:
            values = {"answer": "An answer.", "messages": []}

        return State()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    graph = GateGraph()
    calls = {"log_turn": 0, "named": 0, "touched": 0}
    log_gate = {"gate": None, "entered": threading.Event()}

    def log_turn(*args, **kwargs):
        calls["log_turn"] += 1
        if log_gate["gate"] is not None:
            log_gate["entered"].set()
            assert log_gate["gate"].wait(10)

    def name(message):
        calls["named"] += 1
        return "Named"

    real_touch = api._touch_finished

    def touch(session_id):
        calls["touched"] += 1
        real_touch(session_id)

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "recover_thread", lambda graph, config: False)
    monkeypatch.setattr(api, "generate_session_name", name)
    monkeypatch.setattr(api.memory, "MEMORY_ENABLED", True)
    monkeypatch.setattr(api, "log_turn", log_turn)
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    monkeypatch.setattr(api, "_touch_finished", touch)

    client = TestClient(api.app)
    signup = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()
    headers = {"Authorization": f"Bearer {signup['token']}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]
    return type("Env", (), dict(api=api, client=client, headers=headers, sid=sid, graph=graph, calls=calls,
                                log_gate=log_gate, user_id=signup["user"]["id"], sessions=tmp_path / "sessions.json"))


def chat(env, message="hello"):
    return env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": message})


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def in_background(fn):
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault("result", fn()))
    thread.start()
    return thread, box


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def slots(env):
    return ratelimit.chat_slots.held(env.user_id)


def lose_lock(sid):
    lock = thread_locks.impl
    with lock._mutex:
        lock._mark_lost(lock._holders[sid], "test")


def test_a_lost_lock_ends_the_turn_at_once_and_keeps_lock_and_slot_until_it_stops(env, caplog):
    env.graph.gate = threading.Event()
    received = []
    got_error = threading.Event()
    never = threading.Event()  # the client stays connected

    def on_body(chunk: bytes) -> None:
        for line in chunk.decode().splitlines():
            if line.startswith("data: "):
                received.append(json.loads(line[6:]))
                if received[-1].get("type") == "error":
                    got_error.set()

    def read():
        anyio.run(raw_chat(env, never, on_body))

    reader = threading.Thread(target=read)
    reader.start()
    assert env.graph.entered.wait(10)
    with caplog.at_level(logging.WARNING):
        lose_lock(env.sid)
        # The error event arrives while the graph step is still blocked.
        assert got_error.wait(5)
    assert not env.graph.gate.is_set()
    assert received[-1] == LOCK_LOST
    assert thread_locks.is_busy(env.sid) and slots(env) == 1  # held until the step stops
    env.graph.gate.set()
    reader.join(10)
    wait_for(lambda: not thread_locks.is_busy(env.sid) and slots(env) == 0)
    assert env.graph.closed.is_set()
    assert env.calls["log_turn"] == 0 and env.calls["named"] == 0
    assert env.calls["touched"] == 0  # last_active is never touched by a turn that lost its lock
    assert "lost (test)" in caplog.text
    assert chat(env).status_code == 200  # the next request works


def test_an_old_turn_cannot_log_memory_or_name_the_chat_under_a_new_holder(env):
    env.graph.state_gate = threading.Event()
    thread, box = in_background(lambda: chat(env))
    assert env.graph.state_entered.wait(10)  # past the graph, about to log and name
    lock = thread_locks.impl
    with lock._mutex:  # another worker has taken the chat
        old = lock._holders.pop(env.sid)
        old.lost = True
    new_token = lock.acquire(env.sid)
    env.graph.state_gate.set()
    thread.join(10)
    wait_for(lambda: len(lifecycle.running.operations()) == 0)
    assert env.calls["log_turn"] == 0 and env.calls["named"] == 0
    assert lock.holds(env.sid, new_token)  # the old turn's clean-up left the new holder alone
    lock.release(env.sid, new_token)


def test_a_client_gone_before_the_body_starts_still_frees_lock_and_slot(env):
    body = json.dumps({"message": "hello"}).encode()
    path = f"/api/sessions/{env.sid}/chat"
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
        "root_path": "", "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"authorization", env.headers["Authorization"].encode())],
    }

    async def main():
        requests = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():  # as a server's: after the body, nothing until the client leaves
            return requests.pop() if requests else await anyio.sleep_forever()

        async def send(message):
            if message["type"] == "http.response.start":
                raise OSError("client went away")

        try:
            await env.api.app(scope, receive, send)
        except Exception:
            pass

    anyio.run(main)
    wait_for(lambda: not thread_locks.is_busy(env.sid) and slots(env) == 0)
    assert env.graph.streams == 0
    assert len(lifecycle.running.operations()) == 0


def disconnecting_chat(env, disconnect: threading.Event):
    """The client sends a chat, then goes away (ASGI 2.3: http.disconnect)
    once `disconnect` is set."""
    return raw_chat(env, disconnect)


def raw_chat(env, disconnect: threading.Event, on_body=None):
    """A chat driven straight through ASGI: body chunks reach `on_body` as
    they are sent (the TestClient buffers the whole response)."""
    body = json.dumps({"message": "hello"}).encode()
    path = f"/api/sessions/{env.sid}/chat"
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
        "root_path": "", "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"authorization", env.headers["Authorization"].encode())],
    }

    async def main():
        requested = False

        async def receive():
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": body, "more_body": False}
            while not disconnect.is_set():  # cancellable, no thread left behind
                await anyio.sleep(0.02)
            return {"type": "http.disconnect"}

        async def send(message):
            if on_body is not None and message["type"] == "http.response.body" and message.get("body"):
                on_body(message["body"])

        await env.api.app(scope, receive, send)

    return main


def test_after_a_disconnect_lock_and_slot_wait_for_a_step_that_outlives_the_release_wait(env, monkeypatch, caplog):
    monkeypatch.setattr(env.api, "DB_LOCK_RELEASE_WAIT_S", 0.2)
    env.graph.gate = threading.Event()
    disconnect = threading.Event()
    with caplog.at_level(logging.WARNING, logger="backend.api"):
        worker = threading.Thread(target=lambda: anyio.run(disconnecting_chat(env, disconnect)))
        worker.start()
        assert env.graph.entered.wait(10)
        disconnect.set()
        worker.join(10)  # the HTTP side is over...
        assert not worker.is_alive()
        time.sleep(0.5)
        assert thread_locks.is_busy(env.sid) and slots(env) == 1  # ...but the graph still runs
    assert "still running" in caplog.text
    env.graph.gate.set()
    wait_for(lambda: not thread_locks.is_busy(env.sid) and slots(env) == 0)
    assert env.calls["log_turn"] == 0  # closed at its next step: no memory for the cut-off turn


def test_side_effects_stay_under_the_lock_after_the_response_ends(env, monkeypatch):
    monkeypatch.setattr(env.api, "DB_LOCK_RELEASE_WAIT_S", 0.2)
    env.log_gate["gate"] = threading.Event()
    disconnect = threading.Event()
    worker = threading.Thread(target=lambda: anyio.run(disconnecting_chat(env, disconnect)))
    worker.start()
    assert env.log_gate["entered"].wait(10)  # the turn is writing memory
    disconnect.set()
    worker.join(10)
    assert not worker.is_alive()
    time.sleep(0.3)
    assert thread_locks.is_busy(env.sid) and slots(env) == 1
    env.log_gate["gate"].set()
    wait_for(lambda: not thread_locks.is_busy(env.sid) and slots(env) == 0)
    assert env.calls["log_turn"] == 1


def test_a_failing_last_active_update_does_not_stop_lock_and_slot_cleanup(env, monkeypatch):
    def broken(session_id):
        raise RuntimeError("sessions.json is unwritable")

    monkeypatch.setattr(env.api, "_touch_finished", broken)
    assert events(chat(env))[-1]["type"] == "done"
    wait_for(lambda: not thread_locks.is_busy(env.sid) and slots(env) == 0)


def test_cleanup_runs_exactly_once_when_several_paths_end_the_turn(env):
    from backend.api import _Turn

    removed = []
    real_remove = lifecycle.running.remove
    lifecycle.running.remove = lambda operation: (removed.append(operation), real_remove(operation))

    class Locks(InProcessThreadLock):
        released = 0

        def release(self, sid, token):
            Locks.released += 1
            return super().release(sid, token)

    class Slot:
        released = 0

        def release(self):
            Slot.released += 1

    thread_locks.install(Locks())
    turn = _Turn(Slot(), "s")
    turn.take_lock()
    turn.response(iter(["data: {}\n\n"]))

    async def main():
        async with anyio.create_task_group() as tg:
            for _ in range(3):
                tg.start_soon(turn.finish)
            turn.cancel()

    anyio.run(main)
    assert turn.finished.wait(5)
    assert (Locks.released, Slot.released, len(removed)) == (1, 1, 1) and lifecycle.running.operations() == []


def test_chat_rechecks_the_chat_under_the_lock(env, monkeypatch):
    lock = thread_locks.impl
    real_acquire = lock.acquire

    def acquire(sid):  # a delete marks the chat between the check and the lock
        sessions_store.update(env.sessions, lambda s: s[sid].__setitem__("status", sessions_store.DELETING))
        return real_acquire(sid)

    monkeypatch.setattr(lock, "acquire", acquire)
    response = chat(env)
    assert response.status_code == 404
    assert env.graph.streams == 0
    wait_for(lambda: not lock.is_busy(env.sid) and slots(env) == 0)


def test_delete_rechecks_the_chat_under_the_lock(env, monkeypatch):
    lock = thread_locks.impl
    real_acquire = lock.acquire
    deleted = []
    monkeypatch.setattr(env.api, "delete_session_vectors", lambda sid: deleted.append(sid) or True)

    def acquire(sid):
        sessions_store.update(env.sessions, lambda s: s.pop(sid))
        return real_acquire(sid)

    monkeypatch.setattr(lock, "acquire", acquire)
    response = env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers)
    assert response.status_code == 404 and deleted == []
    wait_for(lambda: not lock.is_busy(env.sid))


def test_a_delete_and_a_new_chat_race(env, monkeypatch):
    gate, entered = threading.Event(), threading.Event()

    def slow_vectors(sid):
        entered.set()
        assert gate.wait(10)
        return True

    monkeypatch.setattr(env.api, "delete_session_vectors", slow_vectors)
    monkeypatch.setattr(env.api.graph, "checkpointer", type("C", (), {"delete_thread": staticmethod(lambda s: None)})(),
                        raising=False)
    monkeypatch.setattr(env.api, "forget_session", lambda user_id, sid: None)
    thread, box = in_background(lambda: env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers))
    assert entered.wait(10)
    assert chat(env).status_code == 404  # marked for deletion: gone to every other request
    lock = thread_locks.impl
    assert lock.acquire(env.sid) is None  # and the delete still holds the chat
    gate.set()
    thread.join(10)
    assert box["result"].status_code == 200
    assert chat(env).status_code == 404  # and then it is gone
    assert env.graph.streams == 0


def test_a_delete_that_loses_its_lock_midway_is_finished_by_maintenance(env, monkeypatch):
    from backend import maintenance

    def vectors_then_lose_the_lock(sid):
        lose_lock(sid)
        return True

    monkeypatch.setattr(env.api, "delete_session_vectors", vectors_then_lose_the_lock)
    checkpoints_deleted = []
    monkeypatch.setattr(env.api.graph, "checkpointer", type("C", (), {
        "delete_thread": staticmethod(checkpoints_deleted.append)})(), raising=False)
    response = env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers)
    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
    record = sessions_store.load(env.sessions)[env.sid]
    assert record["status"] == sessions_store.DELETING  # kept marked: nothing after the loss ran
    assert checkpoints_deleted == []
    wait_for(lambda: not thread_locks.is_busy(env.sid))

    forgotten = []
    results = maintenance.expire_chats(
        env.sessions, ttl_days=0, now=None, apply=True, delete_vectors=lambda sid: True,
        delete_checkpoint=lambda sid: None, forget_memory_for=lambda user, sid: forgotten.append(sid),
    )
    assert [(r.thread_id, r.status) for r in results] == [(env.sid, "finished_interrupted")]
    assert env.sid not in sessions_store.load(env.sessions) and forgotten == [env.sid]


def test_a_draining_server_answers_503_to_chat_btw_and_delete(env):
    lifecycle.running.drain()
    body = {"code": "service_unavailable", "message": "The server is restarting. Please try again in a moment."}
    for response in (
        chat(env),
        env.client.post("/api/btw", headers=env.headers, json={"message": "what is X?"}),
        env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers),
    ):
        assert response.status_code == 503 and response.json() == body
        assert response.headers["Retry-After"] == "5"
    assert slots(env) == 0 and not thread_locks.is_busy(env.sid)


def test_lock_capacity_is_503_and_busy_stays_409(env, monkeypatch):
    from backend.checkpointer import DatabaseUnavailable

    lock = thread_locks.impl

    def full(sid):
        raise DatabaseUnavailable("lock_capacity")

    real_acquire = lock.acquire
    monkeypatch.setattr(lock, "acquire", full)
    response = chat(env)
    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
    assert response.json()["code"] == "service_unavailable" and slots(env) == 0
    monkeypatch.setattr(lock, "acquire", real_acquire)
    env.graph.gate = threading.Event()
    thread, box = in_background(lambda: chat(env))
    assert env.graph.entered.wait(10)
    busy = chat(env)
    assert busy.status_code == 409 and busy.json()["code"] == "thread_busy"
    env.graph.gate.set()
    thread.join(10)
