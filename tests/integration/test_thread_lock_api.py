"""One request per chat thread: 409 for a second one, and the lock always
goes back (normal end, exception, client disconnect, idle expiry)."""

import json
import logging
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from backend.thread_lock import BUSY_BODY, thread_locks


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class GateGraph:
    """A fake graph whose run on a thread in `blocking` stops at a gate after
    its first event, so a test can act while that turn is live."""

    def __init__(self):
        self.blocking: set[str] = set()
        self.started = threading.Event()
        self.go = threading.Event()
        self.closed = threading.Event()
        self.finished = False
        self.error: Exception | None = None
        self.tick = None  # called before each event (advances a fake clock)
        self.events = 2

    def stream(self, input_state, config, stream_mode=None):
        thread = config["configurable"]["thread_id"]
        try:
            for i in range(self.events):
                if self.tick:
                    self.tick()
                yield ("debug", {"type": "task", "payload": {"name": "router" if i == 0 else "generate_answer"}})
                if i == 0 and thread in self.blocking:
                    self.started.set()
                    assert self.go.wait(10), "the test never opened the gate"
                if self.error is not None:
                    raise self.error
            self.finished = True
        finally:
            self.closed.set()

    def get_state(self, config):
        class State:
            values = {"answer": "An answer."}

        return State()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    graph = GateGraph()
    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Lock Test")
    monkeypatch.setattr(api.memory, "MEMORY_ENABLED", False)

    client = TestClient(api.app)
    token = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    sessions = [client.post("/api/sessions", headers=headers).json()["id"] for _ in range(2)]
    return {"api": api, "client": client, "headers": headers, "sessions": sessions, "graph": graph}


def chat(env, session, message="hello"):
    return env["client"].post(
        f"/api/sessions/{session}/chat", headers=env["headers"], json={"message": message}
    )


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def start_live_turn(env, session):
    """A turn on `session` that waits at the gate; returns its thread and result box."""
    env["graph"].blocking.add(session)
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault("response", chat(env, session)))
    thread.start()
    assert env["graph"].started.wait(10)
    return thread, box


def finish(env, thread):
    env["graph"].go.set()
    thread.join(10)
    assert not thread.is_alive()


def test_second_request_on_a_live_thread_gets_409_other_threads_do_not(env):
    one, two = env["sessions"]
    thread, box = start_live_turn(env, one)

    busy = chat(env, one)
    assert busy.status_code == 409
    assert busy.json() == BUSY_BODY == {
        "code": "thread_busy", "message": "This chat is still answering. Please wait a moment."}
    other = chat(env, two)
    assert other.status_code == 200 and events(other)[-1]["type"] == "done"

    finish(env, thread)
    assert box["response"].status_code == 200
    assert events(box["response"])[-1]["type"] == "done"


def test_lock_is_released_after_a_normal_turn(env):
    one = env["sessions"][0]
    assert chat(env, one).status_code == 200
    assert not thread_locks.is_busy(one)
    assert chat(env, one).status_code == 200


def test_lock_is_released_after_an_exception_and_the_error_is_not_shown(env, caplog):
    one = env["sessions"][0]
    secret = "qdrant said: Bearer abcdefghijklmnopqrstuvwxyz0123456789 at /internal/path"
    env["graph"].error = RuntimeError(secret)
    with caplog.at_level(logging.DEBUG, logger="backend.api"):
        response = chat(env, one)
    assert response.status_code == 200
    last = events(response)[-1]
    assert last == {"type": "error", "message": "Something went wrong while answering. Please ask again."}
    assert "qdrant" not in response.text and "internal" not in response.text
    assert not thread_locks.is_busy(one)

    # Logged redacted and bounded at ERROR; the traceback only at DEBUG.
    error = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert error.exc_info is None
    assert "RuntimeError" in error.getMessage() and "abcdefghijklmnopqrstuvwxyz0123456789" not in error.getMessage()
    assert len(error.getMessage()) <= 600 + len("chat turn failed for session : ") + len(one)
    assert any(r.levelno == logging.DEBUG and r.exc_info for r in caplog.records)

    env["graph"].error = None
    assert chat(env, one).status_code == 200


def raw_chat(env, session, spec_version):
    """Drive the ASGI app directly: the client goes away after the first
    body chunk (2.3: http.disconnect from receive; 2.4: OSError on send)."""
    body = json.dumps({"message": "hello"}).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": f"/api/sessions/{session}/chat", "raw_path": f"/api/sessions/{session}/chat".encode(),
        "query_string": b"", "root_path": "",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"authorization", env["headers"]["Authorization"].encode())],
        "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
    }
    sent = []

    async def main():
        got_chunk = anyio.Event()
        requested = False

        async def receive():
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": body, "more_body": False}
            await got_chunk.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                if spec_version == "2.4" and got_chunk.is_set():
                    raise OSError("client went away")
                got_chunk.set()

        await env["api"].app(scope, receive, send)

    return main, sent


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_lock_is_released_when_the_client_disconnects(env, spec_version):
    one = env["sessions"][0]
    graph = env["graph"]
    graph.blocking.add(one)
    graph.events = 3
    main, sent = raw_chat(env, one, spec_version)
    # The gate opens once the client has gone: the step that was running
    # finishes, then the generator is closed and only then the lock goes.
    opener = threading.Thread(target=lambda: (graph.started.wait(10), graph.go.set()))
    opener.start()
    try:
        anyio.run(main)
    except OSError:
        pass  # 2.4 surfaces the dead client as ClientDisconnect/OSError
    except Exception as e:  # ClientDisconnect
        assert type(e).__name__ == "ClientDisconnect", e
    opener.join(10)
    assert graph.closed.wait(10)
    assert not graph.finished  # stopped midway, not run to completion
    deadline = time.monotonic() + 10  # released by the turn's finisher, once the step stopped
    while thread_locks.is_busy(one) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not thread_locks.is_busy(one)
    assert any(m["type"] == "http.response.start" and m["status"] == 200 for m in sent)


def test_a_turn_that_keeps_streaming_keeps_the_lock_past_the_ttl(env, monkeypatch):
    one = env["sessions"][0]
    clock = Clock()
    monkeypatch.setattr(thread_locks.impl, "clock", clock)
    graph = env["graph"]
    graph.events = 6

    def tick():  # 200 s between events: 1200 s in all, never 300 s idle
        clock.now += 200

    graph.tick = tick
    graph.blocking.add(one)
    # The gate is after the first event; open it, then hold the turn at its end.
    done_streaming = threading.Event()
    hold = threading.Event()
    real_stream = graph.stream

    def stream(input_state, config, stream_mode=None):
        yield from real_stream(input_state, config, stream_mode)
        done_streaming.set()
        assert hold.wait(10)

    monkeypatch.setattr(graph, "stream", stream)
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault("response", chat(env, one)))
    thread.start()
    assert graph.started.wait(10)
    graph.go.set()
    assert done_streaming.wait(10)
    assert clock.now - 1000.0 == 1200  # past the 300 s TTL in total

    busy = chat(env, one)
    assert busy.status_code == 409
    hold.set()
    thread.join(10)
    assert box["response"].status_code == 200
    assert not thread_locks.is_busy(one)


def test_a_silent_running_turn_past_the_ttl_is_never_taken_over(env, monkeypatch, caplog):
    """PR B took a silent holder over after the TTL, so a stale turn could
    write under the new holder. Now a running turn keeps its lock however
    long it is silent: a WARNING, and the newcomer gets 409."""
    one = env["sessions"][0]
    clock = Clock()
    monkeypatch.setattr(thread_locks.impl, "clock", clock)
    thread, box = start_live_turn(env, one)
    clock.now += 301  # no event for longer than the TTL
    env["graph"].blocking.discard(one)
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        second = chat(env, one)
    assert second.status_code == 409
    assert f"thread lock on {one} idle for 301 s but its turn is still running; not taken over" in caplog.text
    finish(env, thread)
    assert box["response"].status_code == 200 and events(box["response"])[-1]["type"] == "done"
    assert not thread_locks.is_busy(one)
    assert chat(env, one).status_code == 200


def test_deleting_a_live_thread_gets_409(env):
    one = env["sessions"][0]
    thread, _ = start_live_turn(env, one)
    response = env["client"].delete(f"/api/sessions/{one}", headers=env["headers"])
    assert response.status_code == 409 and response.json() == BUSY_BODY
    finish(env, thread)
    assert any(s["id"] == one for s in env["client"].get("/api/sessions", headers=env["headers"]).json())


def test_btw_does_not_take_the_thread_lock(env, monkeypatch):
    one = env["sessions"][0]
    monkeypatch.setattr(env["api"], "handle_btw", lambda query: iter(["side answer"]))
    thread, _ = start_live_turn(env, one)
    response = env["client"].post("/api/btw", headers=env["headers"], json={"message": "what is X?"})
    assert response.status_code == 200 and "side answer" in response.text
    finish(env, thread)
