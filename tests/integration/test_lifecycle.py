"""Chat and /btw answers, document loads and memory jobs from start to
clean-up: whatever ends them, on both ASGI versions, and at shutdown. The
provider, the graph and the stores are fakes; steps wait at gates."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import pytest
from langchain_core.messages import AIMessageChunk

from backend import api, deadlines, guardrails, lifecycle, thread_lock
from backend.guardrails import ratelimit
from backend.memory import consolidate, store, vectors
from backend.models import EpisodeSummary, ExtractedFacts
from backend.thread_lock import thread_locks
from tests.fake_provider import BROKEN
from tests.integration.test_lock_loss import env  # noqa: F401 (a graph that is a fake)
from tests.integration.test_lock_loss import wait_for
from tests.unit.test_provider_transport import chat_model, provider  # noqa: F401

RESTARTING = {"type": "error", "code": "shutting_down",
              "message": "The server is restarting. Please ask again in a moment."}
KINDS = ["chat", "btw"]
TEXT = "Part one. "


class Caller(threading.Thread):
    """One request straight through ASGI, so the test decides when its client
    leaves. It checks what every request must keep: the body is read once and
    nobody reads the connection at the same time as somebody else."""

    def __init__(self, env, kind="chat", spec="2.3", on_event=lambda event: None):
        super().__init__(daemon=True)
        self.path = f"/api/sessions/{env.sid}/chat" if kind == "chat" else "/api/btw"
        self.headers, self.spec, self.on_event = env.headers, spec, on_event
        self.gone, self.status, self.events, self.problems = threading.Event(), None, [], []
        self.readers = 0

    def run(self):
        body = json.dumps({"message": "hello"}).encode()
        requests = [{"type": "http.request", "body": body, "more_body": False}]
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": self.spec}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": self.path, "raw_path": self.path.encode(),
            "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
            "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"authorization", self.headers["Authorization"].encode())],
        }

        async def receive():
            self.readers += 1
            if self.readers > 1:
                self.problems.append("two readers")
            try:
                if requests:
                    return requests.pop()
                while not self.gone.is_set():
                    await anyio.sleep(0.01)
                return {"type": "http.disconnect"}
            finally:
                self.readers -= 1

        async def send(message):
            if message["type"] == "http.response.start":
                self.status = message["status"]
            for line in message.get("body", b"").decode().splitlines():
                if line.startswith("data: "):
                    self.events.append(json.loads(line[6:]))
                    self.on_event(self.events[-1])

        try:
            anyio.run(api.app, scope, receive, send)
        except Exception as e:
            self.problems.append(e)

    def ended(self) -> list[dict]:
        self.join(15)
        assert not self.is_alive() and self.problems == []
        return [e for e in self.events if e["type"] in ("done", "error")]


def held(env):
    """The slot, the chat's lock and the entry in the registry."""
    return ratelimit.chat_slots.held(env.user_id), thread_locks.is_busy(env.sid), len(lifecycle.running.operations())


def answers_with(env, monkeypatch, kind, pieces):
    """`pieces()` is what the model says, to a chat's graph or to /btw."""
    if kind == "btw":
        monkeypatch.setattr(api, "handle_btw", lambda query: pieces())
        return

    def stream(input_state, config, stream_mode=None):
        for text in pieces():
            yield "messages", (AIMessageChunk(content=text), {"langgraph_node": "generate_answer"})

    monkeypatch.setattr(env.graph, "stream", stream)


@pytest.fixture
def order(monkeypatch):
    """What was given back, in order."""
    seen = []
    real_slot, real_remove = ratelimit.chat_slots.release, lifecycle.running.remove
    monkeypatch.setattr(ratelimit.chat_slots, "release", lambda *a: (seen.append("slot"), real_slot(*a))[1])
    monkeypatch.setattr(lifecycle.running, "remove", lambda o: (seen.append("entry"), real_remove(o))[1])
    return seen


def in_thread(fn, *args):
    thread = threading.Thread(target=fn, args=args, daemon=True)
    thread.start()
    return thread


def shut_down(grace=0.0, cancel_wait=5.0, clock=time.monotonic):
    return in_thread(lambda: anyio.run(lambda: api.shutdown(grace, cancel_wait, clock)))


@pytest.fixture
def stores(monkeypatch):
    """Which of the shared stores a shutdown closed."""
    closed = []
    monkeypatch.setattr(api, "checkpoints", SimpleNamespace(
        close=lambda deadline: closed.append("checkpoints") or True, check_available=lambda: None))
    lock = thread_locks.impl
    real_close = lock.close
    monkeypatch.setattr(lock, "close", lambda deadline=None: (closed.append("locks"), real_close(deadline=deadline))[1])
    return closed


# ── Whatever ends an answer, in every phase ──────────────────────────────────

PHASES = ["before the response", "message check", "first token", "streaming"]


def in_phase(env, monkeypatch, provider, kind, phase, spec="2.3"):
    """A request that is now waiting, in `phase`, for a real client library on
    a provider that will not answer."""
    server = provider(BROKEN["endless tokens" if phase == "streaming" else "silent"])
    model, asked = chat_model(server), []

    def pieces():
        asked.append(1)
        for chunk in model.stream("hi"):
            yield chunk.content * 40  # more than the redactor holds back

    answers_with(env, monkeypatch, kind, pieces)
    if phase == "message check":
        monkeypatch.setattr(api, "check_input", lambda message: model.invoke("is this safe?"))
    caller = Caller(env, kind, spec)
    if phase == "before the response":
        caller.gone.set()
    caller.start()
    if phase == "streaming":
        wait_for(lambda: [e for e in caller.events if e["type"] == "token"])
    elif phase != "before the response":
        wait_for(lambda: server.requests)
    return caller, asked


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_client_that_leaves_ends_the_work_at_once(env, monkeypatch, provider, order, kind, phase, spec):  # noqa: F811
    started = time.monotonic()
    caller, asked = in_phase(env, monkeypatch, provider, kind, phase, spec)
    before = len(caller.events)
    caller.gone.set()
    wait_for(lambda: held(env) == (0, False, 0))
    assert time.monotonic() - started < 5  # the provider's limits here are 6 s and more
    assert caller.ended() == [] and len(caller.events) <= before + 1  # nothing is said to a client that has left
    assert order == ["slot", "entry"] and env.calls["log_turn"] == env.calls["named"] == 0
    assert asked == [] or phase != "message check"


@pytest.mark.parametrize("phase", PHASES[1:])
@pytest.mark.parametrize("kind", KINDS)
def test_a_shutdown_tells_the_client_and_ends_the_work(env, monkeypatch, provider, order, stores, kind, phase):  # noqa: F811
    caller, asked = in_phase(env, monkeypatch, provider, kind, phase)
    stopping = shut_down()
    assert caller.ended() == [RESTARTING] and caller.events[-1] == RESTARTING
    stopping.join(5)
    assert not stopping.is_alive() and held(env) == (0, False, 0) and order == ["slot", "entry"]
    assert stores == ["checkpoints", "locks"] and env.calls["log_turn"] == 0
    assert asked == [] or phase != "message check"  # no model call after the shutdown began


def test_btw_touches_no_chat_and_no_memory(env, monkeypatch):
    for name in ("log_turn", "maybe_consolidate", "update_sessions", "recover_thread", "_touch_finished"):
        monkeypatch.setattr(api, name, lambda *a, name=name: pytest.fail(name))
    monkeypatch.setattr(api, "graph", None)
    monkeypatch.setattr(thread_locks.impl, "acquire", lambda sid: pytest.fail("a lock"))
    monkeypatch.setattr(api, "handle_btw", lambda query: iter([TEXT]))
    before = env.sessions.read_bytes()
    caller = Caller(env, "btw")
    caller.start()
    assert caller.ended() == [{"type": "done"}] and env.sessions.read_bytes() == before


@pytest.mark.parametrize("pieces", [[], [TEXT * 20]], ids=["before the first token", "midway"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_failing_provider_is_one_error_and_everything_is_given_back(env, monkeypatch, order, kind, pieces):
    def fails():
        yield from pieces
        raise RuntimeError("no")

    answers_with(env, monkeypatch, kind, fails)
    caller = Caller(env, kind)
    caller.start()
    assert caller.ended() == [{"type": "error", "message": api.TURN_FAILED_MESSAGE}]
    assert held(env) == (0, False, 0) and order == ["slot", "entry"]


@pytest.mark.parametrize("kind", KINDS)
def test_an_answer_that_is_complete_survives_a_shutdown(env, monkeypatch, kind):
    """Cancelled at each event, the last tokens and the done included."""
    monkeypatch.setattr(api, "StreamRedactor", lambda: SimpleNamespace(
        feed=lambda text: "", finish=lambda: TEXT, abort=lambda: None))  # all text comes at the very end
    answers_with(env, monkeypatch, kind, lambda: iter([TEXT]))
    if kind == "chat":  # complete, and writing its memory
        monkeypatch.setattr(api, "log_turn", lambda *a, **k: (lifecycle.running.cancel_all(),
                                                              env.calls.__setitem__("log_turn", 1)))
    caller = Caller(env, kind, on_event=lambda event: kind == "chat" and event["type"] == "token"
                    or lifecycle.running.cancel_all())
    caller.start()
    [last] = caller.ended()
    assert last["type"] == "done" and caller.events[-1] == last
    assert env.calls["log_turn"] == (kind == "chat") and held(env) == (0, False, 0)


def test_a_step_that_ends_during_the_cancel_still_finds_the_reason(env):
    """The cancel is slow, and the step it interrupts is not."""
    answer = api._Answer(api.chat_rate_limit({"id": env.user_id}), 30)
    entered, real = threading.Event(), answer.work.interrupt
    answer.work.interrupt = lambda reason: (real(reason), time.sleep(0.3))[0]

    def events():
        entered.set()
        deadlines.pause(10)
        yield "never"

    response, got = answer.response(events()), []

    async def read():
        async for event in response.body_iterator:
            got.append(event)

    reading = in_thread(anyio.run, read)
    assert entered.wait(5)
    answer.cancel()
    reading.join(5)
    assert got == [api._sse(RESTARTING)] and held(env) == (0, False, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_follows_the_last_event(env, kind):
    """Even if the generator does not end by itself."""
    slot = api.chat_rate_limit({"id": env.user_id})
    answer = api._Turn(slot, env.sid) if kind == "chat" else api._Answer(slot, 30)
    if kind == "chat":
        answer.take_lock()

    def events():
        yield api._sse({"type": "done"})
        yield api._sse(RESTARTING)

    async def read():
        got = []
        async for event in answer.response(events()).body_iterator:
            got.append(event)
            answer.cancel()
        return got

    assert anyio.run(read) == [api._sse({"type": "done"})] and held(env) == (0, False, 0)


def test_no_title_is_asked_for_once_the_shutdown_has_begun(env, monkeypatch):
    monkeypatch.setattr(api, "log_turn", lambda *a, **k: lifecycle.running.drain())
    caller = Caller(env)
    caller.start()
    [done] = caller.ended()
    assert done["type"] == "done" and done["session_name"] is None and env.calls["named"] == 0


# ── Clean-up: once, in order, and never too early ────────────────────────────

def an_answer(env, kind, events, order):
    slot = api.chat_rate_limit({"id": env.user_id})
    answer = api._Turn(slot, env.sid) if kind == "chat" else api._Answer(slot, 30)
    if kind == "chat":
        answer.take_lock()
        real = answer.locks.release
        answer.locks.release = lambda *a: (order.append("lock"), real(*a))[1]
    return answer, answer.response(events)


@pytest.mark.parametrize("kind", KINDS)
def test_every_ending_at_once_cleans_up_once(env, order, kind):
    """The client leaves, the deadline passes and the server shuts down, all
    while a step runs, each through the path it really takes."""
    entered, gate = threading.Event(), threading.Event()

    def events():
        try:
            entered.set()
            gate.wait(10)
            yield api._sse({"type": "token", "content": "late"})
        finally:
            order.append("provider")

    answer, response = an_answer(env, kind, events(), order)
    got, barrier = [], threading.Barrier(5)

    async def read():
        async for event in response.body_iterator:
            got.append(event)

    reading = in_thread(anyio.run, read)
    assert entered.wait(5)
    answer.work._end = 0  # the deadline has passed

    def at_once(end):
        barrier.wait()
        end()

    threads = [in_thread(at_once, end) for end in (
        answer.cancel, answer.cancel, lambda: anyio.run(answer.finish), lambda: anyio.run(answer.finish))]
    barrier.wait()
    time.sleep(0.1)
    assert held(env) == (1, kind == "chat", 1) and order == []  # the step still runs: nothing is given back
    gate.set()
    for thread in (*threads, reading):
        thread.join(10)
    assert answer.finished.wait(5) and held(env) == (0, False, 0)
    assert order == ["provider", "slot"] + ["lock"] * (kind == "chat") + ["entry"]
    assert len(got) == 1 and answer.state == api.CLEANED


@pytest.mark.parametrize("kind", KINDS)
def test_a_helper_thread_keeps_everything_until_it_returns(env, monkeypatch, order, caplog, kind):
    """The history summary has timed out and the answer went on without it."""
    monkeypatch.setattr(api, "DB_LOCK_RELEASE_WAIT_S", 0.05)
    from backend.context import _executor
    gate = threading.Event()

    def pieces():
        deadlines.submit(_executor, gate.wait, 10)
        yield TEXT

    answers_with(env, monkeypatch, kind, pieces)
    caller = Caller(env, kind)
    caller.start()
    try:
        assert [e["type"] for e in caller.ended()] == ["done"]  # not held up by it
        assert held(env) == (1, kind == "chat", 1) and order == []
        wait_for(lambda: "a helper thread is still running" in caplog.text)
    finally:
        gate.set()
    wait_for(lambda: held(env) == (0, False, 0))
    assert order == ["slot", "entry"]


def test_a_late_clean_up_frees_nobody_elses_slot(env, monkeypatch):
    monkeypatch.setattr(guardrails, "RATE_CHAT_CONCURRENT", 1)
    old, _ = an_answer(env, "btw", iter(()), [])
    old.give_up()
    new, _ = an_answer(env, "btw", iter(()), [])
    old.give_up()
    old.slot.released = False
    old._finish()  # as if everything ran again
    assert held(env)[0] == 1 and lifecycle.running.operations() == [new._operation]
    new.give_up()


@pytest.mark.parametrize("broken", ["closing", "activity", "slot"])
def test_one_failing_step_does_not_stop_the_others(env, monkeypatch, order, broken):
    def fail(*args):
        raise RuntimeError("no")

    def events():
        try:
            yield api._sse({"type": "done"})
        finally:
            if broken == "closing":
                fail()

    answer, response = an_answer(env, "chat", events(), order)
    if broken == "activity":
        monkeypatch.setattr(api, "_touch_finished", fail)
    if broken == "slot":
        answer.slot.release = fail

    async def read():
        return [event async for event in response.body_iterator]

    anyio.run(read)
    assert held(env) == (int(broken == "slot"), False, 0)
    assert order == ["slot"] * (broken != "slot") + ["lock", "entry"]


@pytest.fixture
def stubborn(env, monkeypatch):
    """The chat's lock cannot be released until this is set."""
    monkeypatch.setattr(thread_lock, "RELEASE_RETRY_S", 0.02)
    monkeypatch.setattr(thread_lock, "RELEASE_RETRY_MAX_S", 0.04)
    repaired, lock = threading.Event(), thread_locks.impl
    real = lock.release
    monkeypatch.setattr(lock, "release", lambda sid, token: repaired.is_set() and real(sid, token))
    yield repaired
    repaired.set()


def test_a_lock_that_cannot_be_released_keeps_its_chat_busy_but_not_the_slot(env, stubborn):
    first = Caller(env)
    first.start()
    assert [e["type"] for e in first.ended()] == ["done"]
    assert held(env) == (0, True, 1) and env.sid in thread_locks.impl._holders  # still owned, and it says so
    second = Caller(env)
    second.start()
    assert second.ended() == [] and second.status == 409 and held(env) == (0, True, 1)
    stubborn.set()
    wait_for(lambda: held(env) == (0, False, 0))
    third = Caller(env)
    third.start()
    assert [e["type"] for e in third.ended()] == ["done"]


@pytest.mark.parametrize("kind", ["delete", "load"])
def test_a_delete_or_load_stays_registered_until_its_lock_is_released(env, monkeypatch, stubborn, kind):
    monkeypatch.setattr(api, "_delete_session", lambda *a: {})
    monkeypatch.setattr(api, "load_webpage", lambda url: [])
    monkeypatch.setattr(api, "add_paper", lambda *a: None)
    monkeypatch.setattr(api, "count_chunks", lambda sid: 0)
    path, body = ("", {}) if kind == "delete" else ("/documents/urls", {"json": {"urls": ["https://a.example"]}})
    response = env.client.request("DELETE" if kind == "delete" else "POST", f"/api/sessions/{env.sid}{path}",
                                  headers=env.headers, **body)
    assert response.status_code == 200 and held(env) == (0, True, 1)
    stubborn.set()
    wait_for(lambda: held(env) == (0, False, 0))


def test_a_shutdown_closes_a_lock_whose_release_keeps_failing(env, stubborn, stores, caplog):
    caller = Caller(env)
    caller.start()
    caller.ended()
    assert held(env) == (0, True, 1)
    stopping = shut_down(0.2, 0)
    time.sleep(0.05)
    assert stores == []  # the retry is given its time first
    stopping.join(5)
    assert not stopping.is_alive() and stores == ["checkpoints", "locks"]
    assert "left to the process exit" not in caplog.text  # nothing works for it any more


# ── Before there is a response ───────────────────────────────────────────────

@pytest.mark.parametrize("kind", KINDS)
def test_a_response_that_never_runs_is_cleaned_up_by_the_shutdown(env, order, kind):
    answer, _ = an_answer(env, kind, iter(()), order)
    lifecycle.running.cancel_all()
    assert answer.finished.wait(5) and held(env) == (0, False, 0)
    assert order == ["slot"] + ["lock"] * (kind == "chat") + ["entry"]


def test_a_shutdown_while_the_chat_waits_for_its_lock_is_a_503(env, monkeypatch):
    lock = thread_locks.impl
    real = lock.acquire
    monkeypatch.setattr(lock, "acquire", lambda sid: (lifecycle.running.cancel_all(), real(sid))[1])
    caller = Caller(env)
    caller.start()
    assert caller.ended() == [] and caller.status == 503
    assert held(env) == (0, False, 0) and env.graph.streams == 0


# ── Shutdown ─────────────────────────────────────────────────────────────────

def test_nothing_expensive_starts_once_the_shutdown_has_begun(env, monkeypatch):
    for name in ("check_input", "handle_btw", "load_webpage", "load_arxiv", "load_document", "add_paper",
                 "delete_session_vectors"):
        monkeypatch.setattr(api, name, lambda *a, name=name, **k: pytest.fail(name))
    monkeypatch.setattr(consolidate, "_run_if_due", lambda user_id: pytest.fail("a memory job"))
    anyio.run(lambda: api.shutdown(0, 0))
    chat, docs = f"/api/sessions/{env.sid}", f"/api/sessions/{env.sid}/documents"
    for method, path, body in [
        ("POST", f"{chat}/chat", {"json": {"message": "hi"}}), ("POST", "/api/btw", {"json": {"message": "hi"}}),
        ("DELETE", chat, {}), ("POST", f"{docs}/urls", {"json": {"urls": ["https://example.com"]}}),
        ("POST", f"{docs}/arxiv", {"json": {"query": "x"}}), ("POST", f"{docs}/files", {"files": {"files": b"x"}}),
    ]:
        response = env.client.request(method, path, headers=env.headers, **body)
        assert (response.status_code, response.json()) == (503, api.DRAINING_BODY), path
    assert consolidate.maybe_consolidate(env.user_id) is None
    assert held(env) == (0, False, 0)


def test_ready_is_never_said_once_the_shutdown_has_begun(env, monkeypatch):
    """It begins while the store is being asked."""
    monkeypatch.setattr(api, "checkpoints", SimpleNamespace(check_ready=lifecycle.running.drain))
    response = env.client.get("/api/ready")
    assert (response.status_code, response.json()) == (503, api.DRAINING_BODY) and "Retry-After" in response.headers


def test_an_upload_already_admitted_does_not_start_loading(env, monkeypatch):
    @asynccontextmanager
    async def received(request):
        lifecycle.running.drain()  # while the last bytes arrive
        yield [SimpleNamespace(filename="a.txt", file=None)]

    monkeypatch.setattr(api, "received_files", received)
    monkeypatch.setattr(api, "_upload_files", lambda *a: pytest.fail("it was loaded"))
    response = env.client.post(f"/api/sessions/{env.sid}/documents/files", headers=env.headers, files={"files": b"x"})
    assert response.status_code == 503 and held(env) == (0, False, 0)


def test_the_grace_is_waited_for_and_nothing_moves_the_deadline(stores):
    now, cancelled, seen = [1000.0], threading.Event(), []
    operation = lifecycle.running.add("x", cancel=cancelled.set)

    async def main():
        stopping = [api.begin_shutdown(10, 5, lambda: now[0])]
        seen.append(stopping[0].deadline)
        now[0] = 1009.0
        async with anyio.create_task_group() as tg:
            for _ in range(2):  # the lifespan's end, twice
                tg.start_soon(api.shutdown)
            stopping.append(api.begin_shutdown())  # a second signal
            await anyio.sleep(0.3)
            assert not cancelled.is_set() and stores == []
            now[0] = 1010.0
            with anyio.fail_after(5):
                while not cancelled.is_set():
                    await anyio.sleep(0.01)
            await anyio.sleep(0.2)
            assert stores == []  # still within the cancel phase
            now[0] = 1015.0
        assert stopping[0] is stopping[1] is api._shutdown
        seen.append(api._shutdown.deadline)

    anyio.run(main)
    assert seen == [1015.0 + api.CLOSE_LOCK_WAIT_S] * 2 and stores == ["checkpoints", "locks"]  # each once
    lifecycle.running.remove(operation)


@pytest.mark.parametrize("kind", ["chat", "delete", "load", "btw", "memory"])
def test_a_store_is_closed_only_when_nobody_uses_it(env, monkeypatch, stores, caplog, kind):
    """Each blocked in something no cancel can end, past the whole shutdown."""
    monkeypatch.setattr(api, "CLOSE_LOCK_WAIT_S", 0.2)
    monkeypatch.setattr(api, "DB_LOCK_RELEASE_WAIT_S", 0.1)
    entered, gate = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(10)
        return []

    if kind in KINDS:
        answers_with(env, monkeypatch, kind, blocked)
        worker = Caller(env, kind)
        worker.start()
    elif kind == "memory":
        monkeypatch.setattr(consolidate, "_run_if_due", blocked)
        worker = consolidate.maybe_consolidate(env.user_id)
    else:
        monkeypatch.setattr(api, "delete_session_vectors" if kind == "delete" else "load_webpage", blocked)
        monkeypatch.setattr(api.graph, "checkpointer", SimpleNamespace(delete_thread=lambda sid: None), raising=False)
        monkeypatch.setattr(api, "forget_session", lambda user, sid: None)
        path, body = (("", {}) if kind == "delete" else ("/documents/urls", {"json": {"urls": ["https://a.example"]}}))
        worker = in_thread(lambda: env.client.request(
            "DELETE" if kind == "delete" else "POST", f"/api/sessions/{env.sid}{path}", headers=env.headers, **body))
    assert entered.wait(5)
    try:
        stopping = shut_down(0, 0.1)
        stopping.join(5)
        assert not stopping.is_alive()  # it does not wait for ever
        uses_none = kind in ("btw", "memory")
        assert stores == (["checkpoints", "locks"] if uses_none else [])
        assert ("chat locks stay held until the process exits" in caplog.text) is not uses_none
        assert "left to the process exit: " in caplog.text and len(lifecycle.running.operations()) == 1
        if not uses_none:
            assert thread_locks.is_busy(env.sid)
    finally:
        gate.set()
    worker.join(10)
    wait_for(lambda: held(env) == (0, False, 0))


def test_a_store_is_closed_as_soon_as_its_last_user_stops(env, monkeypatch, stores):
    entered, gate = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "delete_session_vectors", lambda sid: (entered.set(), gate.wait(10)))
    monkeypatch.setattr(api.graph, "checkpointer", SimpleNamespace(delete_thread=lambda sid: None), raising=False)
    monkeypatch.setattr(api, "forget_session", lambda user, sid: None)
    answer = []
    worker = in_thread(lambda: answer.append(env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers)))
    assert entered.wait(5)
    stopping = shut_down(0, 0)
    time.sleep(0.3)
    assert stores == [] and stopping.is_alive()
    gate.set()
    stopping.join(5)
    worker.join(5)
    assert stores == ["checkpoints", "locks"] and answer[0].status_code == 200  # a delete is never cancelled


# ── Document loads ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("how", ["files", "urls"])
def test_a_load_stops_between_two_documents_and_says_which_it_loaded(env, monkeypatch, how):
    added, opened, busy = [], [], []

    def add(docs, sid):
        lifecycle.running.cancel_all()  # in the middle of the first one's write
        added.append(sid)
        busy.append(held(env))

    monkeypatch.setattr(api, "add_paper", add)
    monkeypatch.setattr(api, "count_chunks", lambda sid: 0)
    for name in ("load_document", "load_webpage"):
        monkeypatch.setattr(api, name, lambda source: opened.append(source) or [])
    path = f"/api/sessions/{env.sid}/documents/{how}"
    if how == "files":
        files = [("files", (f"{n}.txt", b"some text")) for n in "abc"]
        response = env.client.post(path, headers=env.headers, files=files)
    else:
        response = env.client.post(path, headers=env.headers, json={"urls": [f"https://{n}.example" for n in "abc"]})
    assert [(r["status"], r.get("error")) for r in response.json()] == [
        ("ok", None)] + [("error", "The server is restarting. Please try again in a moment.")] * 2
    assert len(added) == len(opened) == 1 and busy == [(0, True, 1)] and held(env) == (0, False, 0)


def test_a_paper_downloaded_during_the_shutdown_is_not_indexed(env, monkeypatch):
    monkeypatch.setattr(api, "load_arxiv", lambda query: lifecycle.running.cancel_all() or [])
    monkeypatch.setattr(api, "add_paper", lambda *a: pytest.fail("it was indexed"))
    response = env.client.post(f"/api/sessions/{env.sid}/documents/arxiv", headers=env.headers, json={"query": "x"})
    assert (response.status_code, response.json()) == (503, api.DRAINING_BODY)


# ── Memory jobs ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("phase", ["extraction", "write", "failing write"])
def test_a_memory_job_is_stopped_before_it_writes_or_after(env, monkeypatch, make_llm, fake_backends, seed, phase):
    """Two chats to remember; the shutdown comes during the first one."""
    monkeypatch.setattr(consolidate, "MEMORY_CONSOLIDATE_EVERY", 1)
    user, validated, upserts = "u-1", [], []
    for sid in ("s-1", "s-2"):
        seed.turns(user, sid, ["I work on dense retrieval for robots."])

    def extract(messages):
        if phase == "extraction":
            lifecycle.running.cancel_all()
        return ExtractedFacts(facts=[])

    real_upsert = vectors.upsert_episode

    def upsert(*args):
        lifecycle.running.cancel_all()
        upserts.append(args)
        if phase == "failing write":
            raise RuntimeError("Qdrant is down")
        return real_upsert(*args)

    summary = EpisodeSummary(summary="Works on retrieval.", topics=[], papers_discussed=[])
    monkeypatch.setattr(consolidate, "memory_llm", make_llm({EpisodeSummary: [summary], ExtractedFacts: [extract]}))
    monkeypatch.setattr(consolidate.validate, "validate_batch", lambda llm, c: validated.append(1) or [])
    monkeypatch.setattr(vectors, "upsert_episode", upsert)
    job = consolidate.maybe_consolidate(user)
    job.join(10)
    assert not job.is_alive() and lifecycle.running.operations() == []
    pending = store.pending_turns(user)
    if phase == "extraction":  # nothing validated, nothing written, nothing counted as a failure
        assert validated == [] and upserts == [] and store.list_episodes(user) == []
        assert len(pending) == 2
    elif phase == "failing write":  # a failure as always: nothing in SQL, both chats still to do
        left = store.pending_turns(user, now="9999")  # one waits for its next try
        assert upserts and store.list_episodes(user) == [] and sorted(t["attempts"] for t in left) == [0, 1]
        return
    else:  # the unit whose write had begun is whole; the next never started
        assert len(upserts) == len(store.list_episodes(user)) == 1 and len(pending) == 1
    assert [turn["attempts"] for turn in pending] == [0] * len(pending)
    assert not consolidate._lock_for(user).locked()


# ── A real uvicorn and a real SIGTERM ────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(tmp_path):
    """tests/support/signal_app.py as a child process, which is all it signals."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    environment = {
        **os.environ, "APP_GATE_FILE": str(tmp_path / "gate"), "APP_ENTERED_FILE": str(tmp_path / "entered"),
        "PAPEER_CHECKPOINTS_FILE": str(tmp_path / "cp.db"), "PAPEER_SESSIONS_FILE": str(tmp_path / "sessions.json"),
        "PAPEER_USERS_FILE": str(tmp_path / "users.json"), "PAPEER_MEMORY_DB": str(tmp_path / "memory.db"),
        "SHUTDOWN_GRACE_S": "1", "SHUTDOWN_CANCEL_WAIT_S": "3",
    }
    process = subprocess.Popen([sys.executable, "tests/support/signal_app.py", str(port), "5"], cwd=ROOT,
                               env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"

    def up():
        assert process.poll() is None, process.communicate()[0]
        try:
            return httpx.get(f"{url}/api/health", trust_env=False).status_code == 200
        except httpx.TransportError:
            return False

    try:
        wait_for(up, 30)
        yield SimpleNamespace(process=process, url=url)
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_reaches_connected_clients_before_uvicorn_cuts_them_off(server, number):
    with httpx.Client(base_url=server.url, trust_env=False, timeout=20) as client:
        token = client.post("/api/auth/signup", json={
            "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
        client.headers["Authorization"] = f"Bearer {token}"
        sid = client.post("/api/sessions").json()["id"]
        got, begun = {}, {kind: threading.Event() for kind in KINDS}

        def ask(kind, path):
            events = got.setdefault(kind, [])
            with client.stream("POST", path, json={"message": "hi"}) as response:
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))
                        begun[kind].set()

        threads = [in_thread(ask, "chat", f"/api/sessions/{sid}/chat"), in_thread(ask, "btw", "/api/btw")]
        assert all(event.wait(10) for event in begun.values())
        started = time.monotonic()
        server.process.send_signal(number)
        if number == signal.SIGTERM:  # (a second SIGINT tells uvicorn to stop waiting)
            time.sleep(0.5)
            server.process.send_signal(number)
        for thread in threads:
            thread.join(15)
        output = server.process.communicate(timeout=20)[0]
        took = time.monotonic() - started
    # Both were told, and nothing was cut: uvicorn's own limit (5 s) was never reached.
    assert got["chat"][-1] == got["btw"][-1] == RESTARTING, output
    assert "timeout graceful shutdown exceeded" not in output and "Traceback" not in output
    assert output.count("DRAIN True False") == output.count("DRAIN") == 1, output
    assert "Application shutdown complete" in output
    # The grace once, not twice; then uvicorn ends the process as it always does.
    assert 1 <= took < 4.5 and server.process.returncode in (-number, 0)
