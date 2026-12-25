"""Deadlines and cancellation of whole answers through the API: the real
compiled graph with a provider that misbehaves (tests/fake_provider.py), and a
graph blocked in work nothing can interrupt."""

import json
import math
import threading
import time

import anyio
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from qdrant_client.http.exceptions import ResponseHandlingException

from backend import api, context, deadlines, guardrails, lifecycle, rag_graph
from backend.guardrails import ratelimit
from backend.memory import consolidate, retrieve
from backend.recovery import INTERRUPTED_TEXT
from backend.thread_lock import thread_locks
from tests.fake_provider import BROKEN, stall
from tests.integration.test_interrupted_recovery import env as graph_env  # noqa: F401 (the real compiled graph)
from tests.integration.test_lock_loss import env as gate_env  # noqa: F401 (a graph that blocks at a gate)
from tests.integration.test_lock_loss import lose_lock, raw_chat, wait_for
from tests.unit.test_provider_transport import chat_model, provider  # noqa: F401

TIMED_OUT = {"type": "error", "code": "timed_out",
             "message": "This answer took too long and was stopped. Please ask again."}
real_generate_session_name = api.generate_session_name  # before any fixture replaces it


@pytest.fixture(autouse=True)
def turn_deadline(monkeypatch):
    monkeypatch.setattr(api, "CHAT_TURN_DEADLINE_S", 0.8)


def parse(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def ask(env, message="which options are compared?"):
    return parse(env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": message}).text)


def terminal(events):
    return [e for e in events if e["type"] in ("done", "error")]


def user_id(env):
    return env.client.get("/api/auth/me", headers=env.headers).json()["id"]


def nothing_held(env):
    return (ratelimit.chat_slots.held(user_id(env)), thread_locks.is_busy(env.sid), len(lifecycle.running.operations())) == (0, False, 0)


def stand_in(monkeypatch, name, call):
    monkeypatch.setattr(rag_graph, name, type("Calls", (), {"invoke": staticmethod(lambda *a, **k: call())})())


# Every node that calls a model, by the client it calls.
NODES = {"router": "router_chain", "agent": "retrieval_llm_required", "relevancy": "relevancy_llm", "answer": "llm"}


@pytest.mark.parametrize("how", ["silent", "endless tokens"])
@pytest.mark.parametrize("node", NODES)
def test_the_turns_deadline_stops_the_real_graph_in_every_node(graph_env, provider, monkeypatch, node, how):
    env, model = graph_env, chat_model(provider(BROKEN[how]))
    with monkeypatch.context() as patch:
        stand_in(patch, NODES[node], lambda: model.invoke("hi"))
        started = time.monotonic()
        events = ask(env)
        assert 0.7 < time.monotonic() - started < 3
    assert terminal(events) == [TIMED_OUT] and events[-1] == TIMED_OUT
    assert env.logged == [] and nothing_held(env)
    writes = len(list(env.graph.get_state_history(env.config)))
    time.sleep(0.3)
    assert len(list(env.graph.get_state_history(env.config))) == writes  # nothing still runs
    monkeypatch.setattr(api, "CHAT_TURN_DEADLINE_S", 30)
    assert terminal(ask(env, "and now?"))[0]["type"] == "done"  # the next question repairs the chat
    assert INTERRUPTED_TEXT in [m.content for m in env.graph.get_state(env.config).values["messages"]]


@pytest.mark.parametrize("path", ["tool", "direct"])
def test_a_search_that_timed_out_is_not_an_empty_result(graph_env, monkeypatch, path):
    env = graph_env
    monkeypatch.setattr(api, "CHAT_TURN_DEADLINE_S", 30)

    def late(**kwargs):
        raise ResponseHandlingException(httpx.ReadTimeout("late"))

    monkeypatch.setattr(rag_graph, "vs_search", late)
    if path == "direct":  # the agent made no tool call: the graph searches by itself
        stand_in(monkeypatch, "retrieval_llm_required", lambda: AIMessage("no"))
    events = ask(env)
    assert terminal(events) == [{"type": "error", "message": api.TURN_FAILED_MESSAGE}]
    assert env.logged == [] and env.model.inputs == []


def test_the_end_of_an_answer_is_no_failed_search(monkeypatch):
    """_search_papers turns errors into "nothing found"; this is not one."""
    work = deadlines.Work(30)
    work.cancel()
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: deadlines.pause(1))
    with deadlines.active(work), pytest.raises(deadlines.Stopped):
        rag_graph._search_papers({"session_id": "s"}, "q")


@pytest.mark.parametrize("ending", ["client leaves", "lock lost", "shutdown"])
def test_what_ends_a_turn_also_ends_its_provider_call(graph_env, provider, monkeypatch, ending):
    env, server = graph_env, provider(BROKEN["endless tokens"])
    monkeypatch.setattr(api, "CHAT_TURN_DEADLINE_S", 30)
    env.api, model, gone, got = api, chat_model(server), threading.Event(), []
    stand_in(monkeypatch, "retrieval_llm_required", lambda: model.invoke("hi"))
    named = []
    monkeypatch.setattr(api, "generate_session_name", lambda m: named.append(m) or "T")
    thread = threading.Thread(target=lambda: anyio.run(raw_chat(env, gone, lambda b: got.append(b.decode()))))
    thread.start()
    wait_for(lambda: server.requests)
    started = time.monotonic()
    if ending == "client leaves":
        gone.set()
    elif ending == "lock lost":
        lose_lock(env.sid)
    else:
        lifecycle.running.cancel_all()
    wait_for(lambda: nothing_held(env))
    assert time.monotonic() - started < 3
    thread.join(10)
    codes = [e.get("code") for e in terminal(parse("".join(got)))]
    assert codes == {"client leaves": [], "lock lost": ["lock_lost"], "shutdown": ["shutting_down"]}[ending]
    assert named == [] and env.logged == []


# ── The title ────────────────────────────────────────────────────────────────

@pytest.fixture
def titled(graph_env, provider, monkeypatch):  # noqa: F811
    """The real title call, to a provider that never answers."""
    graph_env.server = provider(stall)
    monkeypatch.setattr(api, "generate_session_name", real_generate_session_name)
    monkeypatch.setattr(api, "_rename_llm", chat_model(graph_env.server))
    monkeypatch.setattr(api, "CHAT_TITLE_DEADLINE_S", 1.5)
    return graph_env


def test_a_title_that_times_out_costs_only_the_title(titled):
    """Even though the turn's own deadline passes meanwhile."""
    started = time.monotonic()
    events = ask(titled, "what is DPR?")
    assert 1.4 < time.monotonic() - started < 4  # longer than the turn's 0.8 s
    [done] = terminal(events)
    assert done["type"] == "done" and done["answer"].startswith("Answer 1") and done["session_name"] == "New Session"
    assert titled.logged == ["what is DPR?"] and len(titled.server.requests) == 1
    assert titled.graph.get_state(titled.config).values["messages"][-1].content == done["answer"]
    assert nothing_held(titled)


def test_a_cancelled_turn_asks_for_no_title(titled, monkeypatch):
    """The client leaves after the answer was complete: it stays stored."""
    logged = []

    def leaves(*args):
        logged.append(args[2])
        deadlines._scope.get().work.cancel()

    monkeypatch.setattr(api, "log_turn", leaves)
    monkeypatch.setattr(api, "generate_session_name", lambda m: pytest.fail("a title was asked for"))
    ask(titled, "what is DPR?")
    assert logged == ["what is DPR?"]
    assert titled.graph.get_state(titled.config).values["answer"].startswith("Answer 1")


def test_leaving_during_the_title_ends_its_call(titled, monkeypatch):
    titled.api, gone = api, threading.Event()
    monkeypatch.setattr(api, "CHAT_TITLE_DEADLINE_S", 30)
    thread = threading.Thread(target=lambda: anyio.run(raw_chat(titled, gone)))
    thread.start()
    wait_for(lambda: titled.server.requests)
    started = time.monotonic()
    gone.set()
    wait_for(lambda: nothing_held(titled))
    assert time.monotonic() - started < 3 and titled.logged == ["hello"]
    thread.join(10)


# ── Work nothing can interrupt ───────────────────────────────────────────────

def test_the_user_is_told_in_time_and_blocked_work_keeps_its_slot(gate_env, monkeypatch, caplog):
    env = gate_env
    monkeypatch.setattr(guardrails, "RATE_CHAT_CONCURRENT", 1)
    monkeypatch.setattr(api, "DB_LOCK_RELEASE_WAIT_S", 0.2)
    monkeypatch.setattr(api, "CHAT_TURN_DEADLINE_S", 0.4)
    env.graph.gate, got = threading.Event(), []
    started = time.monotonic()
    anyio.run(raw_chat(env, threading.Event(), lambda b: got.append(b.decode())))
    assert time.monotonic() - started < 3
    assert terminal(parse("".join(got))) == [TIMED_OUT]
    # The graph still sits at the gate. However long that takes, it counts.
    now = time.monotonic()
    for later in (0, 121, 181, 3600):
        with monkeypatch.context() as patch:
            patch.setattr(time, "monotonic", lambda: now + later)
            assert ratelimit.chat_slots.acquire(env.user_id, 1) is None
    refused = env.client.post("/api/btw", headers=env.headers, json={"message": "hi"})
    assert refused.status_code == 429 and thread_locks.is_busy(env.sid)
    env.graph.gate.set()
    wait_for(lambda: ratelimit.chat_slots.held(env.user_id) == 0 and not thread_locks.is_busy(env.sid))
    assert env.graph.closed.is_set() and env.calls["log_turn"] == env.calls["named"] == 0
    assert "still running" in caplog.text


# ── /btw ─────────────────────────────────────────────────────────────────────

def test_btw_has_its_own_deadline(gate_env, provider, monkeypatch):
    model = chat_model(provider(BROKEN["endless tokens"]))

    def handle(query):
        for chunk in model.stream(query):
            yield chunk.content

    monkeypatch.setattr(api, "handle_btw", handle)
    monkeypatch.setattr(api, "CHAT_BTW_DEADLINE_S", 0.6)
    response = gate_env.client.post("/api/btw", headers=gate_env.headers, json={"message": "hi"})
    events = parse(response.text)
    assert events[0] == {"type": "token", "content": "a"} and terminal(events) == [TIMED_OUT]
    assert ratelimit.chat_slots.held(gate_env.user_id) == 0


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("leaves", ["before the stream", "while streaming"])
def test_btw_gives_its_slot_back_after_its_work_has_stopped(gate_env, monkeypatch, spec, leaves):
    """However early the client goes. Something else may still refer to the
    provider's stream (a traceback), so garbage collection must not matter."""
    order, kept = [], []

    def provider_stream():
        try:
            yield "a"
            yield "b"
            yield "c"
        finally:
            order.append("provider closed")

    def handle(query):
        kept.append(provider_stream())
        return kept[0]

    monkeypatch.setattr(api, "handle_btw", lambda q: (yield from handle(q)))
    slot = api.chat_rate_limit({"id": gate_env.user_id})
    real_release = slot.release
    slot.release = lambda: (order.append("slot released"), real_release())
    answer = api._Answer(slot, 90)
    response = answer.response(api._btw_events(api.BtwRequest(message="q"), {"id": gate_env.user_id}, answer.work))
    assert len(lifecycle.running.operations()) == 1
    sent = []

    async def send(message):
        sent.append(message)
        if spec == "2.4" and (leaves == "before the stream" or len(sent) == 3):
            raise OSError("gone")
        await anyio.sleep(0)

    async def receive():
        while leaves == "while streaming" and len(sent) < 3:
            await anyio.sleep(0.001)
        return {"type": "http.disconnect"}

    async def main():
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}}
        try:
            await response(scope, receive, send)
        except Exception as e:
            assert type(e).__name__ == "ClientDisconnect"

    anyio.run(main)
    assert order[-1] == "slot released" and order.count("slot released") == 1
    assert order.count("provider closed") == len(kept)
    assert (ratelimit.chat_slots.held(gate_env.user_id), len(lifecycle.running.operations())) == (0, 0)


# ── What runs beside an answer ───────────────────────────────────────────────

def test_the_history_summary_and_memory_recall_work_for_the_answer(monkeypatch):
    seen = []

    class Summary:
        def invoke(self, messages):
            seen.append(deadlines._scope.get())
            return type("Reply", (), {"content": "Summary."})()

    def memories(user_id, session_id):
        seen.append(deadlines._scope.get())
        return [], False

    monkeypatch.setattr(context, "summary_llm", Summary())
    monkeypatch.setattr(retrieve, "_stored_memory", memories)
    work = deadlines.Work(30)
    with deadlines.active(work):
        context.summarize("", [[HumanMessage("q"), AIMessage("a")]])
        retrieve.recall("u", "s", "q", "general")
    assert [scope and scope.work for scope in seen] == [work, work]


def test_background_memory_does_not_inherit_the_answers_deadline(monkeypatch):
    seen = []
    monkeypatch.setattr(consolidate, "_run_if_due", lambda user_id: seen.append(deadlines._scope.get()))
    with deadlines.active(deadlines.Work(0)):
        consolidate.maybe_consolidate("u").join(5)
    [scope] = seen
    assert scope.outer is None and scope.left() == math.inf
