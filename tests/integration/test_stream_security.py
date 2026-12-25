"""What leaves the server while a turn streams, when it fails, and afterwards:
events, stored answers, history, logs, /btw, and the concurrency slot. All
secrets are made up."""

import json
import logging

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend.deadlines import Work
from backend.guardrails import ratelimit
from backend.guardrails.output import redact
from backend.memory import store
from backend.thread_lock import thread_locks
from tests.integration.test_interrupted_recovery import env as recovery_env  # noqa: F401 (the real compiled graph)

R = "[redacted]"
KEY = "sk-FAKEfake0123FAKEfake0123"
OWN = "correct horse; battery-staple 42!"  # the app's own secret: matches no known format
PROVIDER_TEXT = f"401 body: key {KEY} at /srv/app/secret.py postgres://u:pw@db/x question was: hello"


@pytest.fixture(autouse=True)
def own_secret(monkeypatch):
    monkeypatch.setenv("QDRANT_API_KEY", OWN)


class AIMessageChunk:
    def __init__(self, content):
        self.content = content


class FakeGraph:
    """Streams `pieces` (an exception is raised there), then holds `values`."""

    def __init__(self):
        self.pieces, self.values = ["An answer."], {"answer": "An answer."}

    def stream(self, input_state, config, stream_mode=None):
        for piece in self.pieces:
            if isinstance(piece, Exception):
                raise piece
            yield ("messages", (AIMessageChunk(piece), {"langgraph_node": "generate_answer"}))

    def get_state(self, config):
        return type("State", (), {"values": self.values})()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    graph = FakeGraph()
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "recover_thread", lambda graph, config: False)
    real_name = api.generate_session_name
    monkeypatch.setattr(api, "generate_session_name", lambda m: "T")
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    client = TestClient(api.app, raise_server_exceptions=False)
    signup = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()
    headers = {"Authorization": f"Bearer {signup['token']}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]
    return type("Env", (), dict(api=api, client=client, headers=headers, sid=sid, graph=graph, real_name=real_name,
                                user_id=signup["user"]["id"], sessions=tmp_path / "sessions.json"))


def post(env, path, body, headers=None):
    return env.client.post(path, headers=env.headers if headers is None else headers, json=body)


def chat(env, message="hello"):
    return post(env, f"/api/sessions/{env.sid}/chat", {"message": message})


def btw(env, message="hello"):
    return post(env, "/api/btw", {"message": message})


def events(response):
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def shown(response):
    return "".join(e["content"] for e in events(response) if e["type"] == "token")


def nothing_held(env):
    return (ratelimit.chat_slots.held(env.user_id), thread_locks.is_busy(env.sid), env.api.active_streams()) == (0, False, 0)


# ── Events of a chat turn ────────────────────────────────────────────────────

def test_shown_sent_and_remembered_answer_are_the_same_redacted_text(env):
    raw = f"The key {KEY}, the other {OWN}. End {OWN[:12]}"
    env.graph.pieces = [raw[i:i + 5] for i in range(0, len(raw), 5)]
    env.graph.values = {"answer": raw}
    response = chat(env)
    expected = f"The key {R}, the other {R}. End {R}"
    assert shown(response) == expected == events(response)[-1]["answer"]
    assert store.pending_turns(env.user_id)[0]["assistant_answer"] == expected


def test_the_graph_state_is_clean_at_every_depth_and_only_what_is_listed(env):
    class Strange:
        def __repr__(self):
            return KEY

    env.graph.values = {
        "answer": "An answer.", "route": "retrieve", "query": f"q {KEY}", "claim_source": f"c {OWN}",
        "session_id": env.sid, "user_id": env.user_id, "turn_start_id": "t-1", "a_new_field": KEY,
        "memory_context": f"<user_memory>{KEY}</user_memory>",
        "memory_debug": {"skills": [{"text": [KEY, {"deep": OWN}]}], "score": float("nan"), "n": 2, "odd": Strange(),
                         KEY: "a", f"x{OWN}": "b", 7: "c"},
        "messages": [HumanMessage("." * 290 + KEY), AIMessage([{"type": "text", "text": "y" * 270 + OWN}])],
        "retrieved_docs": [
            Document(page_content="." * 285 + KEY, metadata={
                "title": f"Paper {KEY}", "page": 3, "section": "Method", "retrieval_score": 0.5, "suspicious": False,
                "source": "/var/folders/tmp/upload.pdf", "file_path": "/var/folders/tmp/upload.pdf", "doc_id": "d"}),
            Document(page_content="web", metadata={"url": "https://example.com/a", "source": "https://example.com/a"})],
    }
    response = chat(env)
    state = events(response)[-1]["graph_state"]
    assert state == {
        "answer": "An answer.", "route": "retrieve", "query": f"q {R}", "claim_source": f"c {R}",
        "memory_context": R * 3,
        # A key that holds a secret (or is no text) is left out, so two of them cannot become one.
        "memory_debug": {"skills": [{"text": [R, {"deep": R}]}], "score": None, "n": 2, "odd": "<Strange>"},
        "messages": [{"type": "HumanMessage", "content": "." * 290 + R},
                     {"type": "AIMessage", "content": '[{"type": "text", "text": "' + "y" * 270 + R[:3]}],
        "retrieved_docs": [
            {"content": "." * 285 + R, "metadata": {
                "title": f"Paper {R}", "page": 3, "section": "Method", "retrieval_score": 0.5, "suspicious": False}},
            {"content": "web", "metadata": {"url": "https://example.com/a", "source": "https://example.com/a"}}],
    }
    # Cut at 300 characters only after redaction: not even the start of a secret.
    assert KEY[:6] not in response.text and OWN[:6] not in response.text and "/var/folders" not in response.text


def test_text_shortened_before_it_reaches_the_state_was_redacted_first():
    from backend import followup
    from backend.guardrails.input_guard import GuardVerdict, llm_check

    old = [HumanMessage("list"), AIMessage(f"- {'a' * 68} {KEY}\n- {'b ' * 145}{OWN}"), HumanMessage("the first one")]
    first = followup.resolve("explain the first one", old)
    second = followup.resolve("explain the second one", old)
    assert first["preview"] == f"{'a' * 68} {R}" and KEY[:6] not in str(first)
    assert second["resolved"] and OWN[:6] not in str(second)

    verdict = GuardVerdict(action="block", reason="." * 180 + KEY)
    llm = type("Llm", (), {"with_structured_output": lambda self, *a, **k: self, "invoke": lambda self, m: verdict})()
    assert llm_check("x", llm=llm).reasons == ["llm:" + "." * 180 + R]


def test_a_chats_title_is_redacted_before_it_is_saved_and_when_it_is_listed(env, monkeypatch):
    monkeypatch.setattr(env.api, "generate_session_name", env.real_name)
    monkeypatch.setattr(env.api, "_rename_llm", type("Llm", (), {
        "invoke": staticmethod(lambda messages: AIMessage(f"About {KEY}"))})())
    assert events(chat(env))[-1]["session_name"] == f"About {R}"
    assert json.loads(env.sessions.read_text())[env.sid]["name"] == f"About {R}"

    # A title saved before that: clean in the list, unchanged in the file.
    env.api.update_sessions(lambda sessions: sessions[env.sid].update(name=f"Old {OWN}"))
    [listed] = env.client.get("/api/sessions", headers=env.headers).json()
    assert listed["name"] == f"Old {R}"
    assert json.loads(env.sessions.read_text())[env.sid]["name"] == f"Old {OWN}"


def test_a_failure_mid_answer_sends_the_error_and_never_what_was_held(env, caplog):
    caplog.set_level(logging.DEBUG)
    env.graph.pieces = ["It is ", OWN[:20], RuntimeError(PROVIDER_TEXT)]
    response = chat(env)
    assert events(response)[-2:] == [{"type": "token", "content": "It is "},
                                     {"type": "error", "message": env.api.TURN_FAILED_MESSAGE}]
    assert OWN[:7] not in response.text
    logged = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    assert f"chat turn on session {env.sid} failed: RuntimeError at " in logged
    assert not [part for part in (KEY, "401 body", "/srv/app", "postgres://", "question was") if part in logged]
    assert not store.pending_turns(env.user_id) and nothing_held(env)


def test_the_next_answer_knows_nothing_of_a_failed_one(env):
    env.graph.pieces = [OWN[:20], RuntimeError("no")]
    chat(env)
    env.graph.pieces = [OWN[20:]]  # with the first half still held, this would complete the secret
    assert shown(chat(env)) == OWN[20:]


@pytest.mark.parametrize("kind", ["chat", "btw"])
def test_a_client_that_leaves_ends_the_redaction_and_nothing_held_is_sent(env, monkeypatch, kind):
    made = []
    real = env.api.StreamRedactor
    monkeypatch.setattr(env.api, "StreamRedactor", lambda: made.append(real()) or made[-1])
    pieces = ["It is ", OWN[:20], " and so on"]
    if kind == "chat":
        monkeypatch.setattr(thread_locks.impl, "write_allowed", lambda *a: True)
        env.graph.pieces = pieces
        lease = type("Lease", (), {"token": "t", "work": Work(180)})()
        stream = env.api._chat_events(env.sid, {"is_named": True}, env.api.ChatRequest(message="q"),
                                      {"id": env.user_id}, lease)
    else:
        monkeypatch.setattr(env.api, "handle_btw", raising(*pieces))
        box = []
        monkeypatch.setattr(env.api, "ClosingStreamingResponse", lambda events, **k: box.append(events))
        env.api._btw_response(env.api.BtwRequest(message="q"), {"id": env.user_id})
        [stream] = box
    while "It is " not in next(stream):
        pass
    made[0].feed(OWN[:20])
    stream.close()  # what the server does when the client is gone
    assert (made[0].feed("x"), made[0].finish(), len(made)) == ("", "", 1)


# ── Stored and historical answers ────────────────────────────────────────────

def test_a_new_answer_is_stored_redacted(recovery_env, monkeypatch):
    env = recovery_env
    real = env.model.invoke
    monkeypatch.setattr(env.model, "invoke", lambda m: AIMessage(
        content=f"{real(m).content} Key {KEY}, own {OWN}. Cited [Source: Nowhere]. Ends {OWN[:12]}"))
    from backend import api
    remembered = []
    monkeypatch.setattr(api, "log_turn", lambda user, sid, message, answer, *rest: remembered.append(answer))
    response = env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": f"is {KEY} ok?"})
    done = events(response)[-1]
    state = env.graph.get_state(env.config).values
    # Sent, stored and remembered: one text, and redacting it again changes nothing.
    assert done["type"] == "done"
    assert [done["answer"]] == remembered == [state["answer"]] == [state["messages"][-1].content] == [redact(done["answer"])]
    assert done["graph_state"]["answer"] == done["answer"] and "_Note:" in done["answer"]
    read = env.client.get(f"/api/sessions/{env.sid}/messages", headers=env.headers).json()
    assert read[-1]["content"] == done["answer"]
    # The note about the unknown source follows the answer: the cut-off secret before it is still gone.
    assert f"Key {R}, own {R}." in done["answer"] and f"Ends {R}" in done["answer"]
    assert KEY not in done["answer"] and OWN[:8] not in done["answer"]
    assert state["messages"][-2].content == f"is {KEY} ok?"  # the user's own words stay as they are


def test_a_paper_whose_title_looks_like_a_key_is_still_a_verified_citation(recovery_env, monkeypatch):
    from backend import rag_graph

    title = "sk-learn-contrib-imbalanced: a toolbox"
    env = recovery_env
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: [
        Document(page_content="chunk text", metadata={"title": title, "retrieval_score": 0.9})])
    real = env.model.invoke
    monkeypatch.setattr(env.model, "invoke", lambda m: real(m) and AIMessage(content=f"It helps [Source: {title}]"))
    response = env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": "does it help?"})
    assert events(response)[-1]["answer"] == f"It helps [Source: {R}: a toolbox]"


def test_an_old_answer_is_redacted_when_read_and_kept_as_stored(recovery_env):
    env = recovery_env
    old = [HumanMessage(f"my key {KEY}"), AIMessage(f"Yes: {KEY} and {OWN}")]
    env.graph.update_state(env.config, {"messages": old}, as_node="prune_history")
    read = env.client.get(f"/api/sessions/{env.sid}/messages", headers=env.headers).json()
    assert [m["content"] for m in read] == [f"my key {KEY}", f"Yes: {R} and {R}"]
    assert [m.content for m in env.graph.get_state(env.config).values["messages"]] == [m.content for m in old]


# ── /btw ─────────────────────────────────────────────────────────────────────

def raising(*pieces):
    def answer(query):
        for piece in pieces:
            if isinstance(piece, Exception):
                raise piece
            yield piece
    return answer


def test_btw_is_redacted_from_the_first_token(env, monkeypatch):
    raw = f"{KEY} and {OWN}. End {OWN[:12]}"
    monkeypatch.setattr(env.api, "handle_btw", raising(*raw))
    response = btw(env)
    assert shown(response) == f"{R} and {R}. End {R}"
    assert [e["type"] for e in events(response)].count("done") == 1 and events(response)[-1] == {"type": "done"}


@pytest.mark.parametrize("before", [[], ["It is ", OWN[:20]]], ids=["before the first token", "midway"])
def test_btw_failure_ends_in_one_error_and_no_done(env, monkeypatch, caplog, before):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(env.api, "handle_btw", raising(*before, RuntimeError(PROVIDER_TEXT)))
    response = btw(env)
    assert events(response) == [{"type": "token", "content": "It is "}] * bool(before) + [
        {"type": "error", "message": env.api.TURN_FAILED_MESSAGE}]
    logged = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    assert "/btw answer failed: RuntimeError at " in logged and KEY not in logged and "postgres://" not in logged
    assert not store.pending_turns(env.user_id) and nothing_held(env)


# ── The concurrency slot ─────────────────────────────────────────────────────

INVALID = [{"json": {}}, {"json": {"message": 7}}, {"content": b"{broken", "headers": {"Content-Type": "application/json"}}]


@pytest.mark.parametrize("path", ["/api/sessions/{sid}/chat", "/api/btw"])
def test_a_request_that_never_runs_takes_no_slot(env, monkeypatch, path):
    taken = []
    real = ratelimit.chat_slots.acquire
    monkeypatch.setattr(ratelimit.chat_slots, "acquire", lambda *a: taken.append(1) or real(*a))
    path = path.format(sid=env.sid)
    for bad in INVALID * 3:
        headers = {**env.headers, **bad.get("headers", {})}
        assert env.client.post(path, **{**bad, "headers": headers}).status_code == 422
    assert post(env, path, {"message": "hi"}, headers={}).status_code == 401
    assert taken == [] and nothing_held(env)
    monkeypatch.setattr(env.api, "handle_btw", raising("ok"))
    assert events(post(env, path, {"message": "hi"}))[-1]["type"] == "done"


@pytest.mark.parametrize("step", ["_require_owned_session", "check_input", "execution", "_chat_events", "_Turn", "_TurnResponse"])
def test_a_failure_before_the_response_exists_gives_everything_back(env, monkeypatch, step):
    def fail(*args, **kwargs):
        raise RuntimeError("no")

    owner = thread_locks.impl if step == "execution" else env.api
    with monkeypatch.context() as patch:
        patch.setattr(owner, step, fail)
        chat(env)
        assert nothing_held(env)
    assert events(chat(env))[-1]["type"] == "done"  # chat and slot are free again


def test_a_blocked_message_gives_its_slot_back_and_logs_no_model_text(env, monkeypatch, caplog):
    from backend.guardrails.input_guard import Decision

    monkeypatch.setattr(env.api, "check_input", lambda *a, **k: Decision("block", ["test", "llm:it says hunter2"], "x"))
    assert events(chat(env))[-1]["graph_state"]["guard"]["reasons"] == ["test", "llm:it says hunter2"]
    btw(env)
    assert nothing_held(env)
    assert caplog.text.count("(1 chars): test, llm\n") == 2 and "hunter2" not in caplog.text


def test_btw_that_cannot_build_its_response_gives_its_slot_back(env, monkeypatch):
    monkeypatch.setattr(env.api, "ClosingStreamingResponse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    assert btw(env).status_code == 500
    assert nothing_held(env)
