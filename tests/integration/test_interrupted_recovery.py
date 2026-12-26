"""A turn that died midway is repaired on the next request (backend/recovery.py).

The real graph with every model stubbed. The stubs reject a history holding a
tool call without its results, as OpenAI does (400), so an unrepaired thread
fails here the way it fails in production.
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from backend import context, memory, rag_graph
from backend.models import RelevancyDecision, RouterDecision
from backend.recovery import INTERRUPTED_TEXT
from backend.thread_lock import thread_locks

FIRST_ANSWER = "Two options:\n- **Alpha**: dense retrieval.\n- **Beta**: sparse retrieval. [Source: Paper A]"


class DanglingToolCall(Exception):
    """What OpenAI answers with a 400."""


def assert_no_dangling_tool_call(messages):
    sent = [m for m in messages if isinstance(m, BaseMessage)]
    answered = {m.tool_call_id for m in sent if isinstance(m, ToolMessage)}
    for m in sent:
        for call in getattr(m, "tool_calls", None) or []:
            if call["id"] not in answered:
                raise DanglingToolCall(f"tool call {call['id']} has no tool result")


def call(call_id):
    return {"name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 2}, "id": call_id}


class Agent:
    def __init__(self):
        self.inputs = []

    def invoke(self, messages):
        assert_no_dangling_tool_call(messages)
        self.inputs.append(messages)
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="I have enough context.")
        return AIMessage(content="", tool_calls=[call(uuid.uuid4().hex)])


class Model:
    def __init__(self):
        self.inputs = []
        self.explode_on = None

    def invoke(self, messages):
        assert_no_dangling_tool_call(messages)
        self.inputs.append(messages)
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten")
        if self.explode_on and self.explode_on in messages[-1]["content"]:
            raise RuntimeError("upstream 500 from the model provider")
        return AIMessage(content=f"Answer {len(self.inputs)}. [Source: Paper A]")


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    graph = rag_graph.build_graph(db_path=str(tmp_path / "cp.db"))
    agent, model = Agent(), Model()
    monkeypatch.setattr(rag_graph, "retrieval_llm", agent)
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", agent)
    monkeypatch.setattr(rag_graph, "llm", model)
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {
        "invoke": staticmethod(lambda m: RelevancyDecision(is_relevant=True, reason="stub"))})())
    monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {
        "invoke": staticmethod(lambda q: RouterDecision(route="retrieve"))})())
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: [
        Document(page_content="chunk text", metadata={"title": "Paper A", "retrieval_score": 0.9})])
    monkeypatch.setattr(rag_graph, "recall", lambda *a, **k: ("", {}, ""))
    monkeypatch.setattr(memory, "MEMORY_ENABLED", True)
    logged = []
    monkeypatch.setattr(api, "log_turn", lambda user_id, sid, message, answer, route, message_at=None: logged.append(message))
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "generate_session_name", lambda message: "Recovery Test")

    client = TestClient(api.app)
    token = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]

    class Env:
        pass

    env = Env()
    env.graph, env.client, env.headers, env.sid = graph, client, headers, sid
    env.agent, env.model, env.logged = agent, model, logged
    env.config = {"configurable": {"thread_id": sid}}
    return env


def seed(env, tail, answer=None):
    """A thread with one finished turn, then an interrupted one: `tail`."""
    messages = [HumanMessage("which options are compared?"), AIMessage(FIRST_ANSWER)] + tail
    env.graph.update_state(env.config, {"messages": messages, "answer": answer}, as_node="prune_history")


def chat(env, message):
    response = env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": message})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    return events


def stored(env):
    return env.graph.get_state(env.config).values["messages"]


def assert_clean_pairs(messages):
    """[question, answer] pairs only: no tool calls, results, rewrites or drafts."""
    assert len(messages) % 2 == 0
    for question, answer in zip(messages[::2], messages[1::2]):
        assert isinstance(question, HumanMessage)
        assert isinstance(answer, AIMessage) and answer.content and not answer.tool_calls
    assert not any(isinstance(m, ToolMessage) for m in messages)


SHAPES = {
    "question only": [HumanMessage("what is Beta?")],
    "tool call without a result": [HumanMessage("what is Beta?"), AIMessage("", tool_calls=[call("c1")])],
    "partial tool results": [
        HumanMessage("what is Beta?"), AIMessage("", tool_calls=[call("c1"), call("c2")]),
        ToolMessage("Retrieved 2 chunk(s).", tool_call_id="c1")],
    "agent reply after results": [
        HumanMessage("what is Beta?"), AIMessage("", tool_calls=[call("c1")]),
        ToolMessage("Retrieved 2 chunk(s).", tool_call_id="c1"), AIMessage("I have enough context.")],
    "rewrite debris": [
        HumanMessage("what is Beta?"), AIMessage("", tool_calls=[call("c1")]),
        ToolMessage("Retrieved 0 chunk(s).", tool_call_id="c1"),
        HumanMessage("rewritten", id="rewrite-1"), AIMessage("", tool_calls=[call("c2")])],
}


@pytest.mark.parametrize("shape", list(SHAPES))
def test_next_request_repairs_the_interrupted_turn(env, shape):
    seed(env, SHAPES[shape])
    events = chat(env, "what is Alpha?")
    assert events[-1]["type"] == "done", events[-1]

    messages = stored(env)
    assert_clean_pairs(messages)
    assert [m.content for m in messages[::2]] == ["which options are compared?", "what is Beta?", "what is Alpha?"]
    assert messages[3].content == INTERRUPTED_TEXT
    assert messages[1].content == FIRST_ANSWER
    values = env.graph.get_state(env.config).values
    assert values["memory_debug"]["recovered_interrupted"] is True
    assert env.logged == ["what is Alpha?"]  # never the interrupted question

    chat(env, "and Gamma?")
    assert env.graph.get_state(env.config).values["memory_debug"]["recovered_interrupted"] is False
    assert_clean_pairs(stored(env))
    assert env.logged == ["what is Alpha?", "and Gamma?"]


def test_a_dangling_tool_call_never_reaches_the_model(env):
    seed(env, SHAPES["tool call without a result"])
    events = chat(env, "what is Alpha?")
    assert events[-1]["type"] == "done"
    assert env.agent.inputs and env.model.inputs  # both were called, and neither raised


def test_a_finished_answer_is_kept_when_only_the_clean_up_was_lost(env):
    final = "Beta is sparse retrieval. [Source: Paper A]"
    seed(env, [
        HumanMessage("what is Beta?"), AIMessage("", tool_calls=[call("c1")]),
        ToolMessage("Retrieved 2 chunk(s).", tool_call_id="c1"), AIMessage("I have enough context."),
        AIMessage(final),
    ], answer=final)
    chat(env, "what is Alpha?")
    messages = stored(env)
    assert_clean_pairs(messages)
    assert messages[3].content == final
    assert INTERRUPTED_TEXT not in [m.content for m in messages]


def test_a_follow_up_does_not_resolve_against_the_note(env):
    seed(env, SHAPES["question only"])
    chat(env, "explain the first one in simpler words")
    ref = env.graph.get_state(env.config).values["followup_ref"]
    assert ref["resolved"] is False and ref["reason"] == "no_previous_answer"


def test_the_summary_leaves_out_an_interrupted_turn():
    turns = [
        [HumanMessage("q1"), AIMessage("a1")],
        [HumanMessage("q2"), AIMessage(INTERRUPTED_TEXT, id="interrupted-x")],
        [HumanMessage("q3"), AIMessage("a3")],
    ]
    text = context._transcript(turns)
    assert "Turn 1:" in text and "Turn 3:" in text
    assert "Turn 2" not in text and "q2" not in text and INTERRUPTED_TEXT not in text


def visible(env):
    response = env.client.get(f"/api/sessions/{env.sid}/messages", headers=env.headers)
    assert response.status_code == 200
    return [(m["role"], m["content"]) for m in response.json()]


def test_get_messages_shows_the_note_before_any_repair_without_writing(env):
    seed(env, SHAPES["tool call without a result"])
    before = stored(env)
    assert visible(env) == [
        ("user", "which options are compared?"), ("assistant", FIRST_ANSWER),
        ("user", "what is Beta?"), ("assistant", INTERRUPTED_TEXT),
    ]
    assert stored(env) == before  # read-only


def test_get_messages_shows_no_note_while_the_thread_is_answering(env):
    seed(env, SHAPES["question only"])
    token = thread_locks.acquire(env.sid)  # a live turn holds the thread
    assert visible(env)[-1] == ("user", "what is Beta?")
    thread_locks.release(env.sid, token)
    assert visible(env)[-1] == ("assistant", INTERRUPTED_TEXT)


def test_an_error_inside_a_turn_ends_the_stream_and_the_next_request_repairs(env):
    chat(env, "which options are compared?")
    env.model.explode_on = "what is Beta?"
    events = chat(env, "what is Beta?")
    assert events[-1] == {"type": "error", "message": "Something went wrong while answering. Please ask again."}
    assert "upstream" not in json.dumps(events)
    assert env.logged == ["which options are compared?"]  # the failed turn is not logged
    assert env.graph.get_state(env.config).next  # the run stopped midway

    env.model.explode_on = None
    events = chat(env, "what is Alpha?")
    assert events[-1]["type"] == "done"
    messages = stored(env)
    assert_clean_pairs(messages)
    assert [m.content for m in messages[::2]] == ["which options are compared?", "what is Beta?", "what is Alpha?"]
    assert messages[3].content == INTERRUPTED_TEXT
    assert env.graph.get_state(env.config).values["memory_debug"]["recovered_interrupted"] is True
