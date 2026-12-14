"""A length typed by the user survives query_rewrite.

Runs the real compiled graph (router -> load_memory -> agent -> relevancy
check -> query_rewrite -> agent -> relevancy check -> generate_answer) with
every model stubbed. The agent answers without calling a tool, as in the real
".env" turn; the safety net then searches the papers, which find nothing, so
the relevancy check fails and the query is rewritten once before the canned
"no relevant information" answer.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend import memory, rag_graph
from backend.models import RouterDecision

# The rewritten query from the real ".env" turn.
ENV_REWRITE = ".env file purpose in software development for storing environment variables"


class StubLLM:
    """Plays query_rewrite (and, unused here, the answer model)."""

    def __init__(self, rewrite: str):
        self.rewrite = rewrite
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content=self.rewrite)


class AgentAnswersWithoutTools:
    def invoke(self, messages):
        return AIMessage(content="A .env file stores environment variables for an app.")


@pytest.fixture
def run_turn(tmp_path, monkeypatch):
    graph = rag_graph.build_graph(db_path=str(tmp_path / "cp.db"))
    monkeypatch.setattr(memory, "MEMORY_ENABLED", True)
    monkeypatch.setattr(rag_graph, "retrieval_llm", AgentAnswersWithoutTools())
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", AgentAnswersWithoutTools())
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: [])

    def run(message, *, stored, rewrite, corpus=("Paper A",), thread="t1", route="retrieve"):
        llm = StubLLM(rewrite)
        monkeypatch.setattr(rag_graph, "llm", llm)
        monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {
            "invoke": staticmethod(lambda _: RouterDecision(route=route)),
        })())
        debug = {"has_answer_preference": True, "answer_preference": stored} if stored else {}
        monkeypatch.setattr(rag_graph, "recall", lambda *a, **k: (
            "<user_memory>\n- [answer_preference] a preference\n</user_memory>", dict(debug), "",
        ))
        values = graph.invoke({
            "messages": [HumanMessage(content=message)], "session_id": "s", "query": message,
            "route": None, "retrieved_docs": [], "retrieval_attempts": 0, "is_relevant": None,
            "rewrite_count": 0, "deep": False, "corpus": list(corpus), "user_id": "u",
            "memory_context": "", "memory_debug": {}, "memory_hint": "",
        }, {"configurable": {"thread_id": thread}})
        return values, llm

    return run


@pytest.mark.parametrize("message, stored, mode, match", [
    ("explain the research methodology in short", "detailed", "short", "in short"),
    ("explain the research methodology in detail", "short", "detailed", "in detail"),
])
def test_typed_length_survives_the_rewrite(run_turn, message, stored, mode, match):
    values, llm = run_turn(message, stored=stored, rewrite="research methodology overview of the paper")
    assert values["rewrite_count"] == 1 and llm.calls == 1  # the turn really was rewritten
    assert values["query"] == "research methodology overview of the paper"
    # During the turn the rewrite was a "user" message (the real .env
    # sequence: user, answer, rewrite, answer, canned reply); once the turn
    # ends, only the user's message and the final answer are stored.
    assert [(type(m).__name__, m.content) for m in values["messages"]] == [
        ("HumanMessage", message), ("AIMessage", values["answer"])]
    debug = values["memory_debug"]
    assert values["original_query"] == message
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == (mode, "message", match)


def test_rewritten_query_is_never_the_source(run_turn):
    """The real ".env" turn. Even a rewrite that happens to contain a length
    phrase must not be read as the user's request."""
    message = "What is a .env file used for?"
    values, _ = run_turn(message, stored="short", rewrite=f"{ENV_REWRITE}, explained in detail")
    assert values["rewrite_count"] == 1
    assert values["query"].startswith(ENV_REWRITE)
    assert values["original_query"] == message
    debug = values["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == ("short", "stored", None)


def test_turn_without_rewrite_is_unchanged(run_turn):
    values, llm = run_turn("explain attention in short", stored="detailed", rewrite="unused",
                           corpus=(), route="direct_answer")
    assert values["rewrite_count"] == 0
    debug = values["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == ("short", "message", "in short")


def test_each_turn_captures_its_own_message(run_turn):
    run_turn("explain the research methodology in detail", stored="short", rewrite="methodology")
    values, _ = run_turn("What is a .env file used for?", stored="short", rewrite=ENV_REWRITE)
    assert values["original_query"] == "What is a .env file used for?"
    assert values["memory_debug"]["length_source"] == "stored"  # not the previous turn's "in detail"


def test_router_captures_the_message_on_every_route(monkeypatch):
    def state(text, corpus=()):
        return {"messages": [HumanMessage(content=text)], "corpus": list(corpus)}

    monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {
        "invoke": staticmethod(lambda _: RouterDecision(route="direct_answer")),
    })())
    assert rag_graph.router_node(state("which papers are loaded?")) == {
        "route": "list_papers", "original_query": "which papers are loaded?", "turn_start_id": None,
        "followup_ref": None, "retrieval_origins": 0}
    assert rag_graph.router_node(state("q in short", ["Paper A"])) == {
        "route": "retrieve", "original_query": "q in short", "turn_start_id": None, "followup_ref": None, "retrieval_origins": 0}
    assert rag_graph.router_node(state("hello")) == {
        "route": "direct_answer", "original_query": "hello", "turn_start_id": None, "followup_ref": None, "retrieval_origins": 0}
