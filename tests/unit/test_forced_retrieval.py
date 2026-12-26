"""A retrieve turn always searches before it answers.

Thread 2600ed29: the agent answered "explain the first one" with no tool
call, before and after a query rewrite, and the turn ended in "I wasn't able
to find relevant information" with retrieval_attempts=0. Now the first agent
call of a search must call a tool, a reply without one is replaced by a
direct paper search, and a resolved follow-up searches for its item directly.
"""

import logging
import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend import memory, rag_graph
from backend.models import RelevancyDecision, RouterDecision

NOT_FOUND = "I wasn't able to find relevant information"
CHUNK = Document(page_content="FooNet extends 2D alignment to 3D.",
                 metadata={"title": "Paper A", "retrieval_score": 0.9})


def tool_call(query="q"):
    return AIMessage(content="", tool_calls=[
        {"name": "retrieve_from_vectorstore", "args": {"query": query, "k": 2}, "id": uuid.uuid4().hex}])


class Required:
    """retrieval_llm_required. Calls the paper tool unless told to misbehave."""

    def __init__(self, calls_tool=True):
        self.calls_tool, self.calls = calls_tool, 0

    def invoke(self, messages):
        self.calls += 1
        return tool_call() if self.calls_tool else AIMessage(content="A draft answer that never searched.")


class Auto:
    """retrieval_llm after the first attempt: stops searching."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content="I have enough context.")


class Model:
    def __init__(self):
        self.answers = 0

    def invoke(self, messages):
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten query")
        self.answers += 1
        return AIMessage(content="Answer from the documents. [Source: Paper A]")


@pytest.fixture
def g(tmp_path, monkeypatch):
    graph = rag_graph.build_graph(db_path=str(tmp_path / "cp.db"))
    state = type("G", (), {})()
    state.required, state.auto, state.model = Required(), Auto(), Model()
    state.searches, state.router_calls, state.relevant = [], [], [True]
    state.docs = [CHUNK]
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", state.required)
    monkeypatch.setattr(rag_graph, "retrieval_llm", state.auto)
    monkeypatch.setattr(rag_graph, "llm", state.model)
    monkeypatch.setattr(rag_graph, "vs_search", lambda **k: state.searches.append(k["query"]) or list(state.docs))
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {"invoke": staticmethod(
        lambda m: RelevancyDecision(is_relevant=state.relevant.pop(0) if len(state.relevant) > 1
                                    else state.relevant[0], reason="stub"))})())
    monkeypatch.setattr(rag_graph, "router_chain", type("C", (), {"invoke": staticmethod(
        lambda q: state.router_calls.append(q["query"]) or RouterDecision(route="retrieve"))})())
    monkeypatch.setattr(memory, "MEMORY_ENABLED", False)

    def run(message, thread="t"):
        return graph.invoke({
            "messages": [HumanMessage(content=message)], "session_id": "s", "query": message,
            "route": None, "retrieved_docs": [], "retrieval_attempts": 0, "is_relevant": None,
            "rewrite_count": 0, "deep": False, "corpus": [], "user_id": None,
            "memory_context": "", "memory_debug": {}, "memory_hint": "",
        }, {"configurable": {"thread_id": thread}})

    state.run = run
    return state


def stored_shape(values):
    return [type(m).__name__ for m in values["messages"]]


def test_first_agent_call_must_call_a_tool_later_ones_are_auto(g):
    values = g.run("what are the limitations?")
    assert g.required.calls == 1 and g.auto.calls == 1  # required, then auto after the tool result
    assert values["retrieval_attempts"] == 1
    assert values["memory_debug"]["forced_retrieval"] is False
    assert stored_shape(values) == ["HumanMessage", "AIMessage"]


def test_the_required_binding_really_sets_tool_choice():
    assert rag_graph.retrieval_llm_required.kwargs["tool_choice"] == "required"
    assert "tool_choice" not in rag_graph.retrieval_llm.kwargs


def test_safety_net_searches_when_the_agent_still_makes_no_tool_call(g, caplog):
    g.required.calls_tool = False
    with caplog.at_level(logging.WARNING, logger="backend.rag_graph"):
        values = g.run("what are the limitations?")
    assert g.searches == ["what are the limitations?"]
    assert values["retrieval_attempts"] == 1
    assert [d.page_content for d in values["retrieved_docs"]] == [CHUNK.page_content]
    assert values["memory_debug"]["forced_retrieval"] is True
    assert any("no tool call" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert NOT_FOUND not in values["answer"]
    # The draft that never searched is not stored, not even for the turn.
    assert stored_shape(values) == ["HumanMessage", "AIMessage"]
    assert "never searched" not in values["messages"][-1].content


def test_after_a_rewrite_the_first_agent_call_must_search_again(g):
    g.relevant = [False, True]
    values = g.run("what are the limitations?")
    assert values["rewrite_count"] == 1
    assert g.required.calls == 2  # before and after the rewrite
    assert g.searches == ["q", "q"]
    assert stored_shape(values) == ["HumanMessage", "AIMessage"]  # no rewrite message left


def test_nothing_found_after_real_searches_keeps_the_existing_message(g):
    g.docs = []
    values = g.run("what are the limitations?")
    assert values["retrieval_attempts"] >= 1
    assert values["answer"].startswith(NOT_FOUND)


def test_a_failed_direct_search_counts_as_an_attempt(g, monkeypatch, caplog):
    g.required.calls_tool = False

    def down(**k):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(rag_graph, "vs_search", down)
    with caplog.at_level(logging.ERROR, logger="backend.rag_graph"):
        values = g.run("what are the limitations?")
    assert values["retrieval_attempts"] == 1
    assert values["answer"].startswith(NOT_FOUND)  # real attempts were made
    assert any("direct paper search failed" in r.getMessage() for r in caplog.records)


def test_never_not_found_without_a_search():
    values = rag_graph.generate_answer_node({
        "messages": [HumanMessage(content="q")], "query": "q", "route": "retrieve",
        "retrieval_attempts": 0, "is_relevant": False, "rewrite_count": 1,
        "retrieved_docs": [], "corpus": [], "memory_context": "",
    })
    assert NOT_FOUND not in values["answer"]


LIST_ANSWER = "Two limitations.\n- **Depth**: FooNet is 2D only.\n- **Speed**: it is slow."


def previous_turn(g, answer):
    g.model.invoke = lambda messages, real=g.model.invoke: (
        AIMessage(content=answer) if messages[-1]["content"].endswith("limitations?") else real(messages))
    g.run("what are the limitations?")
    g.required.calls = g.auto.calls = 0
    g.searches.clear()
    g.router_calls.clear()


def test_resolved_follow_up_searches_its_item_without_the_agent_or_router(g):
    previous_turn(g, LIST_ANSWER + " [Source: Paper A]")
    values = g.run("explain the first one in simpler words")
    assert g.searches == ["Depth: FooNet is 2D only."]
    assert g.required.calls == 0 and g.auto.calls == 0
    assert g.router_calls == []  # a cited answer's item is a paper question
    assert values["route"] == "retrieve" and values["retrieval_attempts"] == 1
    assert stored_shape(values) == ["HumanMessage", "AIMessage"] * 2


def test_follow_up_on_an_uncited_answer_still_asks_the_router(g):
    previous_turn(g, LIST_ANSWER)
    g.run("explain the first one in simpler words")
    assert len(g.router_calls) == 1 and g.router_calls[0].startswith("explain this in simpler words: Depth")


def test_follow_up_whose_search_fails_relevancy_goes_on_to_the_agent(g):
    previous_turn(g, LIST_ANSWER + " [Source: Paper A]")
    g.relevant = [False, True]
    values = g.run("explain the first one in simpler words")
    assert g.searches[0] == "Depth: FooNet is 2D only."
    assert g.required.calls == 1  # after the rewrite the agent searches
    assert values["rewrite_count"] == 1
    assert stored_shape(values) == ["HumanMessage", "AIMessage"] * 2


def test_relevancy_check_sees_the_whole_chunk(monkeypatch):
    """The answer can sit past the first 300 characters of a multi-section chunk."""
    seen = []
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {"invoke": staticmethod(
        lambda m: seen.append(m[1]["content"]) or RelevancyDecision(is_relevant=True, reason="stub"))})())
    chunk = Document(page_content="## Loss function\n" + "focal term " * 60 + "\n## Baselines\n- **Torchbearer agents**",
                     metadata={"title": "Paper A"})
    assert chunk.page_content.index("Torchbearer") > 600
    rag_graph.relevancy_check_node({"query": "Torchbearer agents", "retrieved_docs": [chunk]})
    assert "Torchbearer agents" in seen[0]


def test_unresolved_reference_to_a_cited_answer_is_still_retrieved(g):
    """Live smoke run, round 1: the item was not found, and the LLM router sent
    "explain the first one" to direct_answer, which never searches."""
    previous_turn(g, "It is a single fact with no series to pick from. [Source: Paper A]")
    values = g.run("explain the first one in simpler words")
    assert values["memory_debug"]["followup_ref"]["resolved"] is False
    assert g.router_calls == []
    assert values["route"] == "retrieve" and values["retrieval_attempts"] >= 1


def test_retrieval_tool_defaults_deep_and_corpus_when_the_state_lacks_them(monkeypatch):
    """evaluate.py's state has neither field: the tool raised KeyError: 'deep'."""
    calls = []
    monkeypatch.setattr(rag_graph, "vs_search", lambda **kw: calls.append(kw) or [])
    call = {"name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 4}, "id": "c1", "type": "tool_call"}
    state = {"messages": [AIMessage(content="", tool_calls=[call])], "session_id": "s1", "retrieved_docs": []}
    from langgraph.graph import END, START, StateGraph
    graph = StateGraph(rag_graph.RAGState)
    graph.add_node("retrieval", rag_graph.base_tool_node)
    graph.add_edge(START, "retrieval")
    graph.add_edge("retrieval", END)
    out = graph.compile().invoke(state)
    pool = min(rag_graph.MAX_K, rag_graph.POOL_FACTOR * rag_graph.resolve_k(deep=False, requested=4))
    assert calls == [{"query": "q", "session_id": "s1", "user_id": None, "k": pool, "titles": []}]
    assert out["messages"][-1].content == "No relevant documents found in the vector store."
