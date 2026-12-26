"""Corpus selection must actually scope the answer.

Two reported failures are covered here:
  1. Asking which papers are loaded named only one of several.
  2. Selecting a subset of papers still produced answers about the others,
     because the router sent the question down `direct_answer`, which never
     touches the vector store at all.
"""

import pytest

from backend import rag_graph


class FixedRouter:
    """Stand-in for the LLM router chain."""

    def __init__(self, route="direct_answer"):
        self.route = route
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        return type("Decision", (), {"route": self.route})()


@pytest.fixture
def no_llm(monkeypatch):
    """Router that records calls, so we can assert the LLM was skipped."""
    router = FixedRouter()
    monkeypatch.setattr(rag_graph, "router_chain", router)
    return router


def state(**overrides):
    base = {
        "messages": [type("M", (), {"content": "what is this about?"})()],
        "session_id": "s1",
        "query": "what is this about?",
        "route": None,
        "retrieved_docs": [],
        "retrieval_attempts": 0,
        "deep": False,
        "corpus": [],
    }
    base.update(overrides)
    return base


# ── Routing ─────────────────────────────────────────────────────────────────

def test_selected_corpus_forces_retrieval(no_llm):
    """An explicit paper selection is an instruction to use those papers."""
    result = rag_graph.router_node(state(corpus=["Paper A"]))
    assert result["route"] == "retrieve"
    assert no_llm.calls == 0, "no LLM call needed when the user already chose papers"


def test_empty_corpus_still_consults_the_router(monkeypatch):
    monkeypatch.setattr(rag_graph, "router_chain", FixedRouter("direct_answer"))
    assert rag_graph.router_node(state(corpus=[]))["route"] == "direct_answer"


def test_blank_corpus_entries_do_not_force_retrieval(monkeypatch):
    monkeypatch.setattr(rag_graph, "router_chain", FixedRouter("direct_answer"))
    assert rag_graph.router_node(state(corpus=["  ", ""]))["route"] == "direct_answer"


def test_questions_about_which_papers_are_loaded_get_the_exact_list(no_llm):
    for question in [
        "What papers are available in this thread?",
        "which documents have I uploaded?",
        "list the papers in this session",
        "what files are loaded here",
    ]:
        result = rag_graph.router_node(
            state(query=question, messages=[type("M", (), {"content": question})()])
        )
        assert result["route"] == "list_papers", f"{question!r} was not answered from the collection"


def test_listing_question_still_works_with_a_corpus_selected(no_llm):
    """Asking what is loaded must answer from the collection, not search it."""
    question = "Which documents are loaded?"
    result = rag_graph.router_node(
        state(query=question, corpus=["Paper A"], messages=[type("M", (), {"content": question})()])
    )
    assert result["route"] == "list_papers"


def test_ordinary_paper_questions_are_not_hijacked_by_the_listing_route(monkeypatch):
    monkeypatch.setattr(rag_graph, "router_chain", FixedRouter("retrieve"))
    for question in [
        "What methodology does the paper use?",
        "Summarise the results section",
    ]:
        result = rag_graph.router_node(
            state(query=question, messages=[type("M", (), {"content": question})()])
        )
        assert result["route"] == "retrieve", f"{question!r} was wrongly treated as a listing question"


# ── Listing tool ────────────────────────────────────────────────────────────

def test_list_tool_reports_every_paper_in_the_thread(monkeypatch):
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: ["Paper A", "Paper B"])
    output = rag_graph._available_papers("s1", "u1", [])
    assert "Paper A" in output and "Paper B" in output


def test_list_tool_reports_only_the_selected_papers(monkeypatch):
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: ["Paper A", "Paper B"])
    output = rag_graph._available_papers("s1", "u1", ["Paper B"])
    assert "Paper B" in output
    assert "Paper A" not in output


def test_list_tool_explains_an_empty_thread(monkeypatch):
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: [])
    assert "no papers" in rag_graph._available_papers("s1", "u1", []).lower()


def test_list_papers_node_sets_the_answer(monkeypatch):
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: ["Paper A", "Paper B"])
    result = rag_graph.list_papers_node(state(corpus=[]))
    assert "Paper A" in result["answer"] and "Paper B" in result["answer"]


def test_list_papers_node_respects_the_selection(monkeypatch):
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: ["Paper A", "Paper B"])
    result = rag_graph.list_papers_node(state(corpus=["Paper A"]))
    assert "Paper A" in result["answer"] and "Paper B" not in result["answer"]
