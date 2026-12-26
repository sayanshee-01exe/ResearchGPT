"""Search numbering and per-search filtering through the real compiled graph:
each search this turn gets its own origin, a rewrite does not reset the count
(its first-pass chunks are still discarded, as before), a chunk found twice
keeps both searches' scores across a checkpoint, the pool is 3 x k with k as
Deep mode resolves it, and no search is added."""

import copy
import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from qdrant_client import QdrantClient

from backend import memory, rag_graph, vector_store
from backend.models import RelevancyDecision, RouterDecision
from tests.unit.test_vector_store_scores import FixedEmbedding

STRONG = "The planner reduces latency by 31% on the benchmark."
OTHER = "The planner keeps accuracy unchanged on all four datasets."


def tool_call(query):
    return AIMessage(content="", tool_calls=[
        {"name": "retrieve_from_vectorstore", "args": {"query": query, "k": 4}, "id": uuid.uuid4().hex}])


class Agent:
    """Searches once per pass, then `extra` more times while it is allowed to."""

    def __init__(self, required, extra):
        self.required, self.extra = required, extra

    def invoke(self, messages):
        if self.required:
            return tool_call("q")
        if self.extra > 0:
            self.extra -= 1
            return tool_call("q")
        return AIMessage(content="I have enough context.")


class Model:
    def invoke(self, messages):
        if messages[0]["content"] == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content="rewritten query")
        return AIMessage(content="Answer. [Source: Paper A]")


class Search:
    """vs_search: the next scripted batch of (text, score) per call, as fresh
    chunks of one uploaded file; the last batch repeats."""

    def __init__(self, batches):
        self.batches, self.calls, self.returned = batches, [], []

    def __call__(self, **kw):
        self.calls.append(kw)
        batch = self.batches[min(len(self.calls), len(self.batches)) - 1]
        docs = [Document(page_content=t, metadata={"title": "Paper A", "source": "/up/a.pdf", "start_index": i,
                                                   "retrieval_score": s, "nested": {"page": 1}})
                for i, (t, s) in enumerate(batch)]
        self.returned.append((docs, copy.deepcopy(docs)))
        return docs


@pytest.fixture
def g(tmp_path, monkeypatch):
    state = type("G", (), {})()
    state.db = str(tmp_path / "cp.db")
    state.graph = rag_graph.build_graph(db_path=state.db)
    state.search, state.relevant, state.extra = Search([[(STRONG, 0.8)]]), [True], 0
    monkeypatch.setattr(rag_graph, "vs_search", lambda **kw: state.search(**kw))
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", Agent(required=True, extra=0))
    monkeypatch.setattr(rag_graph, "llm", Model())
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {"invoke": staticmethod(
        lambda m: RelevancyDecision(is_relevant=state.relevant.pop(0) if len(state.relevant) > 1
                                    else state.relevant[0], reason="stub"))})())
    monkeypatch.setattr(rag_graph, "router_chain", type("C", (), {"invoke": staticmethod(
        lambda q: RouterDecision(route="retrieve"))})())
    monkeypatch.setattr(memory, "MEMORY_ENABLED", False)

    def run(message="how fast is the planner?", thread="t", deep=False):
        monkeypatch.setattr(rag_graph, "retrieval_llm", Agent(required=False, extra=state.extra))
        return state.graph.invoke({
            "messages": [HumanMessage(content=message)], "session_id": "s", "query": message,
            "route": None, "retrieved_docs": [], "retrieval_attempts": 0, "is_relevant": None,
            "rewrite_count": 0, "deep": deep, "corpus": [], "user_id": None,
            "memory_context": "", "memory_debug": {}, "memory_hint": "",
        }, {"configurable": {"thread_id": thread}})

    state.run = run
    return state


def origins(values):
    return [(d.metadata["retrieval_origin"], d.metadata["origin_scores"]) for d in values["retrieved_docs"]]


def test_every_search_gets_its_own_origin_and_the_count_resets_each_turn(g):
    g.search.batches, g.extra = [[(STRONG, 0.8)], [(OTHER, 0.7)]], 1
    first = g.run()
    assert origins(first) == [(0, {"0": 0.8}), (1, {"1": 0.7})] and first["retrieval_origins"] == 2
    g.search.batches, g.search.calls, g.extra = [[(OTHER, 0.6)]], [], 0
    second = g.run(thread="t")
    assert origins(second) == [(0, {"0": 0.6})] and second["retrieval_origins"] == 1


def test_the_same_chunk_from_two_searches_keeps_both_scores_across_a_checkpoint(g):
    g.search.batches, g.extra = [[(STRONG, 0.8)], [(STRONG, 0.6)]], 1
    values = g.run()
    assert origins(values) == [(0, {"0": 0.8, "1": 0.6})]
    assert values["retrieved_docs"][0].metadata["retrieval_score"] == 0.8
    reloaded = rag_graph.build_graph(db_path=g.db).get_state({"configurable": {"thread_id": "t"}}).values
    assert origins(reloaded) == [(0, {"0": 0.8, "1": 0.6})]
    assert reloaded["retrieved_docs"] == values["retrieved_docs"]


def test_a_rewrite_numbers_on_and_still_discards_the_first_pass(g):
    g.search.batches, g.relevant = [[(OTHER, 0.7)], [(STRONG, 0.8)]], [False, True]
    values = g.run()
    assert values["rewrite_count"] == 1
    assert origins(values) == [(1, {"1": 0.8})]  # the first pass's chunk is gone, as before
    assert values["retrieval_origins"] == 2 and len(g.search.calls) == 2


def test_an_origin_with_nothing_eligible_adds_nothing_and_counts(g):
    g.search.batches, g.extra = [[(STRONG, 0.8)], [(OTHER, 0.1), ("3 Method\n3.1 Model Architecture", 0.9)]], 1
    values = g.run()
    assert origins(values) == [(0, {"0": 0.8})] and values["retrieval_origins"] == 2


def test_filtering_everything_adds_no_search(g):
    """Every search comes back empty after filtering: the agent may still make
    only MAX_RETRIEVAL_ATTEMPTS searches, then one rewrite would need a
    relevancy check, which the cap skips. Same calls as before P2a-2a."""
    g.search.batches, g.extra = [[(OTHER, 0.1)]], 99
    values = g.run()
    assert len(g.search.calls) == rag_graph.MAX_RETRIEVAL_ATTEMPTS == values["retrieval_origins"]
    assert values["retrieved_docs"] == []


@pytest.mark.parametrize("deep, pool, kept", [(False, 12, 4), (True, 36, 12)])
def test_pool_is_three_times_the_resolved_k_and_at_most_k_stay(g, deep, pool, kept):
    g.search.batches = [[(f"Finding number {i} holds.", 0.9 - i / 1000) for i in range(pool)]]
    values = g.run(deep=deep)
    assert [c["k"] for c in g.search.calls] == [pool]
    assert len(values["retrieved_docs"]) == kept


def test_search_results_are_copied_not_changed(g):
    g.search.batches, g.extra = [[(STRONG, 0.8)], [(STRONG, 0.6)]], 1
    g.run()
    for docs, snapshot in g.search.returned:
        assert docs == snapshot


@pytest.mark.parametrize("deep, limit", [(False, 12), (True, 36)])
def test_qdrant_is_asked_for_the_pool(monkeypatch, tmp_path, load_into, deep, limit):
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(vector_store, "qdrant_client", client)
    monkeypatch.setattr(vector_store, "embeddings", FixedEmbedding())
    monkeypatch.setattr(vector_store, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(vector_store, "_indexed_collections", set())
    monkeypatch.setattr(rag_graph, "vs_search", vector_store.search)
    load_into("s1", [Document(page_content="same direction", metadata={"title": "Paper A"})])
    limits, query_points = [], client.query_points
    monkeypatch.setattr(client, "query_points", lambda *a, **kw: limits.append(kw["limit"]) or query_points(*a, **kw))
    out = rag_graph._search_papers({"session_id": "s1", "user_id": "u1", "deep": deep, "corpus": []}, "query")
    assert limits == [limit]
    assert [d.page_content for d in out["retrieved_docs"]] == ["same direction"]
