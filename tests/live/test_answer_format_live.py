"""Opt-in: does the real answer model produce the point-wise shape?

Deselected by default (pyproject addopts). Run with
    pytest -m live tests/live
Sends three canned questions to the answer model (OPENAI_API_KEY from .env)
and runs format_lint on each answer.
"""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend import rag_graph
from backend.guardrails.format_check import check_length_limits
from tests.format_lint import format_lint

DPR = Document(
    page_content=(
        "We train a dense passage retriever with a BERT bi-encoder and in-batch negatives "
        "over 21M Wikipedia passages of 100 words. A BERT reader extracts answer spans from "
        "the top 100 passages. On Natural Questions top-20 retrieval accuracy is 78.4 versus "
        "59.1 for BM25, and end-to-end exact match is 41.5."
    ),
    metadata={"title": "Dense Passage Retrieval for Open-Domain Question Answering"},
)
SURVEY = Document(
    page_content=(
        "Key papers: Attention Is All You Need introduced the transformer. BERT showed "
        "bidirectional encoder pre-training. GPT-3 (Language Models are Few-Shot Learners) "
        "showed in-context learning at scale. T5 framed every task as text to text."
    ),
    metadata={"title": "A Survey of Transformers"},
)

CASES = [
    ("methodology", "retrieve", "What is the methodology of the paper?", [DPR], False),
    ("reading_list", "retrieve", "Suggest papers I should read.", [SURVEY], False),
    ("greeting", "direct_answer", "Thanks!", [], True),
]


@pytest.mark.live
@pytest.mark.parametrize("name, route, query, docs, trivial", CASES, ids=[c[0] for c in CASES])
def test_real_answers_pass_format_lint(real_llm, name, route, query, docs, trivial):
    result = rag_graph.generate_answer_node({
        "messages": [HumanMessage(content=query)], "query": query, "route": route,
        "retrieved_docs": docs, "corpus": [], "memory_context": "",
    })
    titles = tuple(d.metadata["title"] for d in docs)
    assert format_lint(result["answer"], trivial=trivial, titles=titles) == [], result["answer"]


# ── Length obeys the user (memory_debug from the real answer) ────────────────

SHORT_MEMORY = "<user_memory>\n<facts>\n- [answer_preference] Prefers short answers.\n</facts>\n</user_memory>"
SHORT_DEBUG = {"has_answer_preference": True, "answer_preference": "short"}


def answer_with_short_preference(query: str, docs: list[Document]) -> dict:
    return rag_graph.generate_answer_node({
        "messages": [HumanMessage(content=query)], "query": query, "route": "retrieve",
        "retrieved_docs": docs, "corpus": [], "memory_context": SHORT_MEMORY,
        "memory_debug": dict(SHORT_DEBUG),
    })


@pytest.mark.live
def test_short_preference_is_obeyed(real_llm):
    result = answer_with_short_preference("suggest papers I should read", [SURVEY])
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"]) == ("short", "stored")
    assert debug["format_ok"] is True, (debug["format_reasons"], result["answer"])


@pytest.mark.live
def test_detail_request_beats_short_preference(real_llm):
    result = answer_with_short_preference("explain the methodology in detail", [DPR])
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"]) == ("detailed", "message")
    assert check_length_limits(result["answer"], "short")["ok"] is False, result["answer"]
