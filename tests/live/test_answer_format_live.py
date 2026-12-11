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


# Enough methodology for a DETAILED answer to draw on.
DPR_METHOD = Document(
    page_content=(
        "Data. English Wikipedia is split into 21M passages of 100 words. Training and "
        "evaluation use Natural Questions, TriviaQA, WebQuestions, CuratedTREC and SQuAD. "
        "For each question the gold passage, or the best BM25 passage containing the answer, "
        "is the positive; BM25 passages without the answer are hard negatives. "
        "Retriever. Two independent BERT-base encoders map questions and passages to "
        "768-dimensional vectors; relevance is their dot product. Training uses in-batch "
        "negatives with batch size 128, so every other passage in the batch is a negative, "
        "plus one BM25 hard negative per question. "
        "Inference. Passage vectors are indexed with FAISS; a question is encoded once and "
        "the top 100 passages are retrieved. A BERT reader scores answer start and end "
        "tokens and passage relevance and picks the best span. "
        "Results. Top-20 retrieval accuracy on Natural Questions is 78.4 versus 59.1 for "
        "BM25; end-to-end exact match is 41.5. Removing in-batch or hard negatives costs "
        "several points."
    ),
    metadata={"title": "Dense Passage Retrieval for Open-Domain Question Answering"},
)


@pytest.mark.live
@pytest.mark.parametrize("message, mode, match", [
    ("explain the research methodology in short", "short", "in short"),
    ("explain the research methodology in detail", "detailed", "in detail"),
], ids=["in_short", "in_detail"])
def test_message_length_beats_stored_short_preference(real_llm, message, mode, match):
    result = answer_with_short_preference(message, [DPR_METHOD])
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == (mode, "message", match)
    assert debug["format_ok"] is True, (debug["format_reasons"], result["answer"])
    if mode == "detailed":  # visibly different from SHORT, not just longer
        assert check_length_limits(result["answer"], "short")["ok"] is False
