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
