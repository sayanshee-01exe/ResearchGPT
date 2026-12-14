"""One search's candidates: scores checked, fragments removed before the
cutoff, a per-search margin and floor on raw scores, a ranking-only section
boost, and duplicate removal only inside one document and only for text a
kept chunk already holds. Defaults: margin 0.15, floor 0.20, k as given."""

import copy
import importlib
import math

import pytest
from langchain_core.documents import Document

from backend import retrieval_quality as rq
from backend.rag_graph import merge_docs

BODY = "The proposed planner reduces latency by 31% on the benchmark while keeping accuracy unchanged."


def doc(text=BODY, score=0.8, title="Paper A", source="/up/a.pdf", **meta):
    md = {"title": title, "retrieval_score": score, **meta}
    if source:
        md["source"] = source
    return Document(page_content=text, metadata=md)


def kept_texts(docs, k=4, question="", kept=()):
    result, _ = rq.filter_search(docs, k, question=question, kept=list(kept))
    return [d.page_content for d in result]


# ── Scores ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [True, False, math.nan, math.inf, -math.inf, "0.9", None, 1.5, -1.01, [0.9]])
def test_invalid_scores_are_rejected(value):
    assert rq.valid_score(value) is None
    result, stats = rq.filter_search([doc(score=value), doc("A second strong finding.", 0.7)], 4)
    assert [d.page_content for d in result] == ["A second strong finding."]
    assert stats["invalid_score"] == 1


def test_a_paper_chunk_without_a_score_is_never_waved_through():
    unscored = Document(page_content=BODY, metadata={"title": "Paper A"})
    result, stats = rq.filter_search([unscored], 4)
    assert result == [] and stats["invalid_score"] == 1


@pytest.mark.parametrize("value", [1, 0.5, -1.0, 0, 1 + 1e-7])
def test_valid_scores_pass(value):
    assert rq.valid_score(value) == float(value)


# ── Structural fragments ─────────────────────────────────────────────────────

FRAGMENTS = [
    "References",
    "ABSTRACT",
    "3 Method\n3.1 Model Architecture",
    "Contents\n1 Introduction ........ 1\n2 Method ........ 3",
    "1 Introduction ........ 1\n2 Related Work ........ 2\n3 Method ........ 4",
    "Introduction     1\n2.1 Training Setup     4",
    "Report Date: January 31, 2026\nVersion: 1.2",
    "Prepared by: Jane Doe and John Smith\nStatus: Draft\nDocument ID: TR-2026-07",
]
CONTENT = [
    "Status: Training converged successfully.",
    "Version: GPT-4 performs better than the baseline.",
    "Date: The experiment started on January 15.",
    "Authors: we trained the model on three datasets",
    "ACCURACY IMPROVED ACROSS ALL DATASETS.",
    "ACCURACY IMPROVED ACROSS ALL DATASETS",
    "3.2 Accuracy Improved Across All Datasets",
    "1 Initialize Model Weights\n2 Compute Gradient Updates\n3 Return Trained Model",
    "Accuracy     85\nPrecision     88\nRecall     91",
    "Results\nAccuracy     85\nPrecision     88",
    "References\n[1] A. Smith, B. Jones. Deep planners. NeurIPS, 2020.\n[2] C. Lee. Fast search. ICML, 2021.",
    "Report Date: January 31, 2026\nThis report evaluates three LLM serving backends.",
    "3 Method\nWe fine-tune the encoder for 3 epochs.",
]


@pytest.mark.parametrize("text", FRAGMENTS)
def test_structural_fragments_are_removed(text):
    assert rq.is_fragment(text)
    result, stats = rq.filter_search([doc(text, 0.9), doc(score=0.7)], 4)
    assert [d.page_content for d in result] == [BODY] and stats["fragments_removed"] == 1


@pytest.mark.parametrize("text", CONTENT)
def test_content_that_only_resembles_structure_is_kept(text):
    assert not rq.is_fragment(text)
    assert text in kept_texts([doc(text, 0.9)])


def test_a_top_ranked_toc_fragment_does_not_set_the_cutoff():
    # Fragment first: the cutoff is 0.70 - 0.15, so both findings stay.
    docs = [doc("3 Method\n3.1 Model Architecture", 0.95), doc("Finding one holds.", 0.70),
            doc("Finding two holds.", 0.60)]
    assert kept_texts(docs) == ["Finding one holds.", "Finding two holds."]


# ── Cutoff and section ranking ───────────────────────────────────────────────


@pytest.mark.parametrize("scores, kept", [
    ([0.80, 0.70, 0.66], 3),   # within 0.15 of the top
    ([0.80, 0.70, 0.60], 2),   # 0.60 < 0.65
    ([0.30, 0.18], 1),         # 0.18 is under the 0.20 floor
    ([0.19, 0.15], 0),         # nothing clears the floor: empty, not padded
    ([0.90], 1),               # one strong chunk stays one
])
def test_cutoff_is_relative_to_this_search_with_a_floor(scores, kept):
    docs = [doc(f"Finding number {i} holds.", s) for i, s in enumerate(scores)]
    result, stats = rq.filter_search(docs, 10)
    assert len(result) == kept and stats["below_cutoff"] == len(scores) - kept


@pytest.mark.parametrize("deep_k", [4, 12])
def test_at_most_k_are_kept(deep_k):
    docs = [doc(f"Finding number {i} holds.", 0.9 - i / 1000) for i in range(3 * deep_k)]
    assert len(kept_texts(docs, k=deep_k)) == deep_k


LIMITS = doc("5 Limitations\nThe planner fails on long horizons.", 0.67, section_kind="limitations")
RESULTS = doc("The planner wins on short horizons.", 0.70, section_kind="results")


@pytest.mark.parametrize("question, first", [
    ("What are the limitations of the planner?", LIMITS.page_content),
    ("How fast is the planner?", RESULTS.page_content),
])
def test_section_boost_reorders_eligible_chunks(question, first):
    assert kept_texts([RESULTS, LIMITS], question=question)[0] == first


def test_old_chunk_section_comes_from_a_heading_in_its_text():
    old = doc("Limitations\nThe planner fails on long horizons.", 0.67)
    assert kept_texts([RESULTS, old], question="limitations?")[0] == old.page_content


def test_a_boost_never_restores_a_chunk_below_the_cutoff():
    weak_limits = doc("5 Limitations\nThe planner fails on long horizons.", 0.52, section_kind="limitations")
    assert kept_texts([RESULTS, weak_limits], question="What are the limitations?") == [RESULTS.page_content]


# ── Document identity and duplicates ─────────────────────────────────────────

LONG = ("In the main experiment Model A outperforms Model B on every reasoning benchmark we tried, "
        "and the gap widens as the context grows from four to sixteen thousand tokens across all seeds.")
REVERSED = LONG.replace("Model A outperforms Model B", "Model B outperforms Model A")


@pytest.mark.parametrize("a_meta, b_meta, same", [
    ({"source": "/up/a.pdf"}, {"source": "/up/a.pdf"}, True),
    ({"source": "/up/a.pdf"}, {"source": "/up/b.pdf"}, False),
    ({"doc_id": "d1", "source": "/up/a.pdf"}, {"doc_id": "d1", "source": "/up/b.pdf"}, False),
    ({"doc_id": "d1"}, {"doc_id": "d1"}, True),
    ({"doc_id": "d1"}, {"doc_id": "d2"}, False),
    ({}, {}, None),
    ({"doc_id": "d1"}, {"source": "/up/a.pdf"}, None),
])
def test_document_identity(a_meta, b_meta, same):
    a = Document(page_content="x", metadata={"title": "T", **a_meta})
    b = Document(page_content="x", metadata={"title": "T", **b_meta})
    assert rq.same_document(a, b) is same


def test_same_title_offset_and_text_from_different_sources_stay_distinct():
    a = doc(start_index=0, source="/up/a.pdf", doc_id="d1")
    b = doc(start_index=0, source="/up/b.pdf", doc_id="d1")
    assert len(merge_docs([a], [b])) == 2
    assert kept_texts([b], kept=[a]) == [BODY]


def test_ambiguous_identity_keeps_both():
    a, b = doc(source=None, start_index=0), doc(source=None, start_index=0)
    assert len(merge_docs([a], [b])) == 2
    shorter = doc(BODY[:-1] + " overall.", source=None)
    assert kept_texts([shorter], kept=[doc(BODY + " overall.", source=None)]) == [shorter.page_content]


def test_the_same_chunk_from_two_searches_keeps_both_origin_scores():
    first = doc(start_index=0, retrieval_origin=0, origin_scores={"0": 0.8})
    second = doc(score=0.6, start_index=0, retrieval_origin=1, origin_scores={"1": 0.6})
    before = copy.deepcopy([first, second])
    [merged] = merge_docs([first], [second])
    assert merged.metadata["origin_scores"] == {"0": 0.8, "1": 0.6}
    assert merged.metadata["retrieval_origin"] == 0 and merged.metadata["retrieval_score"] == 0.8
    assert [first, second] == before  # inputs, nested dicts included, unchanged


def test_a_chunk_contained_in_a_kept_chunk_of_the_same_document_is_dropped():
    contained = doc(LONG[: -len(" across all seeds.")] + ".", 0.7)
    result, stats = rq.filter_search([contained], 4, kept=[doc(LONG, 0.9)])
    assert result == [] and stats["duplicates_removed"] == 1


@pytest.mark.parametrize("candidate", [
    REVERSED,                                          # opposite conclusion
    LONG.replace("four to sixteen", "four to eight"),  # different number
    LONG.replace("outperforms", "does not outperform"),
    LONG + " The effect disappears with eight seeds.",  # holds more than the kept chunk
])
def test_similar_but_different_passages_survive(candidate):
    assert kept_texts([doc(candidate, 0.7)], kept=[doc(LONG, 0.9)]) == [candidate]


def test_contained_text_in_another_paper_is_kept():
    other_paper = doc(LONG[: -len(" across all seeds.")] + ".", 0.7, title="Paper B", source="/up/b.pdf")
    assert kept_texts([other_paper], kept=[doc(LONG, 0.9)]) == [other_paper.page_content]


def test_earlier_chunks_are_never_removed_by_a_later_search():
    best = doc(LONG[: -len(" across all seeds.")] + ".", 0.9, start_index=0)
    later = doc(LONG, 0.7, start_index=500)
    merged = merge_docs([best], rq.filter_search([later], 4, kept=[best])[0])
    assert [d.page_content for d in merged] == [best.page_content, LONG]


# ── Configuration ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name, value", [
    ("RETRIEVAL_REL_MARGIN", "nan"), ("RETRIEVAL_REL_MARGIN", "-0.1"), ("RETRIEVAL_REL_MARGIN", "1.5"),
    ("RETRIEVAL_ABS_FLOOR", "inf"), ("RETRIEVAL_ABS_FLOOR", "-2"), ("RETRIEVAL_ABS_FLOOR", "high"),
])
def test_bad_thresholds_fail_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    try:
        with pytest.raises(RuntimeError, match=name):
            importlib.reload(rq)
    finally:
        monkeypatch.delenv(name)
        importlib.reload(rq)
    assert (rq.REL_MARGIN, rq.ABS_FLOOR) == (0.15, 0.20)
