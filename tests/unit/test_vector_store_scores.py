"""vector_store.search returns Qdrant's cosine score on every chunk, keeps the
corpus filter, and never lets a stored value pose as this search's score.
In-memory Qdrant and fixed 4-d vectors, so the expected cosines are exact."""

import math

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from backend import sessions_store, vector_store
from backend.guardrails.untrusted import wrap_documents

VECTORS = {
    "query": [1.0, 0.0, 0.0, 0.0],
    "same direction": [2.0, 0.0, 0.0, 0.0],          # cosine 1.0
    "sixty degrees": [0.5, math.sqrt(3) / 2, 0, 0],  # cosine 0.5
    "orthogonal": [0.0, 1.0, 0.0, 0.0],             # cosine 0.0
    "opposite": [-1.0, 0.0, 0.0, 0.0],              # cosine -1.0
}


class FixedEmbedding(Embeddings):
    def embed_query(self, text):
        # LangChain probes the dimension with "dummy_text".
        return VECTORS.get(text, [0.0, 0.0, 0.0, 1.0])

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def store(monkeypatch, tmp_path, load_into):
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(vector_store, "qdrant_client", QdrantClient(location=":memory:"))
    monkeypatch.setattr(vector_store, "embeddings", FixedEmbedding())
    monkeypatch.setattr(vector_store, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(vector_store, "_indexed_collections", set())

    def add(text, title=None, **meta):
        # Each is a document of its own, so each needs its own title.
        load_into("s1", [Document(page_content=text, metadata={"title": title or text, **meta})], name=text)

    return add


def test_scores_are_qdrant_cosines_in_rank_order(store):
    for text in ("orthogonal", "same direction", "opposite", "sixty degrees"):
        store(text)
    docs = vector_store.search("query", "s1", "u1", k=4)
    got = [(d.page_content, d.metadata["retrieval_score"]) for d in docs]
    assert [t for t, _ in got] == ["same direction", "sixty degrees", "orthogonal", "opposite"]
    assert [s for _, s in got] == pytest.approx([1.0, 0.5, 0.0, -1.0], abs=1e-6)
    assert all(isinstance(s, float) for _, s in got)


def test_k_still_bounds_the_result(store):
    for text in ("orthogonal", "same direction", "sixty degrees"):
        store(text)
    assert len(vector_store.search("query", "s1", "u1", k=2)) == 2


def test_stored_score_and_origin_never_pose_as_this_search(store):
    store("orthogonal", retrieval_score=0.99, retrieval_origin=7)
    [doc] = vector_store.search("query", "s1", "u1", k=1)
    assert doc.metadata["retrieval_score"] == pytest.approx(0.0, abs=1e-6)
    assert "retrieval_origin" not in doc.metadata


def test_corpus_filter_still_applies(store):
    store("same direction", title="Paper A")
    store("sixty degrees", title="Paper B")
    docs = vector_store.search("query", "s1", "u1", k=4, titles=["Paper B"])
    assert [d.metadata["title"] for d in docs] == ["Paper B"]
    assert docs[0].metadata["retrieval_score"] == pytest.approx(0.5, abs=1e-6)


def test_other_sessions_are_not_searched(store):
    store("same direction")
    sessions_store.update(sessions_store.FILE, lambda s: s.setdefault("s2", {"id": "s2", "user_id": "u1"}))
    vector_store.get_vectorstore("s2")  # empty collection of another chat
    assert vector_store.search("query", "s2", "u1", k=4) == []


def test_the_model_never_sees_stamped_metadata():
    doc = Document(
        page_content="Body text.",
        metadata={"title": "Paper A", "retrieval_score": 0.123456, "retrieval_origin": 3,
                  "section": "Secret Section Name", "section_kind": "limitations",
                  "doc_id": "abcdef0123456789", "page": 4, "page_end": 5},
    )
    rendered = wrap_documents([doc])
    for value in ("0.123456", "retrieval", "Secret Section Name", "limitations", "abcdef0123456789",
                  "section", "doc_id", "page"):
        assert value not in rendered
    assert 'title="Paper A"' in rendered and "Body text." in rendered
