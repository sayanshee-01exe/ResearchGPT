"""Qdrant indexes for semantic facts and episodes.

Both collections are shared by every user, so every search and bulk delete
filters on user_id — there is deliberately no helper that searches without it.

Every call passes a short per-request timeout: recall runs under an overall
deadline, and without it a stalled request would pin an executor worker for
the client's 120s default long after the turn gave up on it. Embeddings get
the same treatment through a dedicated recall embedder; consolidation, which
has no deadline, gets a patient one.
"""

import weakref

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from backend import vector_store
from backend.memory import (
    MEMORY_CONSOLIDATE_EMBED_RETRIES,
    MEMORY_CONSOLIDATE_EMBED_TIMEOUT_S,
    MEMORY_EMBED_TIMEOUT_S,
    MEMORY_QDRANT_TIMEOUT_S,
)

SEMANTIC_COLLECTION = "papeer_memory_semantic"
EPISODIC_COLLECTION = "papeer_memory_episodic"

_INDEXED_FIELDS = {
    SEMANTIC_COLLECTION: ("user_id",),
    # session_id is filtered on (exclude current session, delete a session).
    EPISODIC_COLLECTION: ("user_id", "session_id"),
}

# Collections known to exist per client, so steady-state calls skip setup.
# Keyed by client so tests with fresh in-memory clients never see stale state.
_ready: "weakref.WeakKeyDictionary[QdrantClient, set[str]]" = weakref.WeakKeyDictionary()


def _cached_embedder(timeout: float, max_retries: int) -> CacheBackedEmbeddings:
    """Same model, file store, namespace and key encoder as
    vector_store.embeddings, so all of them share cache entries."""
    base = OpenAIEmbeddings(
        model=vector_store.base_embeddings.model, timeout=timeout, max_retries=max_retries
    )
    return CacheBackedEmbeddings.from_bytes_store(
        base,
        vector_store.embedding_file_store,
        namespace=base.model,
        query_embedding_cache=True,
        key_encoder="blake2b",
    )


# The shared embedder retries with backoff and has no short timeout, so a
# stalled OpenAI call would pin a recall worker long after the turn moved on.
recall_embeddings = _cached_embedder(MEMORY_EMBED_TIMEOUT_S, max_retries=0)
consolidation_embeddings = _cached_embedder(
    MEMORY_CONSOLIDATE_EMBED_TIMEOUT_S, max_retries=MEMORY_CONSOLIDATE_EMBED_RETRIES
)


def _client(client: QdrantClient | None) -> QdrantClient:
    return client if client is not None else vector_store.qdrant_client


def _embeddings(embeddings):
    return embeddings if embeddings is not None else recall_embeddings


def embed(text: str, embeddings=None) -> list[float]:
    return _embeddings(embeddings).embed_query(text)


def _user_filter(user_id: str, **must: str) -> Filter:
    conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    conditions += [FieldCondition(key=k, match=MatchValue(value=v)) for k, v in must.items()]
    return Filter(must=conditions)


# ── Collections ──────────────────────────────────────────────────────────────

def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    """Create the collection and its keyword indexes once per client.

    `collection_exists` takes no timeout, so instead try to create and treat
    "already exists" as success. Index creation is idempotent, as in
    vector_store.ensure_corpus_index.
    """
    ready = _ready.setdefault(client, set())
    if name in ready:
        return
    try:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            timeout=MEMORY_QDRANT_TIMEOUT_S,
        )
    except Exception as e:
        if "already exists" not in str(e).lower():
            raise
    for field in _INDEXED_FIELDS[name]:
        try:
            client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
                timeout=MEMORY_QDRANT_TIMEOUT_S,
            )
        except Exception:
            pass
    ready.add(name)


# ── Writes ───────────────────────────────────────────────────────────────────

def upsert_fact(
    fact_id: str, user_id: str, category: str, vector: list[float], client: QdrantClient | None = None
) -> None:
    client = _client(client)
    ensure_collection(client, SEMANTIC_COLLECTION, len(vector))
    client.upsert(
        collection_name=SEMANTIC_COLLECTION,
        points=[PointStruct(
            id=fact_id,
            vector=vector,
            payload={"user_id": user_id, "fact_id": fact_id, "category": category},
        )],
        timeout=MEMORY_QDRANT_TIMEOUT_S,
    )


def upsert_episode(
    point_id: str,
    episode_id: str,
    user_id: str,
    session_id: str,
    vector: list[float],
    client: QdrantClient | None = None,
) -> None:
    client = _client(client)
    ensure_collection(client, EPISODIC_COLLECTION, len(vector))
    client.upsert(
        collection_name=EPISODIC_COLLECTION,
        points=[PointStruct(
            id=point_id,
            vector=vector,
            payload={"user_id": user_id, "episode_id": episode_id, "session_id": session_id},
        )],
        timeout=MEMORY_QDRANT_TIMEOUT_S,
    )


def delete_points(collection: str, point_ids: list[str], client: QdrantClient | None = None) -> None:
    if not point_ids:
        return
    _client(client).delete(
        collection_name=collection,
        points_selector=PointIdsList(points=list(point_ids)),
        timeout=MEMORY_QDRANT_TIMEOUT_S,
    )


def delete_user_points(user_id: str, client: QdrantClient | None = None) -> None:
    """Remove every point for the user, orphans included."""
    client = _client(client)
    for name in (SEMANTIC_COLLECTION, EPISODIC_COLLECTION):
        try:
            client.delete(
                collection_name=name,
                points_selector=FilterSelector(filter=_user_filter(user_id)),
                timeout=MEMORY_QDRANT_TIMEOUT_S,
            )
        except Exception as e:
            # A collection that was never created holds nothing to delete.
            if "not found" not in str(e).lower():
                raise


def delete_session_episode_points(user_id: str, session_id: str, client: QdrantClient | None = None) -> None:
    try:
        _client(client).delete(
            collection_name=EPISODIC_COLLECTION,
            points_selector=FilterSelector(filter=_user_filter(user_id, session_id=session_id)),
            timeout=MEMORY_QDRANT_TIMEOUT_S,
        )
    except Exception as e:
        if "not found" not in str(e).lower():
            raise


# ── Search ───────────────────────────────────────────────────────────────────

def search_facts(
    user_id: str, vector: list[float], limit: int, client: QdrantClient | None = None
) -> list[tuple[str, float, str]]:
    """[(fact_id, score, category)] for this user's facts, best first."""
    client = _client(client)
    ensure_collection(client, SEMANTIC_COLLECTION, len(vector))
    points = client.query_points(
        collection_name=SEMANTIC_COLLECTION,
        query=vector,
        query_filter=_user_filter(user_id),
        limit=limit,
        with_payload=True,
        timeout=MEMORY_QDRANT_TIMEOUT_S,
    ).points
    return [(p.payload["fact_id"], p.score, p.payload.get("category", "")) for p in points]


def search_episodes(
    user_id: str,
    vector: list[float],
    limit: int,
    exclude_session_id: str | None = None,
    client: QdrantClient | None = None,
) -> list[tuple[str, str, float]]:
    """[(episode_id, point_id, score)] for this user's other sessions, best first."""
    client = _client(client)
    ensure_collection(client, EPISODIC_COLLECTION, len(vector))
    query_filter = _user_filter(user_id)
    if exclude_session_id:
        query_filter.must_not = [
            FieldCondition(key="session_id", match=MatchValue(value=exclude_session_id))
        ]
    points = client.query_points(
        collection_name=EPISODIC_COLLECTION,
        query=vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        timeout=MEMORY_QDRANT_TIMEOUT_S,
    ).points
    return [(p.payload["episode_id"], str(p.id), p.score) for p in points]
