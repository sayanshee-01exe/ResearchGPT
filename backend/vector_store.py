import logging
import os
import uuid

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    IsNullCondition,
    MatchAny,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    UpdateResult,
    UpdateStatus,
    VectorParams,
)

from backend import documents
from backend.deadlines import (
    EMBEDDING_DEADLINE_S,
    QDRANT_CALL_DEADLINE_S,
    VECTOR_SEARCH_DEADLINE_S,
    bounded_qdrant,
    limit,
    load_tokenizer,
    openai_options,
)
from backend.guardrails.output import describe_failure

load_dotenv()
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

EMBEDDING_DIM = 1536  # text-embedding-3-small

# Retrieval breadth. "Deep" trades latency for recall on harder questions.
DEFAULT_K = 4
DEEP_K = 12
MAX_K = 50

# ── Singletons ────────────────────────────────────────────────────────────────

class Embeddings(OpenAIEmbeddings):
    """Embeds token ids, so its first call may download the tokenizer."""

    def embed_documents(self, texts, *args, **kwargs):
        load_tokenizer(self.tiktoken_model_name or self.model)
        return super().embed_documents(texts, *args, **kwargs)


base_embeddings = Embeddings(model="text-embedding-3-small", **openai_options(EMBEDDING_DEADLINE_S))
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

qdrant_client = bounded_qdrant(QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=QDRANT_CALL_DEADLINE_S,
))


# ── Collection ───────────────────────────────────────────────────────────────

def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"


CORPUS_FIELD = "metadata.title"
# The attempt that wrote a point (backend/documents.py). Next to "metadata",
# not in it: a file's own metadata cannot set it, and the model never sees it.
INGESTION_FIELD = "ingestion"

# Collections already known to carry both indexes, so we skip the extra
# round trips on every search.
_indexed_collections: set[str] = set()


def ensure_indexes(collection_name: str) -> None:
    """Qdrant rejects a filter on an unindexed payload field with a 400, so
    the indexes have to exist before any filter can work. Creating them is
    idempotent; collections made before they existed get them on first use. A
    failure is tried again at the next use."""
    if collection_name in _indexed_collections:
        return
    try:
        for field in (CORPUS_FIELD, INGESTION_FIELD):
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
    except Exception as e:
        logger.warning("could not create the payload indexes of %s: %s", collection_name, describe_failure(e))
        return
    _indexed_collections.add(collection_name)


def _existing(session_id: str) -> str | None:
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        return None
    ensure_indexes(collection_name)
    return collection_name


def get_vectorstore(session_id: str) -> QdrantVectorStore:
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    ensure_indexes(collection_name)
    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# ── What is visible ──────────────────────────────────────────────────────────

def _written_by(ingestions: list[str]) -> FieldCondition:
    return FieldCondition(key=INGESTION_FIELD, match=MatchAny(any=ingestions))


def _legacy() -> Filter:
    """Points from before ids existed: no such field at all. An explicit null
    is not one of them, it is a malformed new point."""
    field = PayloadField(key=INGESTION_FIELD)
    return Filter(must=[IsEmptyCondition(is_empty=field)], must_not=[IsNullCondition(is_null=field)])


def visible(ready: list[str], titles: list[str] | None = None) -> Filter:
    """Applied by Qdrant while it searches, so hidden points never take a
    place among the k results. An id not listed in `ready` is not visible."""
    chosen = title_filter(titles)
    return Filter(should=[_legacy(), *([_written_by(ready)] if ready else [])], must=chosen.must if chosen else None)


# ── Public API ───────────────────────────────────────────────────────────────

class WriteNotConfirmed(Exception):
    """Qdrant did not say that a write is complete. It may still happen."""


def _completed(result: UpdateResult) -> None:
    if result.status != UpdateStatus.COMPLETED:
        raise WriteNotConfirmed(f"Qdrant answered {result.status}")


def embed(docs: list[Document]) -> list[list[float]]:
    return embeddings.embed_documents([doc.page_content for doc in docs])


def insert(session_id: str, ingestion: str, docs: list[Document], vectors: list[list[float]]) -> None:
    """Store chunks for an attempt that has an entry, in the payload format of
    QdrantVectorStore. They stay hidden until that entry is ready."""
    store = get_vectorstore(session_id)  # makes the collection
    _completed(qdrant_client.upsert(store.collection_name, wait=True, points=[
        PointStruct(id=uuid.uuid4().hex, vector=vector, payload={
            store.content_payload_key: doc.page_content, store.metadata_payload_key: doc.metadata,
            INGESTION_FIELD: ingestion})
        for doc, vector in zip(docs, vectors, strict=True)
    ]))


def delete_ingestion(session_id: str, ingestion: str) -> None:
    """Only for an id that ChatDocuments.discard() has returned."""
    if collection_name := _existing(session_id):
        _completed(qdrant_client.delete(
            collection_name, FilterSelector(filter=Filter(must=[_written_by([ingestion])])), wait=True))


def hidden_ingestions(session_id: str, ready: list[str], most: int) -> list[str]:
    """Up to `most` ids that have points here but are not in `ready`, whether
    or not anything still knows them."""
    found: list[str] = []
    collection_name = _existing(session_id)
    while collection_name and len(found) < most:
        points, _ = qdrant_client.scroll(
            collection_name, limit=1, with_payload=[INGESTION_FIELD],
            scroll_filter=Filter(must_not=[
                IsEmptyCondition(is_empty=PayloadField(key=INGESTION_FIELD)),
                *([_written_by([*ready, *found])] if ready or found else []),
            ]))
        if not points:
            break
        ingestion = points[0].payload[INGESTION_FIELD]
        if not isinstance(ingestion, str):
            logger.error("a point in %s has a malformed ingestion id", collection_name)
            break
        found.append(ingestion)
    return found


def list_papers(session_id: str, user_id: str | None) -> list[str]:
    ready = documents.readable(session_id, user_id)
    collection_name = None if ready is None else _existing(session_id)
    if collection_name is None:
        return []
    seen: set[str] = set()
    titles: list[str] = []
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=visible(ready),
            with_payload=True,
            limit=100,
            offset=offset,
        )
        for point in points:
            title = (point.payload or {}).get("metadata", {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        if offset is None:
            break
    return titles


def count_chunks(session_id: str, ready: list[str], *, legacy: bool = True) -> int:
    """Chunks of these documents, and with `legacy` those from before ids."""
    collection_name = _existing(session_id)
    if collection_name is None:
        return 0
    chosen = visible(ready) if legacy else Filter(must=[_written_by(ready)])
    return qdrant_client.count(collection_name, count_filter=chosen, exact=True).count


def count_stored(session_id: str) -> int:
    """Every point of a chat, hidden ones included."""
    collection_name = _existing(session_id)
    return qdrant_client.count(collection_name, exact=True).count if collection_name else 0


def has_legacy_title(session_id: str, title: str) -> bool:
    collection_name = _existing(session_id)
    chosen = Filter(must=[_legacy(), FieldCondition(key=CORPUS_FIELD, match=MatchAny(any=[title]))])
    return bool(collection_name and qdrant_client.count(collection_name, count_filter=chosen, exact=True).count)


def delete_session_vectors(session_id: str) -> bool:
    """Drop a session's whole collection — every chunk and embedding in it.

    Returns True if a collection existed. Raises if Qdrant refuses, so the
    caller can keep the session rather than orphan the data.
    """
    collection_name = get_collection_name(session_id)
    _indexed_collections.discard(collection_name)
    if not qdrant_client.collection_exists(collection_name):
        return False
    qdrant_client.delete_collection(collection_name)
    return True


def title_filter(titles: list[str] | None) -> Filter | None:
    """Restrict a search to specific papers, or None to search them all."""
    cleaned = [t.strip() for t in (titles or []) if t and t.strip()]
    if not cleaned:
        return None
    # langchain-qdrant nests document metadata under a "metadata" payload key.
    return Filter(must=[FieldCondition(key=CORPUS_FIELD, match=MatchAny(any=cleaned))])


def resolve_k(deep: bool, requested: int | None = None) -> int:
    """How many chunks to pull: deep mode wins, and the total is always capped."""
    k = DEEP_K if deep else (requested if requested is not None else DEFAULT_K)
    if deep and requested is not None:
        k = max(DEEP_K, min(requested, MAX_K))
    return max(1, min(k, MAX_K))


def search(
    query: str,
    session_id: str,
    user_id: str | None,
    k: int = DEFAULT_K,
    titles: list[str] | None = None,
) -> list[Document]:
    """The k closest chunks among the documents this user can read in this
    chat, restricted to `titles` when given. Each carries
    metadata["retrieval_score"]: Qdrant's cosine similarity to the query
    (higher is closer, at most 1), unrounded, so a cutoff sees the exact
    value. It replaces any stored value, and a stored retrieval_origin is
    dropped: both describe this
    search, never the document. The model never sees them (wrap_document)."""
    ready = documents.readable(session_id, user_id)
    if ready is None:
        return []
    with limit(VECTOR_SEARCH_DEADLINE_S):  # embedding the question included
        hits = get_vectorstore(session_id).similarity_search_with_score(
            query, k=k, filter=visible(ready, titles)
        )
    docs = []
    for doc, score in hits:
        doc.metadata.pop("retrieval_origin", None)
        doc.metadata["retrieval_score"] = float(score)
        docs.append(doc)
    return docs
