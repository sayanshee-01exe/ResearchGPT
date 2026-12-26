"""Loading a document into a chat, and clearing away what failed loads left.

One load: an entry "indexing" on disk, then the chunks in batches, each
acknowledged as completed by Qdrant, then the commit (backend/documents.py).
Only that commit makes the document visible. Everything that deletes vectors
here is housekeeping: nothing depends on it having worked.
"""

import logging
from collections.abc import Callable

from langchain_core.documents import Document

from backend import vector_store
from backend.deadlines import limit
from backend.documents import ChatDocuments, clash, fingerprint, title_key
from backend.guardrails.output import describe_failure
from backend.guardrails.uploads import UploadRejected, check_chunk_budget, max_stored_chunks
from backend.sessions_store import INDEXING, READY

logger = logging.getLogger(__name__)

BATCH = 64
SWEEP_LIMIT = 20  # attempts cleared at a time; more wait for the next sweep
SWEEP_S = 10

NO_TEXT = "No text could be found in this document."
NAME_TAKEN = (
    "This chat already has a document with this name, title or address, and its content is different or "
    "cannot be compared. It was kept, and this one was not loaded. Rename the file, or use a new chat."
)
STORAGE_FULL = (
    "This chat still holds the remains of failed loads, so there is no room for this document now. "
    "Try again later, or use a new chat."
)


def index_document(docs: list[Document], chat: ChatDocuments, source: str,
                   check: Callable[[], None] | None = None) -> None:
    """Load the chunks as one document, or raise and leave nothing visible.
    Loading what is there already changes nothing. `source` is its
    documents.identity(). `check` raises when the load has to stop; it runs
    before every batch, every write and the commit."""
    check = check or chat.check
    if not docs:
        raise UploadRejected(422, NO_TEXT)
    check()
    _sweep_first(chat, check)

    sid, title, text = chat.session_id, title_key(docs[0].metadata["title"]), fingerprint(docs)
    ready = {i: e for i, e in (chat.entries() or {}).items() if e["state"] == READY}
    same = {i: e for i, e in ready.items() if clash(e, source, title)}
    for ingestion, entry in same.items():
        if entry["identity"] != source or entry["fingerprint"] != text:
            raise UploadRejected(409, NAME_TAKEN)
    for ingestion, entry in same.items():
        if vector_store.count_chunks(sid, [ingestion], legacy=False) == entry["chunks"]:
            return  # loaded before, and all of it is still there
    if vector_store.has_legacy_title(sid, docs[0].metadata["title"]):
        raise UploadRejected(409, NAME_TAKEN)  # nothing to compare it with
    check_chunk_budget(vector_store.count_chunks(sid, [i for i in ready if i not in same]), len(docs))

    check()
    ingestion = chat.begin(source=source, title=title, text=text, chunks=len(docs))
    try:
        for start in range(0, len(docs), BATCH):
            batch = docs[start:start + BATCH]
            check()
            vectors = vector_store.embed(batch)
            check()
            if vector_store.count_stored(sid) + len(docs) - start > max_stored_chunks():
                raise UploadRejected(413, STORAGE_FULL)
            vector_store.insert(sid, ingestion, batch, vectors)
        chat.commit(ingestion, same, check)
    except Exception:
        _undo(chat, [ingestion], check)
        raise
    if same:
        _undo(chat, same, check)


def _undo(chat: ChatDocuments, ingestions, check: Callable[[], None]) -> None:
    """Never raises. Nothing is touched once the load had to stop: whoever has
    the chat's lock next clears up. After a commit that failed, only the
    registry can say whether it did: what is ready there is kept."""
    try:
        check()
        with limit(SWEEP_S):
            for ingestion in chat.discard(ingestions):
                vector_store.delete_ingestion(chat.session_id, ingestion)
    except Exception as e:
        logger.warning("a load into session %s left something to clear up: %s", chat.session_id, describe_failure(e))


def _sweep_first(chat: ChatDocuments, check: Callable[[], None]) -> None:
    try:
        sweep(chat, check)
    except Exception as e:
        check()  # a chat that is lost or gone ends the load; a failed sweep does not
        logger.warning("clearing up session %s failed: %s", chat.session_id, describe_failure(e))


def leftovers(session_id: str, entries: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(unfinished entries, ids of hidden vectors): what a sweep would clear,
    at most SWEEP_LIMIT ids. Also finds vectors whose entry is long gone."""
    ready = [i for i, entry in entries.items() if entry["state"] == READY]
    return ([i for i, entry in entries.items() if entry["state"] == INDEXING],
            vector_store.hidden_ingestions(session_id, ready, SWEEP_LIMIT))


def sweep(chat: ChatDocuments, check: Callable[[], None]) -> int:
    """Clear away failed and interrupted loads; returns how many. Only for the
    holder of the chat's lock, so whatever is unfinished has no worker."""
    entries = chat.entries()
    if entries is None:
        return 0  # nothing here was ever loaded with an id
    with limit(SWEEP_S):
        unfinished, hidden = leftovers(chat.session_id, entries)
        if unfinished or hidden:
            discarded = chat.discard([*unfinished, *hidden])
            for ingestion in hidden:
                check()
                if ingestion in discarded:
                    vector_store.delete_ingestion(chat.session_id, ingestion)
        if len(hidden) < SWEEP_LIMIT:
            chat.forget_discarded()
    return len({*unfinished, *hidden})
