"""Which documents a chat can use: the registry in its record (sessions.json).

A document exists for its chat when its entry says "ready", and only then.
Vectors in Qdrant carry the id of the attempt that wrote them; what an id is
worth is decided here, never there:

    indexing -> ready        everything was stored, and this is the commit
    indexing -> discarded    failed, cancelled, or its worker is gone
    ready    -> discarded    an incomplete copy, replaced by a complete one

Nothing leaves "discarded", and an id is never used twice, so a write that
reaches Qdrant late can never become visible. Vectors are deleted only for an
id that is discarded, or that no entry knows any more.

Every change is one locked, atomic save of the file, which looks again at the
chat, its user, the entry and the chat's lock. The lock may live in Postgres
and this file does not: a lock lost a moment ago, unknown to this process, is
not seen (no fencing across the two). So the record also names its "loader":
whoever gets the lock takes that over with its first save and discards what
is unfinished, and from then on the previous one can change nothing here.

Entries hold no text of the user: a title or an address is stored as a hash,
since a link can contain a secret.
"""

import hashlib
import json
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from langchain_core.documents import Document

from backend import sessions_store
from backend.checkpointer import LockLost
from backend.sessions_store import DISCARDED, INDEXING, READY
from backend.thread_lock import thread_locks

# How long a discarded entry stays. Only housekeeping: a write that arrives
# later is invisible with or without its entry, and found by the next sweep.
KEEP_DISCARDED = timedelta(minutes=10)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def identity(kind: str, value: str) -> str:
    """What makes two loads the same document: a file's name, a page's address
    without its fragment, an arXiv id without its version. Never the title."""
    if kind == "url":
        parts = urlsplit(value.strip())
        host = (parts.hostname or "").lower()
        port = "" if parts.port in (None, {"http": 80, "https": 443}.get(parts.scheme)) else f":{parts.port}"
        login = parts.netloc.rpartition("@")[0]
        value = json.dumps([parts.scheme, login, host + port, parts.path or "/", parts.query])
    return _digest(f"{kind}:{unicodedata.normalize('NFC', value)}")


def title_key(title: str) -> str:
    return _digest(f"title:{unicodedata.normalize('NFC', title)}")


def fingerprint(docs: list[Document]) -> str:
    """Of the chunks' text: the same file gives the same one."""
    return _digest(json.dumps([doc.page_content for doc in docs]))


def _is_open(record: dict | None, user_id: str | None) -> bool:
    return (record is not None and user_id is not None and record.get("user_id") == user_id
            and not sessions_store.is_marked(record))


def readable(session_id: str, user_id: str | None) -> list[str] | None:
    """The ids whose vectors this user may read in this chat. None: no such
    chat for them, so nothing at all, not even vectors from before ids. A
    damaged file raises StoreError."""
    record = sessions_store.load(sessions_store.FILE).get(session_id)
    if not _is_open(record, user_id):
        return None
    return [i for i, entry in record.get("documents", {}).items() if entry["state"] == READY]


class ChatDocuments:
    """One chat's registry, for whoever holds the chat's lock (`token`)."""

    def __init__(self, session_id: str, user_id: str, token: str, *, path: Path | None = None, locks=thread_locks):
        self.session_id, self.user_id, self.token = session_id, user_id, token
        self._path, self._locks = path or sessions_store.FILE, locks
        self._taken_over = False

    def check(self) -> None:
        """LockLost unless the chat is still ours to change."""
        if not self._locks.write_allowed(self.session_id, self.token):
            raise LockLost(f"lost the lock on chat {self.session_id} while changing its documents")

    def entries(self) -> dict[str, dict] | None:
        """None for a chat that has never had an entry."""
        record = sessions_store.load(self._path).get(self.session_id)
        self._require_open(record)
        return record.get("documents")

    def _require_open(self, record: dict | None) -> None:
        if not _is_open(record, self.user_id):
            raise LockLost(f"chat {self.session_id} is gone")

    def _change(self, change: Callable[[dict[str, dict]], object]):
        def locked(sessions: dict):
            record = sessions.get(self.session_id)
            self._require_open(record)  # never recreated
            self.check()
            if not self._taken_over:  # once: later, another name there is a newer owner's
                self._taken_over = True
                sessions_store.end_loads(record, loader=self.token)
            elif record.get("loader") != self.token:
                raise LockLost(f"chat {self.session_id} has a newer owner")
            return change(record.setdefault("documents", {}))

        return sessions_store.update(self._path, locked)

    def take_over(self) -> None:
        """What the holder of the chat's lock does first: a load that is not
        finished by now has lost that lock, and can never commit after this."""
        self._change(lambda entries: None)

    def begin(self, *, source: str, title: str, text: str, chunks: int) -> str:
        """A new attempt, on disk before its first vector is written."""
        ingestion = uuid.uuid4().hex

        def add(entries: dict[str, dict]) -> None:
            sessions_store.discard_unfinished(entries)  # an earlier one of this request
            entries[ingestion] = {
                "state": INDEXING, "identity": source, "title": title, "fingerprint": text,
                "chunks": chunks, "at": sessions_store.now_iso(),
            }

        self._change(add)
        return ingestion

    def commit(self, ingestion: str, replaces: Iterable[str], check: Callable[[], None]) -> None:
        """The one moment a document becomes visible. Refused for an attempt
        that is not unfinished any more, and when another document of this
        name got there first. `check` is asked once more,
        with the file locked: a cancel seen by then keeps it hidden."""
        def publish(entries: dict[str, dict]) -> None:
            check()
            entry = entries.get(ingestion)
            if entry is None or entry["state"] != INDEXING:
                raise LockLost(f"a load into chat {self.session_id} was given up meanwhile")
            now = sessions_store.now_iso()
            for other, known in entries.items():
                if known["state"] == READY and clash(known, entry["identity"], entry["title"]):
                    if other not in replaces:
                        raise LockLost(f"another load into chat {self.session_id} has committed this document")
                    known.update(state=DISCARDED, at=now)
            entry.update(state=READY, at=now)

        self._change(publish)

    def discard(self, ingestions: Iterable[str]) -> set[str]:
        """End what is unfinished among them. Returns those whose vectors may
        be deleted: discarded, or known to no entry. Never a ready one, so
        this also settles a commit whose outcome is unclear."""
        def end(entries: dict[str, dict]) -> set[str]:
            asked = set(ingestions)
            sessions_store.discard_unfinished({i: e for i, e in entries.items() if i in asked})
            return {i for i in asked if i not in entries or entries[i]["state"] == DISCARDED}

        return self._change(end)

    def forget_discarded(self) -> None:
        """Drop old discarded entries; the caller has deleted their vectors."""
        limit = datetime.now(timezone.utc) - KEEP_DISCARDED

        def old(entry: dict) -> bool:
            return entry["state"] == DISCARDED and datetime.fromisoformat(entry["at"]).astimezone(timezone.utc) < limit

        def drop(entries: dict[str, dict]) -> None:
            for ingestion in [i for i, entry in entries.items() if old(entry)]:
                del entries[ingestion]

        if any(old(entry) for entry in (self.entries() or {}).values()):
            self._change(drop)


def clash(entry: dict, source: str, title: str) -> bool:
    """The same document, or one that search could not tell from it: papers
    are chosen and filtered by title."""
    return entry["identity"] == source or entry["title"] == title
