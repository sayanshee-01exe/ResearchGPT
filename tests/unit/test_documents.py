"""When a loaded document is visible, and what can never be: the registry in
sessions.json (backend/documents.py), loading (backend/indexing.py) and the
filter (backend/vector_store.py), on in-memory Qdrant with fake embeddings."""

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.documents import Document
from qdrant_client.models import PointStruct, UpdateResult, UpdateStatus

from backend import documents, guardrails, indexing, json_store, rag_graph, sessions_store, vector_store
from backend.checkpointer import LockLost
from backend.documents import ChatDocuments, identity
from backend.guardrails.uploads import UploadRejected
from backend.json_store import CorruptStore, StoreNotDurable, StoreUnavailable
from backend.sessions_store import DISCARDED, INDEXING, READY
from backend.thread_lock import InProcessThreadLock

BATCH = indexing.BATCH


def chunks(n=3, text="chunk", title="Paper"):
    return [Document(page_content=f"{text} {i}", metadata={"title": title}) for i in range(n)]


@pytest.fixture(autouse=True)
def files(tmp_path, monkeypatch, indexed):
    monkeypatch.setattr(sessions_store, "FILE", tmp_path / "sessions.json")


def entries(sid="s1"):
    return sessions_store.load(sessions_store.FILE)[sid].get("documents")


def states(sid="s1"):
    return sorted(e["state"] for e in (entries(sid) or {}).values())


def record(sid="s1", **fields):
    sessions_store.update(sessions_store.FILE, lambda s: s.__setitem__(sid, {"id": sid, "user_id": "u1", **fields}))


def seen(sid="s1", user="u1"):
    """What a user of the chat can find: the texts, checked by search and list."""
    found = [d.page_content for d in vector_store.search("chunk 0", sid, user, k=500)]
    assert bool(vector_store.list_papers(sid, user)) == bool(found)
    return sorted(found)


def texts(docs):
    return sorted(d.page_content for d in docs)


def late_write(ingestion, docs, sid="s1"):
    vector_store.insert(sid, ingestion, docs, vector_store.embed(docs))


def untagged(docs, sid="s1"):
    vector_store.get_vectorstore(sid).add_documents(docs)  # how every version before ids wrote


class BlindLocks:
    """The lock as seen by a process that has not noticed it lost it."""

    def write_allowed(self, session_id, token):
        return True


def owner(token="new", sid="s1", locks=None):
    return ChatDocuments(sid, "u1", token, locks=locks or BlindLocks())


def failing_insert(monkeypatch, at, fail):
    """The at-th write from now on goes to fail(write) instead."""
    real, count = vector_store.insert, []

    def insert(*args):
        count.append(1)
        return fail(lambda: real(*args)) if len(count) == at else real(*args)

    monkeypatch.setattr(vector_store, "insert", insert)


def boom(write):
    raise RuntimeError("Qdrant is down")


def applied_then_timeout(write):
    write()
    raise TimeoutError("no answer")


# ── A document is visible once, all of it, at its commit ─────────────────────

def test_a_document_appears_only_when_all_of_it_is_stored(load_into, monkeypatch):
    docs, during, real = chunks(2 * BATCH + 5), [], vector_store.insert

    def insert(*args):
        assert states() == [INDEXING]  # on disk before the first vector
        real(*args)
        during.append(seen())

    monkeypatch.setattr(vector_store, "insert", insert)
    load_into("s1", docs)
    assert during == [[], [], []] and seen() == texts(docs) and states() == [READY]
    [entry] = entries().values()
    assert entry["chunks"] == len(docs)


@pytest.mark.parametrize("fail", [boom, applied_then_timeout])
def test_a_load_that_fails_after_a_good_batch_leaves_nothing_visible(load_into, monkeypatch, fail):
    before = chunks(4, "earlier", "Earlier")
    load_into("s1", before, name="earlier.pdf")
    failing_insert(monkeypatch, 2, fail)
    with pytest.raises((RuntimeError, TimeoutError)):
        load_into("s1", chunks(3 * BATCH))
    assert seen() == texts(before) and states() == [DISCARDED, READY]
    assert vector_store.count_stored("s1") == len(before)  # and its vectors are gone


@pytest.mark.parametrize("status", [UpdateStatus.ACKNOWLEDGED, UpdateStatus.WAIT_TIMEOUT])
@pytest.mark.parametrize("batch", [1, 2])
def test_only_a_completed_write_counts(load_into, monkeypatch, status, batch):
    client, count = vector_store.qdrant_client, []
    real = client.upsert

    def upsert(*args, **kwargs):
        count.append(1)
        done = real(*args, **kwargs)
        return UpdateResult(operation_id=1, status=status) if len(count) == batch else done

    monkeypatch.setattr(client, "upsert", upsert)
    with pytest.raises(vector_store.WriteNotConfirmed):
        load_into("s1", chunks(2 * BATCH))
    assert seen() == [] and states() == [DISCARDED] and len(count) == batch


def test_fewer_embeddings_than_chunks_is_a_failed_load(load_into, monkeypatch):
    real = vector_store.embed
    monkeypatch.setattr(vector_store, "embed", lambda docs: real(docs)[:-1])
    with pytest.raises(ValueError):
        load_into("s1", chunks())
    assert seen() == [] and states() == [DISCARDED]


def test_a_document_without_text_is_refused(load_into):
    with pytest.raises(UploadRejected) as refused:
        load_into("s1", [])
    assert refused.value.code == 422 and entries() is None


def test_no_batch_starts_after_a_cancel(load_into, indexed):
    def check():
        if indexed:
            raise SystemExit("cancelled")  # not an Exception, like deadlines.Stopped

    with pytest.raises(SystemExit):
        load_into("s1", chunks(3 * BATCH), check=check)
    assert len(indexed) == BATCH and seen() == [] and states() == [INDEXING]
    load_into("s1", chunks(3 * BATCH))  # the next load ends it
    assert seen() == texts(chunks(3 * BATCH)) and states() == [DISCARDED, READY]


def test_a_cancel_after_the_last_write_still_prevents_the_commit(load_into, monkeypatch, indexed):
    asked, real = [], ChatDocuments.commit

    def cancelled():
        if asked:
            raise SystemExit("cancelled")

    def commit(self, ingestion, replaces, check):
        asked.append(1)  # it comes while the commit waits for the file's lock
        real(self, ingestion, replaces, check)

    monkeypatch.setattr(ChatDocuments, "commit", commit)
    with pytest.raises(SystemExit):
        load_into("s1", chunks(), check=cancelled)
    assert len(indexed) == 3 and seen() == []


# ── Late writes and garbage ──────────────────────────────────────────────────

def test_a_failed_rollback_and_late_writes_stay_invisible_until_swept(load_into, monkeypatch):
    with monkeypatch.context() as m:
        failing_insert(m, 2, boom)
        m.setattr(vector_store, "delete_ingestion", lambda *args: boom(None))
        with pytest.raises(RuntimeError, match="Qdrant is down"):
            load_into("s1", chunks(2 * BATCH))
    [failed] = entries()
    assert vector_store.count_stored("s1") == BATCH and seen() == [] and states() == [DISCARDED]
    late_write(failed, chunks(5, "late"))
    assert seen() == []

    load_into("s1", chunks(2 * BATCH))  # a new attempt with an id of its own
    assert seen() == texts(chunks(2 * BATCH)) and vector_store.count_stored("s1") == 2 * BATCH
    assert len(entries()) == 2 and entries()[failed]["state"] == DISCARDED


def test_a_write_later_than_its_forgotten_entry_is_invisible_and_found(load_into, monkeypatch):
    failing_insert(monkeypatch, 1, boom)
    with pytest.raises(RuntimeError):
        load_into("s1", chunks())
    [failed] = entries()
    load_into("s1", chunks(2, "b", "B"), name="b.pdf")
    assert failed in entries()  # kept for a while
    old = (datetime.now(timezone.utc) - documents.KEEP_DISCARDED - timedelta(seconds=1)).isoformat()
    sessions_store.update(sessions_store.FILE, lambda s: s["s1"]["documents"][failed].update(at=old))
    load_into("s1", chunks(2, "c", "C"), name="c.pdf")
    assert failed not in entries()

    late_write(failed, chunks(4, "late"))
    good = texts(chunks(2, "b") + chunks(2, "c"))
    assert seen() == good
    chat = owner()
    assert indexing.sweep(chat, chat.check) == 1
    assert vector_store.count_stored("s1") == 4 and seen() == good


def test_hidden_chunks_take_no_place_among_the_results(load_into):
    load_into("s1", chunks(2, "weak match"))
    late_write("f" * 32, [Document(page_content="the question", metadata={"title": "Paper"})] * 30)
    for titles in (None, ["Paper"]):
        found = vector_store.search("the question", "s1", "u1", k=2, titles=titles)
        assert texts(found) == ["weak match 0", "weak match 1"]


def test_a_sweep_is_bounded_and_touches_only_garbage(load_into, monkeypatch):
    monkeypatch.setattr(indexing, "SWEEP_LIMIT", 3)
    untagged(chunks(2, "legacy", "Legacy"))
    load_into("s1", chunks())
    load_into("s2", chunks())
    for i in range(5):
        late_write(f"{i:032x}", chunks(1, "garbage"))
        late_write(f"{i:032x}", chunks(1, "garbage"), sid="s2")
    good, chat = texts(chunks(2, "legacy") + chunks()), owner()
    assert [indexing.sweep(chat, chat.check) for _ in range(3)] == [3, 2, 0]
    assert vector_store.count_stored("s1") == 5 and seen() == good
    assert vector_store.count_stored("s2") == 8  # another chat's are its own business


def test_a_failed_sweep_does_not_stop_the_load(load_into, monkeypatch):
    load_into("s1", chunks())
    monkeypatch.setattr(vector_store, "hidden_ingestions", lambda *args: boom(None))
    load_into("s1", chunks(2, "b", "B"), name="b.pdf")
    assert len(seen()) == 5


def test_vectors_are_deleted_only_after_the_discard_is_on_disk(load_into, monkeypatch):
    real, deleted = vector_store.delete_ingestion, []

    def delete(sid, ingestion):
        deleted.append(entries()[ingestion]["state"])
        real(sid, ingestion)

    monkeypatch.setattr(vector_store, "delete_ingestion", delete)
    failing_insert(monkeypatch, 2, boom)
    with pytest.raises(RuntimeError):
        load_into("s1", chunks(2 * BATCH))
    assert deleted == [DISCARDED]


# ── The commit: state, owner, lock, chat ─────────────────────────────────────

def begun(token="old", name="a.pdf", title="Paper", n=3, locks=None):
    """An attempt with every chunk stored, one commit short of visible."""
    chat = owner(token, locks=locks)
    ingestion = chat.begin(source=identity("file", name), title=documents.title_key(title),
                           text=documents.fingerprint(chunks(n, title=title)), chunks=n)
    late_write(ingestion, chunks(n, title=title))
    return chat, ingestion


def commit(chat, ingestion, replaces=()):
    chat.commit(ingestion, replaces, chat.check)


def chat_turn():
    assert sessions_store.touch(sessions_store.FILE, "s1", new_owner=True)


def next_load():
    owner().take_over()


def next_begin():
    owner().begin(source=identity("file", "b.pdf"), title=documents.title_key("B"), text="t", chunks=1)


def next_sweep():
    indexing.sweep(owner(), lambda: None)


@pytest.mark.parametrize("newer", [chat_turn, next_load, next_begin, next_sweep])
def test_a_load_that_lost_its_lock_cannot_commit_once_a_newer_owner_acted(newer):
    """It does not know: its own process still believes in the lock."""
    record()
    chat, ingestion = begun()
    newer()
    with pytest.raises(LockLost):
        commit(chat, ingestion)
    assert entries()[ingestion]["state"] == DISCARDED and seen() == []


@pytest.mark.parametrize("act", [
    lambda old, own, new: indexing.sweep(old, lambda: None),
    lambda old, own, new: old.discard([own, new]),
    lambda old, own, new: old.begin(source="s", title="t", text="x", chunks=1),
    lambda old, own, new: old.commit(own, (), lambda: None),
    lambda old, own, new: old.commit(new, (), lambda: None),
], ids=["sweep", "roll back", "begin", "commit", "commit the newer"])
def test_a_load_that_lost_its_lock_cannot_disturb_a_newer_one(act):
    record()
    old, own = begun("old")
    newer, ingestion = begun("new", "b.pdf", "B", 2)
    with pytest.raises(LockLost):
        act(old, own, ingestion)
    assert entries()[ingestion]["state"] == INDEXING and vector_store.count_stored("s1") == 5
    commit(newer, ingestion)
    assert len(seen()) == 2 and vector_store.list_papers("s1", "u1") == ["B"]


def test_the_window_that_is_left_shows_a_whole_document_or_nothing(load_into):
    """No fencing between the lock and the file: before the newer owner's
    first write here, a stale commit goes through. What it publishes is
    complete, and the newer load of the same file finds it."""
    record()
    commit(*begun())
    load_into("s1", chunks())
    assert seen() == texts(chunks()) and states() == [READY]


def test_a_load_does_not_commit_over_a_document_that_came_meanwhile():
    record()
    chat, ingestion = begun("old")
    sessions_store.update(sessions_store.FILE, lambda s: s["s1"]["documents"].update({"a" * 32: {
        **s["s1"]["documents"][ingestion], "state": READY}}))
    with pytest.raises(LockLost):
        commit(chat, ingestion)
    assert entries()["a" * 32]["state"] == READY and entries()[ingestion]["state"] == INDEXING


@pytest.mark.parametrize("state", [DISCARDED, READY])
def test_only_an_unfinished_attempt_commits(state):
    record()
    chat, ingestion = begun()
    sessions_store.update(sessions_store.FILE, lambda s: s["s1"]["documents"][ingestion].update(state=state))
    with pytest.raises(LockLost):
        commit(chat, ingestion)
    assert states() == [state]


def test_only_the_loader_that_began_it_commits_an_attempt():
    record()
    _, ingestion = begun("old")
    with pytest.raises(LockLost):
        commit(owner("new"), ingestion)
    assert states() == [INDEXING] and seen() == []


def test_the_lock_is_looked_at_again_at_the_commit():
    record()
    locks = InProcessThreadLock()
    token = locks.acquire("s1")
    locks.begin(locks.execution("s1", token))
    chat, ingestion = begun(token, locks=locks)
    with locks._mutex:
        locks._mark_lost(locks._holders["s1"], "test")
    with pytest.raises(LockLost):
        chat.commit(ingestion, (), lambda: None)
    assert states() == [INDEXING] and seen() == []


@pytest.mark.parametrize("how", ["gone", "deleting", "expiring", "other user"])
def test_a_chat_that_is_gone_is_not_recreated_by_a_commit(how):
    record()
    chat, ingestion = begun()
    change = {"gone": lambda s: s.pop("s1"), "other user": lambda s: s["s1"].update(user_id="u2")}.get(
        how, lambda s: s["s1"].update(status=how))
    sessions_store.update(sessions_store.FILE, change)
    before = sessions_store.FILE.read_bytes()
    for step in (owner().take_over, lambda: commit(chat, ingestion), lambda: chat.discard([ingestion]), chat.entries,
                 lambda: chat.begin(source="s", title="t", text="x", chunks=1)):
        with pytest.raises(LockLost):
            step()
    assert sessions_store.FILE.read_bytes() == before
    assert vector_store.search("chunk 0", "s1", "u1") == [] == vector_store.list_papers("s1", "u1")


# ── A commit whose outcome is unclear ────────────────────────────────────────

def fail_commit(monkeypatch, step, error):
    """Break one step of the save that makes a document ready, and only that."""
    real_commit, real_step = ChatDocuments.commit, getattr(json_store, step)

    def commit(self, *args):
        with monkeypatch.context() as m:
            m.setattr(json_store, step, lambda *a: error(lambda: real_step(*a)))
            real_commit(self, *args)

    monkeypatch.setattr(ChatDocuments, "commit", commit)


def not_written(step):
    raise StoreUnavailable("disk full")


def not_confirmed(step):
    raise StoreNotDurable("replaced, not confirmed")


def test_a_commit_that_failed_before_the_file_changed_is_rolled_back(load_into, monkeypatch):
    fail_commit(monkeypatch, "_write", not_written)
    with pytest.raises(StoreUnavailable):
        load_into("s1", chunks())
    assert seen() == [] and states() == [DISCARDED] and vector_store.count_stored("s1") == 0


def test_a_commit_that_failed_after_the_file_changed_deletes_nothing(load_into, monkeypatch, indexed):
    with monkeypatch.context() as m:
        fail_commit(m, "_sync_folder", not_confirmed)
        with pytest.raises(StoreNotDurable):  # the caller is told it is not sure
            load_into("s1", chunks())
    assert states() == [READY] and seen() == texts(chunks())
    load_into("s1", chunks())  # trying again is safe
    assert len(indexed) == 3 and states() == [READY] and seen() == texts(chunks())


@pytest.mark.parametrize("step, error", [("_write", not_written), ("_sync_folder", not_confirmed)])
def test_nothing_is_deleted_while_the_registry_cannot_be_read(load_into, monkeypatch, step, error):
    fail_commit(monkeypatch, step, error)
    monkeypatch.setattr(ChatDocuments, "discard", lambda self, ids: not_written(None))
    with pytest.raises((StoreUnavailable, StoreNotDurable)):
        load_into("s1", chunks())
    assert vector_store.count_stored("s1") == 3


def test_a_ready_document_is_never_released_for_deletion(load_into):
    load_into("s1", chunks())
    [ready] = entries()
    assert owner().discard([ready, "f" * 32]) == {"f" * 32} and states() == [READY]


# ── The same document again ──────────────────────────────────────────────────

def test_loading_a_document_again_changes_nothing(load_into, indexed):
    for _ in range(3):
        load_into("s1", chunks(BATCH + 1))
    assert len(indexed) == BATCH + 1 == len(seen()) and len(entries()) == 1


def lose_a_chunk():
    client, name = vector_store.qdrant_client, vector_store.get_collection_name("s1")
    client.delete(name, [client.scroll(name, limit=1)[0][0].id])


def test_an_incomplete_document_is_replaced_by_a_whole_one(load_into, indexed):
    load_into("s1", chunks())
    lose_a_chunk()
    load_into("s1", chunks())
    assert len(indexed) == 6 and seen() == texts(chunks()) and states() == [DISCARDED, READY]
    assert vector_store.count_stored("s1") == 3


def test_a_failed_replacement_keeps_what_was_there(load_into, monkeypatch):
    load_into("s1", chunks())
    lose_a_chunk()
    kept = seen()
    for step, error in (("insert", boom), ("embed", boom)):
        with monkeypatch.context() as m:
            m.setattr(vector_store, step, lambda *args, error=error: error(None))
            with pytest.raises(RuntimeError):
                load_into("s1", chunks())
        assert seen() == kept and len(kept) == 2 and READY in states()


@pytest.mark.parametrize("docs, name", [
    (chunks(text="changed"), "a.pdf"),                  # the file has changed
    (chunks(text="changed", title="Other"), "a.pdf"),
    (chunks(text="changed"), "b.pdf"),                  # another source, the same title
    (chunks(), "b.pdf"),
])
def test_a_document_is_never_overwritten_or_confused_with_another(load_into, indexed, docs, name):
    load_into("s1", chunks())
    with pytest.raises(UploadRejected) as refused:
        load_into("s1", docs, name=name)
    assert refused.value.code == 409 and "Rename the file" in str(refused.value)
    assert seen() == texts(chunks()) and len(indexed) == 3 and states() == [READY]


def test_the_same_text_under_another_name_is_another_document(load_into):
    load_into("s1", chunks())
    load_into("s1", chunks(title="Copy"), name="copy.pdf")
    assert len(seen()) == 6 and sorted(vector_store.list_papers("s1", "u1")) == ["Copy", "Paper"]


def test_a_document_from_before_ids_is_kept_and_not_overwritten(load_into):
    record()
    untagged(chunks())
    with pytest.raises(UploadRejected) as refused:
        load_into("s1", chunks())
    assert refused.value.code == 409 and seen() == texts(chunks())
    load_into("s1", chunks(2, "b", "B"), name="b.pdf")
    assert seen() == texts(chunks() + chunks(2, "b"))
    assert sorted(vector_store.list_papers("s1", "u1")) == ["B", "Paper"]


@pytest.mark.parametrize("one, other, same", [
    ("https://e.co/a", "HTTPS://E.co:443/a#part", True),
    ("https://e.co", "https://e.co/", True),
    ("https://e.co/a?v=1", "https://e.co/a?v=2", False),
    ("https://e.co/a", "http://e.co/a", False),
    ("https://e.co/a", "https://e.co/A", False),
    ("https://e.co/a", "https://e.co:8443/a", False),
    ("https://x@e.co/a", "https://y@e.co/a", False),
])
def test_the_identity_of_a_link(one, other, same):
    assert (identity("url", one) == identity("url", other)) is same


def test_the_registry_holds_no_name_title_or_address(load_into):
    load_into("s1", chunks(title="Secret title"), name="https://e.co/?token=hidden-value")
    kept = sessions_store.FILE.read_text()
    assert "Secret" not in kept and "e.co" not in kept and "hidden-value" not in kept


# ── Who can read what ────────────────────────────────────────────────────────

def both(sid="s1", user="u1"):
    return vector_store.search("chunk 0", sid, user, k=50), vector_store.list_papers(sid, user)


def test_documents_are_found_only_by_their_user_in_their_chat(load_into):
    load_into("s1", chunks())
    load_into("s2", chunks(1, "other", "Other"), user_id="u2")
    assert seen("s1", "u1") == texts(chunks()) and seen("s2", "u2") == ["other 0"]
    for sid, user in (("s1", "u2"), ("s2", "u1"), ("s1", None), ("s1", ""), ("s3", "u1")):
        assert both(sid, user) == ([], [])


def test_an_id_of_another_chat_opens_nothing(load_into):
    load_into("s1", chunks())
    load_into("s2", chunks(1, "own", "Own"))
    [elsewhere] = entries("s2")
    late_write(elsewhere, chunks(2, "foreign", "Foreign"))
    assert seen("s1") == texts(chunks())


def test_without_a_record_nothing_is_found_not_even_old_documents():
    untagged(chunks())
    assert both() == ([], [])
    sessions_store.update(sessions_store.FILE, lambda s: s.update(s1={"id": "s1"}))  # from before accounts
    assert both(user=None) == ([], [])
    record()
    assert seen() == texts(chunks())  # a record without a registry: from before ids


@pytest.mark.parametrize("registry", [{}, {"documents": {}}])
def test_an_unknown_id_is_never_taken_for_an_old_document(registry):
    record(**registry)
    untagged(chunks())
    late_write("f" * 32, chunks(2, "unknown", "Unknown"))
    client = vector_store.qdrant_client
    client.upsert(vector_store.get_collection_name("s1"), [PointStruct(
        id=1, vector=vector_store.embed(chunks(1))[0],
        payload={"page_content": "null id", "metadata": {"title": "Null"}, "ingestion": None})])
    assert seen() == texts(chunks()) and vector_store.list_papers("s1", "u1") == ["Paper"]


def test_a_files_own_metadata_cannot_set_the_id(load_into, monkeypatch):
    load_into("s1", chunks())
    [ready] = entries()
    spoofed = [Document(page_content="spoofed", metadata={"title": "Spoof", "ingestion": ready})]
    monkeypatch.setattr(ChatDocuments, "commit", lambda *args: boom(None))
    monkeypatch.setattr(vector_store, "delete_ingestion", lambda *args: None)
    with pytest.raises(RuntimeError):
        load_into("s1", spoofed, name="spoof.pdf")
    assert seen() == texts(chunks())


@pytest.mark.parametrize("damage", ["{", '{"s1": 1}', "entry"])
def test_a_damaged_file_raises_instead_of_showing_anything(load_into, damage):
    load_into("s1", chunks())
    if damage == "entry":
        data = json.loads(sessions_store.FILE.read_text())
        next(iter(data["s1"]["documents"].values()))["state"] = "done"
        damage = json.dumps(data)
    sessions_store.FILE.write_text(damage)
    for read in (lambda: vector_store.search("q", "s1", "u1"), lambda: vector_store.list_papers("s1", "u1"),
                 lambda: rag_graph._search_papers({"session_id": "s1", "user_id": "u1"}, "q")):
        with pytest.raises(CorruptStore):  # the turn ends too, not "nothing found"
            read()


@pytest.mark.parametrize("change", [
    lambda e: e.pop("fingerprint"), lambda e: e.update(chunks=0), lambda e: e.update(chunks=True),
    lambda e: e.update(chunks="3"), lambda e: e.update(at="yesterday"), lambda e: e.update(identity=None),
    lambda e: e.update(state="done"),
])
def test_a_malformed_entry_makes_the_file_refused(load_into, change):
    load_into("s1", chunks())
    good = json.loads(sessions_store.FILE.read_text())
    assert sessions_store._valid("s1", good["s1"])
    change(next(iter(good["s1"]["documents"].values())))
    assert not sessions_store._valid("s1", good["s1"])


@pytest.mark.parametrize("registry", [[], None, "x", {"not-an-id": {}}, {"f" * 32: None}])
def test_a_malformed_registry_makes_the_file_refused(registry):
    assert not sessions_store._valid("s1", {"id": "s1", "user_id": "u1", "documents": registry})


# ── Limits ───────────────────────────────────────────────────────────────────

def test_hidden_chunks_do_not_use_up_the_chats_budget_but_have_a_limit(load_into, monkeypatch, indexed):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_CHUNKS_PER_SESSION", 10)
    monkeypatch.setattr(vector_store, "delete_ingestion", lambda *args: boom(None))  # nothing gets cleared
    load_into("s1", chunks(4))
    late_write("e" * 32, chunks(6, "hidden"))
    load_into("s1", chunks(6, "b", "B"), name="b.pdf")  # 10 visible, 16 stored
    with pytest.raises(UploadRejected) as full:
        load_into("s1", chunks(1, "c", "C"), name="c.pdf")
    assert full.value.code == 413 and "limit of 10" in str(full.value)

    record("s2")
    late_write("e" * 32, chunks(15, "hidden"), sid="s2")
    written = len(indexed)
    load_into("s2", chunks(5))  # up to 20 exactly
    late_write("e" * 32, chunks(1, "hidden"), sid="s2")
    with pytest.raises(UploadRejected) as full:
        load_into("s2", chunks(1, "b", "B"), name="b.pdf")
    assert full.value.code == 413 and "remains of failed loads" in str(full.value)
    assert len(indexed) == written + 6  # the refused one wrote nothing


def test_the_room_for_the_whole_document_is_checked_before_every_batch(load_into, monkeypatch, indexed):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_CHUNKS_PER_SESSION", 200)  # 400 stored
    monkeypatch.setattr(vector_store, "delete_ingestion", lambda *args: boom(None))
    real = vector_store.insert

    def insert(sid, ingestion, *rest):
        real(sid, ingestion, *rest)
        if ingestion != "e" * 32:
            late_write("e" * 32, chunks(250, "late"))  # leaves room for one more batch, not for two

    monkeypatch.setattr(vector_store, "insert", insert)
    with pytest.raises(UploadRejected) as full:
        load_into("s1", chunks(2 * BATCH + 30))
    assert full.value.code == 413 and len(indexed) == BATCH + 250 and seen() == []


def test_a_chat_whose_size_is_unknown_accepts_nothing(load_into, monkeypatch, indexed):
    monkeypatch.setattr(vector_store, "count_stored", lambda sid: boom(None))
    with pytest.raises(RuntimeError):
        load_into("s1", chunks())
    assert indexed == [] and seen() == []


# ── Payload indexes ──────────────────────────────────────────────────────────

def test_an_index_that_could_not_be_made_is_tried_again(load_into, monkeypatch):
    made, client = [], vector_store.qdrant_client

    def create(collection_name, field_name, field_schema):
        made.append(field_name)
        if len(made) == 2:
            raise RuntimeError("try later")

    monkeypatch.setattr(client, "create_payload_index", create)
    name = vector_store.get_vectorstore("s1").collection_name
    assert name not in vector_store._indexed_collections
    vector_store.get_vectorstore("s1")
    assert made == ["metadata.title", "ingestion"] * 2 and name in vector_store._indexed_collections


def test_two_loads_into_two_chats_at_once_do_not_disturb_each_other(load_into):
    errors = []

    def load(sid):
        try:
            for i in range(4):
                load_into(sid, chunks(5, f"{sid} {i}", f"T{i}"), name=f"{i}.pdf")
        except Exception as e:
            errors.append(e)

    workers = [threading.Thread(target=load, args=(sid,)) for sid in ("s1", "s2")]
    [w.start() for w in workers]
    [w.join(20) for w in workers]
    assert errors == [] and len(seen("s1")) == len(seen("s2")) == 20 and states("s1") == [READY] * 4
