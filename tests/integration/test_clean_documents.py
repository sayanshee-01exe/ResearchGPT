"""python -m backend.maintenance --clean-documents: a dry run unless --apply,
only garbage, one chat at a time and only under its lock."""

import pytest
from langchain_core.documents import Document

from backend import indexing, maintenance, sessions_store, vector_store
from backend.sessions_store import DISCARDED, INDEXING, READY
from backend.thread_lock import thread_locks


def docs(n, text="good"):
    return [Document(page_content=f"{text} {i}", metadata={"title": text}) for i in range(n)]


def garbage(sid, ingestion="f" * 32, n=2):
    vector_store.insert(sid, ingestion, docs(n, "garbage"), vector_store.embed(docs(n, "garbage")))


@pytest.fixture
def chats(tmp_path, monkeypatch, indexed, load_into):
    """a and b: a good document, an interrupted load and unknown vectors.
    old: a chat from before the registry."""
    path = tmp_path / "sessions.json"
    monkeypatch.setattr(sessions_store, "FILE", path)
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(path))
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(tmp_path / "checkpoints.db"))
    for sid in "ab":
        load_into(sid, docs(3))
        entry = next(iter(sessions_store.load(path)[sid]["documents"].values()))
        sessions_store.update(path, lambda s: s[sid]["documents"].update({"e" * 32: {**entry, "state": INDEXING}}))
        garbage(sid, "e" * 32)
        garbage(sid)
    sessions_store.update(path, lambda s: s.update(old={"id": "old", "user_id": "u1"}))
    vector_store.get_vectorstore("old").add_documents(docs(2))
    return path


def stored():
    return [vector_store.count_stored(sid) for sid in ("a", "b", "old")]


def states(path, sid):
    return [e["state"] for e in sessions_store.load(path)[sid]["documents"].values()]


def test_a_dry_run_reports_and_changes_nothing(chats, capsys):
    before = chats.read_bytes()
    assert maintenance.main(["--clean-documents"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "2 chat(s) with leftovers" in out and "2 load(s)" in out
    assert chats.read_bytes() == before and stored() == [7, 7, 2]


def test_apply_deletes_only_what_failed_loads_left(chats, capsys):
    assert maintenance.main(["--clean-documents", "--apply"]) == 0
    assert "2 chat(s) with leftovers" in capsys.readouterr().out
    assert stored() == [3, 3, 2] and states(chats, "a") == states(chats, "b") == [READY, DISCARDED]
    assert maintenance.main(["--clean-documents", "--apply"]) == 0
    assert "0 chat(s) with leftovers" in capsys.readouterr().out


def test_a_chat_in_use_is_skipped(chats, capsys):
    token = thread_locks.acquire("a")
    try:
        assert maintenance.main(["--clean-documents", "--apply"]) == 0
    finally:
        thread_locks.release("a", token)
    assert "1 skipped busy" in capsys.readouterr().out
    assert stored() == [7, 3, 2] and states(chats, "a") == [READY, INDEXING]


def test_a_lock_lost_midway_stops_that_chats_cleaning(chats, monkeypatch):
    real, deleted, lock = vector_store.delete_ingestion, [], thread_locks.impl

    def delete(sid, ingestion):
        real(sid, ingestion)
        deleted.append(sid)
        if sid == "a":
            with lock._mutex:
                lock._mark_lost(lock._holders["a"], "test")

    monkeypatch.setattr(vector_store, "delete_ingestion", delete)
    assert maintenance.main(["--clean-documents", "--apply"]) == 1
    assert deleted == ["a", "b", "b"] and stored() == [5, 3, 2]


def test_one_chat_that_fails_does_not_stop_the_others(chats, monkeypatch, capsys):
    real = indexing.sweep

    def sweep(chat, check):
        if chat.session_id == "a":
            raise RuntimeError("Qdrant said: secret")
        return real(chat, check)

    monkeypatch.setattr(indexing, "sweep", sweep)
    assert maintenance.main(["--clean-documents", "--apply"]) == 1
    out = capsys.readouterr().out
    assert "1 failed" in out and "secret" not in out and stored() == [7, 3, 2]


def test_a_chat_being_deleted_is_left_to_its_delete(chats):
    sessions_store.update(chats, lambda s: s["a"].update(status=sessions_store.DELETING))
    assert maintenance.main(["--clean-documents", "--apply"]) == 0
    assert stored() == [7, 3, 2]


@pytest.mark.parametrize("other", ["--expire-chats", "--prune-checkpoints", "--retry-abandoned-memory"])
def test_it_runs_on_its_own(chats, other):
    with pytest.raises(SystemExit) as refused:
        maintenance.main(["--clean-documents", other])
    assert refused.value.code == 2
