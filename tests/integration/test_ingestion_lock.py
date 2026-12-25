"""Loading documents (files, URLs, arXiv) holds the chat's lock: a busy chat
answers 409, the session is checked again under the lock and before every
write, a lost lock stops the load, two loads never pass the chunk budget
together, and no chat slot, chat window or sessions.json lock is used."""

import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import guardrails, json_store, sessions_store
from backend.guardrails import ratelimit
from backend.thread_lock import thread_locks


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    indexed, loaded = [], []

    def add_paper(docs, session_id):
        # The sessions.json lock is never held around a Qdrant write.
        assert json_store._mutex.acquire(blocking=False), "sessions lock held during add_paper"
        json_store._mutex.release()
        indexed.extend(docs)

    def loader(kind):
        def load(arg):
            loaded.append((kind, arg))
            return [Document(page_content=kind, metadata={"title": kind}) for _ in range(3)]
        return load

    monkeypatch.setattr(api, "add_paper", add_paper)
    monkeypatch.setattr(api, "count_chunks", lambda session_id: len(indexed))
    monkeypatch.setattr(api, "load_document", loader("file"))
    monkeypatch.setattr(api, "load_webpage", loader("url"))
    monkeypatch.setattr(api, "load_arxiv", loader("arxiv"))

    client = TestClient(api.app)
    body = client.post("/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()
    headers = {"Authorization": f"Bearer {body['token']}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]

    def post(kind):
        url = f"/api/sessions/{sid}/documents/{kind}"
        if kind == "files":
            return client.post(url, headers=headers, files=[("files", ("p.txt", b"text", "text/plain"))])
        if kind == "urls":
            return client.post(url, headers=headers, json={"urls": ["https://example.com/a"]})
        return client.post(url, headers=headers, json={"query": "2401.00001"})

    return type("Env", (), dict(api=api, sid=sid, user_id=body["user"]["id"], post=staticmethod(post),
                               indexed=indexed, loaded=loaded))


KINDS = ["files", "urls", "arxiv"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_load_while_the_chat_is_busy_is_409_and_loads_nothing(env, kind):
    token = thread_locks.acquire(env.sid)  # a turn (or delete) holds the chat
    response = env.post(kind)
    assert response.status_code == 409 and response.json()["code"] == "thread_busy"
    assert env.loaded == [] and env.indexed == []
    thread_locks.release(env.sid, token)
    assert env.post(kind).status_code == 200 and len(env.indexed) == 3


@pytest.mark.parametrize("kind", KINDS)
def test_a_chat_marked_between_the_first_check_and_the_lock_is_404_and_untouched(env, kind, monkeypatch):
    lock = thread_locks.impl
    real_acquire = lock.acquire

    def mark_then_acquire(session_id):  # a delete marks the chat just before the load gets the lock
        sessions_store.update(env.api.SESSIONS_FILE,
                              lambda s: s[session_id].__setitem__("status", sessions_store.DELETING))
        return real_acquire(session_id)

    monkeypatch.setattr(lock, "acquire", mark_then_acquire)
    response = env.post(kind)
    assert response.status_code == 404
    assert env.loaded == [] and env.indexed == []  # checked again under the lock: nothing loaded
    assert not thread_locks.is_busy(env.sid)


@pytest.mark.parametrize("kind", KINDS)
def test_a_lock_lost_mid_load_writes_nothing(env, kind, monkeypatch):
    lock = thread_locks.impl
    real = {"file": env.api.load_document, "url": env.api.load_webpage, "arxiv": env.api.load_arxiv}
    name = {"files": "load_document", "urls": "load_webpage", "arxiv": "load_arxiv"}[kind]
    loader = real[{"files": "file", "urls": "url", "arxiv": "arxiv"}[kind]]

    def load_then_lose(arg):
        with lock._mutex:
            lock._mark_lost(lock._holders[env.sid], "test")
        return loader(arg)

    monkeypatch.setattr(env.api, name, load_then_lose)
    response = env.post(kind)
    assert response.status_code == 503 and response.json()["code"] == "service_unavailable"
    assert env.indexed == []


def test_a_chat_deleted_mid_load_is_never_recreated(env, monkeypatch):
    real = env.api.load_webpage

    def load_then_delete(url):
        sessions_store.update(env.api.SESSIONS_FILE, lambda s: s.pop(env.sid))
        return real(url)

    monkeypatch.setattr(env.api, "load_webpage", load_then_delete)
    assert env.post("urls").status_code == 404
    assert env.indexed == []  # add_paper (which creates the collection) never ran


def test_two_loads_at_once_never_pass_the_chunk_budget_together(env, monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_CHUNKS_PER_SESSION", 4)  # room for one load of 3
    gate, entered = threading.Event(), threading.Event()
    real_scan = env.api.scan_chunks
    first = {"seen": False}

    def scan(docs, name):  # the first load waits between its budget check and its write
        if not first["seen"]:
            first["seen"] = True
            entered.set()
            assert gate.wait(10)
        return real_scan(docs, name)

    monkeypatch.setattr(env.api, "scan_chunks", scan)
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("first", env.post("urls")))
    worker.start()
    assert entered.wait(10)
    second = env.post("urls")
    gate.set()
    worker.join(10)
    assert out["first"].status_code == 200
    assert second.status_code == 409  # not queued, and not admitted past the budget
    assert len(env.indexed) == 3 <= guardrails.UPLOAD_MAX_CHUNKS_PER_SESSION


def test_a_load_takes_no_chat_slot_and_no_chat_window(env):
    assert env.post("urls").status_code == 200
    assert ratelimit.chat_slots.held(env.user_id) == 0
    assert len(ratelimit.chat_window._events.get(env.user_id, ())) == 0
    assert len(ratelimit.ingest_window._events[env.user_id]) == 1  # the ingest window only
