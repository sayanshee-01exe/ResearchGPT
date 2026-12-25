"""A damaged or unreachable users.json / sessions.json: the API answers a
sanitized 503 and changes nothing, maintenance refuses to run, and separate
processes signing up at once lose and duplicate nothing."""

import json
import multiprocessing
import os
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import json_store, maintenance
from backend.guardrails import ratelimit
from backend.thread_lock import InProcessThreadLock, thread_locks

SIGNUP = {"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}
NEW = {**SIGNUP, "email": "new@example.com"}
MARK = "PRIVATE-RECORD"  # planted in the damaged file: must never reach a client
DAMAGED = {
    "cut-short": b'{"u1": {"id": "u1", "email": "' + MARK.encode(),
    "empty": b"",
    "bad-record": json.dumps({"ok": {"id": "ok"}, "bad": MARK}).encode(),
}
KINDS = [*DAMAGED, *(["unreadable"] if os.geteuid() else [])]  # root reads anything
CHAT = "/api/sessions/{sid}"
REQUESTS = {
    "signup": ("users", "post", "/api/auth/signup", NEW), "login": ("users", "post", "/api/auth/login", SIGNUP),
    "me": ("users", "get", "/api/auth/me", None), "list": ("sessions", "get", "/api/sessions", None),
    "create": ("sessions", "post", "/api/sessions", None), "messages": ("sessions", "get", CHAT + "/messages", None),
    "delete": ("sessions", "delete", CHAT, None), "chat": ("sessions", "post", CHAT + "/chat", {"message": "hi"}),
    "urls": ("sessions", "post", CHAT + "/documents/urls", {"urls": ["https://example.com/a"]}),
    "arxiv": ("sessions", "post", CHAT + "/documents/arxiv", {"query": "2401.00001"}),
}


def damage(file, kind):
    """Damage the file; returns a check that nothing has touched it since."""
    if kind in DAMAGED:
        file.write_bytes(DAMAGED[kind])
    before = file.read_bytes()
    file.chmod(0 if kind == "unreadable" else 0o600)

    def untouched():
        file.chmod(0o600)
        return file.read_bytes() == before
    return untouched


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api, users

    files = {"users": tmp_path / "users.json", "sessions": tmp_path / "sessions.json"}
    monkeypatch.setattr(users, "USERS_FILE", files["users"])
    monkeypatch.setattr(api, "SESSIONS_FILE", files["sessions"])
    client = TestClient(api.app, raise_server_exceptions=False)
    body = client.post("/api/auth/signup", json=SIGNUP).json()
    headers = {"Authorization": f"Bearer {body['token']}"}
    sid = client.post("/api/sessions", headers=headers).json()["id"]

    def call(name, **kwargs):
        _, method, path, data = REQUESTS[name]
        return client.request(method, path.format(sid=sid), headers=headers, **(kwargs or {"json": data}))

    def refused(response):
        """A sanitized 503, with the chat's lock and slot free again."""
        assert response.status_code == 503, response.text
        assert response.json()["code"] == "service_unavailable"
        for leak in (MARK, str(tmp_path), "users.json", "sessions.json", "Error", "Store"):
            assert leak not in response.text
        return ratelimit.chat_slots.held(body["user"]["id"]) == 0 and not thread_locks.is_busy(sid)

    return type("Env", (), dict(api=api, client=client, files=files, call=staticmethod(call),
                                refused=staticmethod(refused), sid=sid, headers=headers))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", REQUESTS)
def test_a_damaged_store_is_a_sanitized_503_and_is_left_as_it_is(env, name, kind):
    untouched = damage(env.files[REQUESTS[name][0]], kind)
    assert env.refused(env.call(name)) and untouched()


@pytest.mark.parametrize("name", ["files", "urls", "arxiv", "delete"])
def test_a_store_damaged_midway_stops_the_request(env, monkeypatch, name):
    """Not a per-file error in a 200, a 400 for the paper or a 502."""
    indexed, checks = [], []

    def load(_):
        checks.append(damage(env.files["sessions"], "cut-short"))
        return [Document(page_content="x", metadata={"title": "t"})]

    for step in ("load_document", "load_webpage", "load_arxiv", "delete_session_vectors"):
        monkeypatch.setattr(env.api, step, load)
    monkeypatch.setattr(env.api, "forget_session", lambda *args: None)
    monkeypatch.setattr(env.api, "add_paper", lambda docs, sid: indexed.append(sid))
    monkeypatch.setattr(env.api, "count_chunks", lambda sid: 0)
    response = env.call(name) if name != "files" else env.client.post(
        f"/api/sessions/{env.sid}/documents/files", headers=env.headers,
        files=[("files", ("p.txt", b"text", "text/plain"))])
    assert env.refused(response) and indexed == [] and [c() for c in checks] == [True]


def test_a_chat_that_cannot_record_its_start_is_503_before_the_graph_runs(env, monkeypatch):
    def touch(path, sid):
        raise json_store.StoreUnavailable("sessions.json is busy")

    monkeypatch.setattr(env.api.sessions_store, "touch", touch)
    assert env.refused(env.call("chat"))


def test_a_finished_answer_survives_a_store_that_cannot_save_its_title(env, monkeypatch):
    class Graph:
        def stream(self, *args, **kwargs):
            return iter(())

        def get_state(self, config):
            return type("State", (), {"values": {"answer": "The answer."}})()

    checks = []
    monkeypatch.setattr(env.api, "graph", Graph())
    monkeypatch.setattr(env.api, "recover_thread", lambda graph, config: False)
    monkeypatch.setattr(env.api, "generate_session_name",
                        lambda message: checks.append(damage(env.files["sessions"], "cut-short")) or "Title")
    monkeypatch.setattr(env.api.memory, "MEMORY_ENABLED", False)
    last = json.loads(env.call("chat").text.strip().splitlines()[-1][6:])
    assert (last["type"], last["answer"], last["session_name"]) == ("done", "The answer.", None)
    assert checks[0]()


def test_an_unconfirmed_signup_says_so_and_the_account_exists(env, monkeypatch):
    def unconfirmed(path):
        raise json_store.StoreNotDurable("users.json was replaced, but not confirmed on disk")

    with monkeypatch.context() as m:
        m.setattr(json_store, "_sync_folder", unconfirmed)
        response = env.call("signup")
    assert env.refused(response)
    assert "may have been saved" in response.json()["message"] and "retry-after" not in response.headers
    assert env.call("login", json=NEW).status_code == 200


# ── Maintenance (dry runs only) ──────────────────────────────────────────────

@pytest.mark.parametrize("kind", KINDS)
def test_maintenance_refuses_a_damaged_sessions_file_before_opening_the_database(tmp_path, monkeypatch, capsys, kind):
    sessions, opened = tmp_path / "sessions.json", []
    sessions.write_text("{}")
    untouched = damage(sessions, kind)
    monkeypatch.setenv("PAPEER_SESSIONS_FILE", str(sessions))
    monkeypatch.setenv("PAPEER_CHECKPOINTS_FILE", str(tmp_path / "checkpoints.db"))
    monkeypatch.setattr(maintenance, "connect", lambda *a, **k: opened.append(a))
    assert maintenance.main(["--prune-checkpoints", "--expire-chats"]) == 1
    out = capsys.readouterr().out
    assert "refusing to run" in out and MARK not in out and opened == [] and untouched()


def test_a_store_that_fails_midway_stops_the_run_and_frees_the_chat():
    def delete(still_held):
        raise json_store.CorruptStore("sessions.json is empty")

    locks = InProcessThreadLock()
    with pytest.raises(json_store.StoreError):  # any other failure is this chat's alone
        maintenance._locked_delete("expire", "s1", "expired", locks, delete, (0, 0))
    assert not locks.is_busy("s1")


# ── Separate processes ───────────────────────────────────────────────────────

def _sign_up(path, emails, start_at, results):
    from backend import users

    users.USERS_FILE = path
    users.hash_password = lambda password: "$2b$12$not-a-real-hash"  # the race, not bcrypt, is under test
    time.sleep(max(0.0, start_at - time.time()))
    for email in emails:
        try:
            results.put(users.create_user(email, "Name", "hunter2-password") and "created")
        except users.EmailAlreadyRegistered:
            results.put("taken")


@pytest.mark.parametrize("same", [False, True], ids=["different-emails", "same-emails"])
def test_signups_in_separate_processes_lose_and_duplicate_nothing(tmp_path, same):
    path, ctx = tmp_path / "users.json", multiprocessing.get_context("spawn")
    # The same address, written four ways, or 100 different ones.
    batches = [[f"{'' if same else p}{i}@example.com" for i in range(25)] for p in "abcd"]
    if same:
        batches = [batches[0], [e.upper() for e in batches[1]], [f" {e} " for e in batches[2]], batches[3]]
    expected = {e.strip().lower() for batch in batches for e in batch}
    results, start_at = ctx.Queue(), time.time() + 3
    workers = [ctx.Process(target=_sign_up, args=(path, emails, start_at, results)) for emails in batches]
    for w in workers:
        w.start()
    outcomes = [results.get(timeout=60) for _ in range(100)]
    for w in workers:
        w.join(60)
    assert [w.exitcode for w in workers] == [0] * 4
    assert outcomes.count("created") == len(expected) == (25 if same else 100)
    assert sorted(u["email"] for u in json.loads(path.read_text()).values()) == sorted(expected)
