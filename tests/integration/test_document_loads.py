"""Loading documents through the API: what the client is told, what the chat
then has, and what never leaves the server. Real registry, in-memory Qdrant."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import indexing, json_store, sessions_store, vector_store
from backend.json_store import StoreNotDurable
from backend.sessions_store import DISCARDED, INDEXING, READY

SECRET = "hidden-value"


@pytest.fixture
def env(tmp_path, monkeypatch, indexed):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(sessions_store, "FILE", tmp_path / "sessions.json")
    pages = {}
    monkeypatch.setattr(api, "load_webpage", lambda url: [
        Document(page_content=pages.get(url, "page"), metadata={"title": f"Page {url.split('#')[0]}"})])
    monkeypatch.setattr(api, "load_arxiv", lambda i: [Document(page_content="p", metadata={"title": f"Paper {i}"})])
    client = TestClient(api.app)

    def account(email):
        token = client.post("/api/auth/signup", json={
            "email": email, "name": "Name", "password": "hunter2-password"}).json()["token"]
        return {"Authorization": f"Bearer {token}"}

    class Env:
        headers = account("ada@example.com")
        sid = client.post("/api/sessions", headers=headers).json()["id"]
        base = f"/api/sessions/{sid}/documents"

        def files(self, **contents):
            return client.post(f"{self.base}/files", headers=self.headers, files=[
                ("files", (f"{name}.txt", text.encode(), "text/plain")) for name, text in contents.items()])

        def urls(self, *urls):
            return client.post(f"{self.base}/urls", headers=self.headers, json={"urls": urls})

        def arxiv(self, query):
            return client.post(f"{self.base}/arxiv", headers=self.headers, json={"query": query})

        def titles(self, headers=None):
            return client.get(self.base, headers=headers or self.headers)

        def states(self):
            return [e["state"] for e in sessions_store.load(sessions_store.FILE)[self.sid]["documents"].values()]

    env = Env()
    env.api, env.client, env.account, env.pages = api, client, account, pages
    return env


def test_one_failed_file_keeps_the_others(env, monkeypatch):
    real = vector_store.insert

    def insert(sid, ingestion, docs, vectors):
        real(sid, ingestion, docs, vectors)  # applied, then the answer is lost
        if docs[0].metadata["title"] == "b":
            raise TimeoutError(SECRET)

    monkeypatch.setattr(vector_store, "insert", insert)
    results = env.files(a="first", b="second", c="third").json()
    assert [r["status"] for r in results] == ["ok", "error", "ok"] and SECRET not in json.dumps(results)
    assert sorted(env.titles().json()) == ["a", "c"] and sorted(env.states()) == [DISCARDED, READY, READY]


def test_the_same_file_again_is_ok_and_a_changed_one_is_refused(env, indexed):
    assert [env.files(a="text").json()[0]["status"] for _ in range(2)] == ["ok", "ok"] and len(indexed) == 1
    [result] = env.files(a="other text").json()
    assert (result["status"], result["code"], result["error"]) == ("error", 409, indexing.NAME_TAKEN)
    assert [d.page_content for d in indexed] == ["text"] and env.titles().json() == ["a"]


def test_a_link_is_known_by_its_address_without_the_fragment(env, indexed):
    url = f"https://e.co/a?token={SECRET}"
    assert env.urls(url, f"{url}#part").json()[1]["status"] == "ok" and len(indexed) == 1
    env.pages[url] = "changed"
    [result] = env.urls(url).json()
    assert result["code"] == 409 and SECRET not in result["error"]
    assert SECRET not in sessions_store.FILE.read_text()


def test_every_version_of_an_arxiv_paper_is_one_document(env, indexed):
    for query in ("2401.00001", "2401.00001v1", "https://arxiv.org/abs/2401.00001v3"):
        assert env.arxiv(query).status_code == 200
    assert len(indexed) == 1
    assert env.arxiv("2401.00002").status_code == 200 and len(indexed) == 2


def test_the_registry_is_not_sent_to_the_client(env):
    env.files(a="text")
    assert env.states() == [READY]
    [ingestion] = sessions_store.load(sessions_store.FILE)[env.sid]["documents"]
    for path in ("/api/sessions", env.base, f"/api/sessions/{env.sid}/messages"):
        text = env.client.get(path, headers=env.headers).text
        assert "documents" not in text and "loader" not in text and ingestion not in text


def test_an_unsure_commit_says_so_and_can_be_tried_again(env, monkeypatch, indexed):
    real = json_store._sync_folder

    def sync(path):
        real(path)
        if READY in sessions_store.FILE.read_text():
            raise StoreNotDurable("not confirmed")

    with monkeypatch.context() as m:
        m.setattr(json_store, "_sync_folder", sync)
        response = env.files(a="text")
    assert (response.status_code, response.json()) == (503, env.api.UNCONFIRMED_BODY)
    assert env.titles().json() == ["a"]
    assert env.files(a="text").json()[0]["status"] == "ok" and len(indexed) == 1


def test_a_chat_turn_and_a_new_load_end_an_interrupted_one(env, monkeypatch):
    def left_by_a_crash():
        sessions_store.update(sessions_store.FILE, lambda s: s[env.sid].update(loader="gone", documents={"a" * 32: {
            "state": INDEXING, "identity": "i", "title": "t", "fingerprint": "f", "chunks": 1,
            "at": sessions_store.now_iso()}}))

    left_by_a_crash()
    monkeypatch.setattr(env.api, "check_input", lambda *a, **k: pytest.fail("not needed"))
    monkeypatch.setattr(env.api, "_chat_events", lambda *a, **k: iter(()))
    env.client.post(f"/api/sessions/{env.sid}/chat", headers=env.headers, json={"message": "hi"})
    assert env.states() == [DISCARDED]

    left_by_a_crash()
    seen = []
    monkeypatch.setattr(env.api, "load_webpage", lambda url: seen.append(env.states()) or [])
    env.urls("https://e.co")  # before anything is downloaded
    assert seen == [[DISCARDED]]


def test_another_user_finds_nothing(env):
    env.files(a="text")
    other = env.account("eve@example.com")
    assert env.titles(other).status_code in (403, 404)


def test_a_document_without_text_is_not_reported_as_loaded(env, monkeypatch):
    monkeypatch.setattr(env.api, "load_document", lambda path: [])
    [result] = env.files(a="text").json()
    assert (result["status"], result["code"], result["error"]) == ("error", 422, indexing.NO_TEXT)


def test_a_deleted_chat_takes_its_documents_along(env, monkeypatch):
    env.files(a="text")
    monkeypatch.setattr(env.api, "forget_session", lambda *args: None)
    assert env.client.delete(f"/api/sessions/{env.sid}", headers=env.headers).status_code == 200
    assert not vector_store.qdrant_client.collection_exists(vector_store.get_collection_name(env.sid))
    assert env.titles().status_code == 404
