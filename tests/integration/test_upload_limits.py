"""Upload endpoint limits: per-file errors in the results list, request-level
413 on Content-Length, and the per-session chunk budget on every path."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import guardrails

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    indexed = []
    monkeypatch.setattr(api, "add_paper", lambda docs, session_id: indexed.extend(docs))
    monkeypatch.setattr(api, "count_chunks", lambda session_id: len(indexed))
    loaded = []

    def fake_loader(path):
        loaded.append(path)
        return [Document(page_content="chunk", metadata={}) for _ in range(3)]

    monkeypatch.setattr(api, "load_document", fake_loader)
    monkeypatch.setattr(api, "load_webpage", lambda url: [Document(page_content="w", metadata={})] * 3)
    monkeypatch.setattr(api, "load_arxiv", lambda q: [Document(page_content="a", metadata={"title": "A"})] * 3)

    client = TestClient(api.app)
    token = client.post(
        "/api/auth/signup",
        json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    session = client.post("/api/sessions", headers=headers).json()["id"]
    return {"client": client, "headers": headers, "session": session, "indexed": indexed, "loaded": loaded}


def upload(env, files, **kwargs):
    return env["client"].post(
        f"/api/sessions/{env['session']}/documents/files", headers=env["headers"], files=files, **kwargs
    )


def test_each_bad_file_gets_its_own_error_and_good_ones_still_load(env, monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_MB", 0.001)  # ~1 KB
    response = upload(env, [
        ("files", ("good.pdf", PDF, "application/pdf")),
        ("files", ("fake.pdf", b"<html>", "application/pdf")),
        ("files", ("tool.exe", b"MZ", "application/octet-stream")),
        ("files", ("big.txt", b"x" * 2000, "text/plain")),
        ("files", ("../../secret/notes.md", b"# Notes", "text/markdown")),
    ])
    assert response.status_code == 200
    results = response.json()
    assert [(r["name"], r["status"], r.get("code")) for r in results] == [
        ("good.pdf", "ok", None),
        ("fake.pdf", "error", 415),
        ("tool.exe", "error", 415),
        ("big.txt", "error", 413),
        ("../../secret/notes.md", "ok", None),  # name echoes what the client sent
    ]
    # The title, which the model and the UI see, is never a path.
    assert {d.metadata["title"] for d in env["indexed"]} == {"good", "notes"}
    assert len(env["loaded"]) == 2


def test_files_beyond_the_count_limit_are_422(env):
    files = [("files", (f"p{i}.txt", b"text", "text/plain")) for i in range(7)]
    results = upload(env, files).json()
    assert [r["status"] for r in results] == ["ok"] * 5 + ["error"] * 2
    assert [r.get("code") for r in results[5:]] == [422, 422]
    assert len(env["loaded"]) == 5


def test_oversized_request_is_refused_before_parsing(env, monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_MB", 0.001)
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_FILES", 1)
    response = upload(env, [("files", ("big.txt", b"x" * (2 * 1024 * 1024), "text/plain"))])
    assert response.status_code == 413
    assert "Upload too large" in response.json()["detail"]
    assert env["loaded"] == []


def test_chunk_budget_applies_to_files_urls_and_arxiv(env, monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_CHUNKS_PER_SESSION", 7)
    first, second, third = upload(env, [
        ("files", ("a.txt", b"a", "text/plain")),
        ("files", ("b.txt", b"b", "text/plain")),
        ("files", ("c.txt", b"c", "text/plain")),
    ]).json()
    assert (first["status"], second["status"]) == ("ok", "ok")
    assert third["status"] == "error" and third["code"] == 413
    assert len(env["indexed"]) == 6

    urls = env["client"].post(
        f"/api/sessions/{env['session']}/documents/urls",
        headers=env["headers"], json={"urls": ["https://example.com"]},
    ).json()
    assert urls[0]["code"] == 413

    arxiv = env["client"].post(
        f"/api/sessions/{env['session']}/documents/arxiv",
        headers=env["headers"], json={"query": "1706.03762"},
    )
    assert arxiv.status_code == 413
    assert len(env["indexed"]) == 6
