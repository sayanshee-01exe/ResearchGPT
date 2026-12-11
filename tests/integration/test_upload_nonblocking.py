"""A slow upload must not freeze the server for everyone else."""

import time

import anyio
import httpx
import pytest
from langchain_core.documents import Document

SLOW_S = 1.0


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_slow_upload_does_not_delay_health(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(api, "SESSIONS_FILE", tmp_path / "sessions.json")
    monkeypatch.setattr(api, "add_paper", lambda docs, session_id: None)
    monkeypatch.setattr(api, "count_chunks", lambda session_id: 0)

    def slow_loader(path):
        time.sleep(SLOW_S)  # blocking, like PDF parsing and embedding
        return [Document(page_content="text", metadata={})]

    monkeypatch.setattr(api, "load_document", slow_loader)

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token = (await client.post(
            "/api/auth/signup",
            json={"email": "ada@example.com", "name": "Ada", "password": "hunter2-password"},
        )).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        session = (await client.post("/api/sessions", headers=headers)).json()["id"]

        health_s = {}

        async def upload():
            response = await client.post(
                f"/api/sessions/{session}/documents/files", headers=headers,
                files=[("files", ("paper.txt", b"hello", "text/plain"))],
            )
            assert response.json()[0]["status"] == "ok"

        async def health():
            # Timed from before the sleep: a blocked event loop delays the
            # sleep itself, so starting the clock after it would hide the stall.
            started = time.monotonic()
            await anyio.sleep(0.2)  # let the upload start first
            assert (await client.get("/api/health")).status_code == 200
            health_s["elapsed"] = time.monotonic() - started

        async with anyio.create_task_group() as tg:
            tg.start_soon(upload)
            tg.start_soon(health)

    assert health_s["elapsed"] < 0.2 + 0.5
