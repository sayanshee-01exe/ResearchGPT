"""Two real application processes on one Postgres (opt-in, -m postgres):
they share chats through the advisory lock, and they can start together.
Each process is tests/support/app_process.py: the real app with fakes for
every outside service and sockets limited to loopback."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.postgres

LAUNCHER = Path(__file__).resolve().parents[1] / "support" / "app_process.py"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class App:
    def __init__(self, process, port, log):
        self.process, self.port, self.log = process, port, log
        self.url = f"http://127.0.0.1:{port}"

    def wait_ready(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"app exited with {self.process.returncode}:\n{self.log.read_text()}")
            try:
                if httpx.get(f"{self.url}/api/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise AssertionError(f"app not ready:\n{self.log.read_text()}")

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()


@pytest.fixture
def apps(pg_url, tmp_path):
    started = []
    env = {
        **os.environ,
        "DATABASE_URL": pg_url,
        "PAPEER_USERS_FILE": str(tmp_path / "users.json"),
        "PAPEER_SESSIONS_FILE": str(tmp_path / "sessions.json"),
        "PAPEER_CHECKPOINTS_FILE": str(tmp_path / "unused.db"),
        "PAPEER_MEMORY_DB": str(tmp_path / "memory.db"),
        "APP_GATE_FILE": str(tmp_path / "gate"),
        "APP_ENTERED_FILE": str(tmp_path / "entered"),
        "DB_LOCK_HEARTBEAT_S": "0.5",
        "SHUTDOWN_GRACE_S": "2",
        "SHUTDOWN_CANCEL_WAIT_S": "2",
    }

    def start() -> App:
        port = free_port()
        log = tmp_path / f"app-{port}.log"
        process = subprocess.Popen([sys.executable, str(LAUNCHER), str(port)], env=env, cwd=tmp_path,
                                   stdout=log.open("w"), stderr=subprocess.STDOUT)
        app = App(process, port, log)
        started.append(app)
        return app

    yield start, tmp_path
    for app in started:
        app.stop()


def test_two_app_processes_share_one_chat_through_the_lock(apps):
    start, tmp = apps
    a, b = start(), start()
    a.wait_ready()
    b.wait_ready()
    token = httpx.post(f"{a.url}/api/auth/signup", json={
        "email": "ada@example.com", "name": "Ada", "password": "hunter2-password"}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    sid = httpx.post(f"{a.url}/api/sessions", headers=headers).json()["id"]

    with httpx.Client(timeout=60) as client:
        with client.stream("POST", f"{a.url}/api/sessions/{sid}/chat", headers=headers,
                           json={"message": "hello"}) as live:
            assert live.status_code == 200
            deadline = time.monotonic() + 30
            while not (tmp / "entered").exists():
                assert time.monotonic() < deadline
                time.sleep(0.05)
            busy = httpx.post(f"{b.url}/api/sessions/{sid}/chat", headers=headers, json={"message": "again"})
            assert busy.status_code == 409 and busy.json()["code"] == "thread_busy"
            deleted = httpx.delete(f"{b.url}/api/sessions/{sid}", headers=headers)
            assert deleted.status_code == 409
            (tmp / "gate").write_text("go")
            body = live.read().decode()
        assert '"type": "done"' in body
    (tmp / "entered").unlink()
    after = httpx.post(f"{b.url}/api/sessions/{sid}/chat", headers=headers, json={"message": "again"}, timeout=60)
    assert after.status_code == 200 and '"type": "done"' in after.text


def test_two_app_processes_start_at_once(apps):
    start, _ = apps
    a, b = start(), start()  # both run checkpoint setup and the lock self-check together
    a.wait_ready()
    b.wait_ready()
    assert a.process.poll() is None and b.process.poll() is None
