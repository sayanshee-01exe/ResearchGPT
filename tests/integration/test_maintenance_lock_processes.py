"""The SQLite maintenance lock across real OS processes: while the API (or a
shared holder) has checkpoints.db open, `maintenance --apply` refuses and
changes nothing; dry runs still work; once the holder is gone it runs; paths
that name the same file (symlink, relative) share one lock; and the API does
not start while maintenance holds it.

Every process uses temporary files, DATABASE_URL="" and the suite's dummy
keys. Expiry with --apply is never run here."""

import hashlib
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from backend import checkpointer
from backend.checkpointer import make_checkpointer

ROOT = Path(__file__).resolve().parents[2]
HOLDER = ROOT / "tests" / "support" / "maint_lock_holder.py"


def make_db(path: Path) -> None:
    """A checkpoint database with prunable history (three checkpoints)."""
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    saver.setup()
    from langgraph.checkpoint.base import empty_checkpoint

    config = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    for _ in range(3):
        checkpoint = empty_checkpoint()
        config = saver.put(config, checkpoint, {"source": "loop", "step": 0, "parents": {}}, {})
    saver.conn.close()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def env_for(tmp_path: Path, db: Path) -> dict:
    return {
        **os.environ,
        "DATABASE_URL": "",
        "PAPEER_CHECKPOINTS_FILE": str(db),
        "PAPEER_SESSIONS_FILE": str(tmp_path / "sessions.json"),
        "PAPEER_USERS_FILE": str(tmp_path / "users.json"),
        "PAPEER_MEMORY_DB": str(tmp_path / "memory.db"),
    }


class Holder:
    def __init__(self, tmp_path: Path, db: Path, mode: str, name: str):
        self.ready, self.gate = tmp_path / f"{name}.ready", tmp_path / f"{name}.gate"
        self.process = subprocess.Popen(
            [sys.executable, str(HOLDER), str(db), mode, str(self.ready), str(self.gate)],
            env=env_for(tmp_path, db), cwd=tmp_path)
        deadline = time.monotonic() + 30
        while not self.ready.exists():
            assert self.process.poll() is None, "the holder exited early"
            assert time.monotonic() < deadline, "the holder never took the lock"
            time.sleep(0.05)
        assert self.ready.read_text() == "held"

    def stop(self) -> None:
        self.gate.write_text("go")
        assert self.process.wait(30) == 0


def maintenance(tmp_path: Path, db_arg: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "backend.maintenance", "--prune-checkpoints", *args],
        env=env_for(tmp_path, Path(db_arg)), cwd=ROOT, capture_output=True, text=True, timeout=60)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "checkpoints.db"
    make_db(path)
    return path


def test_apply_is_refused_while_the_api_holds_the_store_and_runs_once_it_is_gone(tmp_path, db):
    api = Holder(tmp_path, db, "api", "api")  # the API's own startup path
    try:
        before = digest(db)
        refused = maintenance(tmp_path, str(db), "--apply")
        assert refused.returncode == 1
        assert f"refused: the API (or another maintenance run) is using {db}; stop it first. " \
               "Nothing was changed." in refused.stdout
        assert digest(db) == before  # untouched
        dry = maintenance(tmp_path, str(db))
        assert dry.returncode == 0 and "DRY RUN" in dry.stdout
        assert digest(db) == before
    finally:
        api.stop()
    applied = maintenance(tmp_path, str(db), "--apply")
    assert applied.returncode == 0, applied.stdout + applied.stderr
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 1  # pruned


def test_a_symlink_or_relative_path_to_the_same_file_shares_the_lock(tmp_path, db):
    link = tmp_path / "link.db"
    link.symlink_to(db)
    holder = Holder(tmp_path, db, "shared", "shared")
    try:
        before = digest(db)
        via_link = maintenance(tmp_path, str(link), "--apply")
        assert via_link.returncode == 1 and "refused" in via_link.stdout
        relative = os.path.relpath(db, ROOT)  # maintenance runs from the repo root
        via_relative = maintenance(tmp_path, relative, "--apply")
        assert via_relative.returncode == 1 and "refused" in via_relative.stdout
        assert digest(db) == before
    finally:
        holder.stop()


def test_two_shared_holders_coexist(tmp_path, db):
    one = Holder(tmp_path, db, "shared", "one")
    two = Holder(tmp_path, db, "api", "two")  # a second worker of the API
    one.stop()
    two.stop()


def test_the_api_does_not_start_while_maintenance_holds_the_lock(tmp_path, monkeypatch):
    missing = tmp_path / "new" / "checkpoints.db"
    missing.parent.mkdir()
    holder = Holder(tmp_path, missing, "exclusive", "maint")
    try:
        monkeypatch.setattr(checkpointer, "DB_CONNECT_TIMEOUT_S", 0.5)
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="maintenance is running on .*checkpoints.db; "
                                               "start the app again once it has finished"):
            make_checkpointer(sqlite_path=str(missing), url="")
        assert time.monotonic() - started < 5
        assert not missing.exists()  # SQLite was never opened, so never created
    finally:
        holder.stop()
