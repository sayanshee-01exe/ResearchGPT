"""Schema version 1: additive, idempotent, safe across processes. Every
database here is synthetic, built in a temp dir from LEGACY_SCHEMA_V1."""

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from backend.memory import consolidate, retrieve, store

REPO = Path(__file__).resolve().parents[2]
NEW_FACT_COLUMNS = [name for name, _ in store._V1_COLUMNS["semantic_facts"]]
NEW_TURN_COLUMNS = [name for name, _ in store._V1_COLUMNS["turn_log"]]
OLD_FACT_ID = "00000000-0000-4000-8000-000000000001"


def legacy_db(path: Path) -> Path:
    """A pre-M1 memory database with one fact and one pending turn."""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(store.LEGACY_SCHEMA_V1)
    conn.execute(
        "INSERT INTO semantic_facts (id, user_id, fact, category, evidence_quote, source_session_id, confidence,"
        " created_at, updated_at) VALUES (?, 'user-a', 'Works on robotics.', 'field', 'I work on robotics',"
        " 's-old', 0.9, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
        (OLD_FACT_ID,),
    )
    conn.execute(
        "INSERT INTO turn_log (user_id, session_id, user_message, assistant_answer, route, created_at)"
        " VALUES ('user-a', 's-old', 'I work on robotics.', 'ok', 'retrieve', '2026-01-01T00:00:00+00:00')"
    )
    conn.close()
    return path


def columns(path: Path, table: str) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
    finally:
        conn.close()


def user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def legacy(memory_db, monkeypatch):
    """The test's memory database, made legacy, and a fresh process view."""
    monkeypatch.setattr(store, "_initialized", set())
    return legacy_db(memory_db)


def reopen(monkeypatch):
    """As after a restart: the process has not initialised the file yet."""
    monkeypatch.setattr(store, "_initialized", set())
    with store.connection():
        pass


def test_a_legacy_database_is_upgraded_in_place(legacy, monkeypatch):
    assert user_version(legacy) == 0
    reopen(monkeypatch)
    assert user_version(legacy) == store.SCHEMA_VERSION == 1
    assert columns(legacy, "semantic_facts")[-len(NEW_FACT_COLUMNS):] == NEW_FACT_COLUMNS
    assert columns(legacy, "turn_log")[-len(NEW_TURN_COLUMNS):] == NEW_TURN_COLUMNS
    [fact] = store.active_facts("user-a")
    assert (fact["fact"], fact["verification_status"], fact["polarity"], fact["statement_at"]) == (
        "Works on robotics.", "legacy_unverified", None, None)
    [turn] = store.pending_turns("user-a")
    assert (turn["attempts"], turn["abandoned_at"], turn["message_at"]) == (0, None, None)


def test_a_fresh_database_and_an_upgraded_one_are_identical(legacy, tmp_path, monkeypatch):
    reopen(monkeypatch)
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "fresh.db")
    reopen(monkeypatch)
    for table in ("semantic_facts", "episodes", "turn_log"):
        assert columns(tmp_path / "fresh.db", table) == columns(legacy, table)
    assert user_version(tmp_path / "fresh.db") == 1


def test_migrating_twice_changes_nothing(legacy, monkeypatch):
    reopen(monkeypatch)
    before = {t: columns(legacy, t) for t in ("semantic_facts", "turn_log")}
    reopen(monkeypatch)
    conn = sqlite3.connect(legacy, isolation_level=None)
    conn.execute("PRAGMA user_version = 0")  # force the slow path: columns are re-checked, not re-added
    store._migrate(conn)
    conn.close()
    assert {t: columns(legacy, t) for t in before} == before
    assert user_version(legacy) == 1


def test_a_failing_migration_rolls_back_every_column(legacy, monkeypatch):
    broken = {
        **store._V1_COLUMNS,
        # The last ALTER fails: NOT NULL without a default cannot be added.
        "turn_log": store._V1_COLUMNS["turn_log"] + [("broken", "INTEGER NOT NULL")],
    }
    monkeypatch.setattr(store, "_V1_COLUMNS", broken)
    with pytest.raises(sqlite3.OperationalError):
        reopen(monkeypatch)
    assert "attribute" not in columns(legacy, "semantic_facts")
    assert "attempts" not in columns(legacy, "turn_log")
    assert user_version(legacy) == 0
    conn = sqlite3.connect(legacy)
    assert conn.execute("SELECT COUNT(*) FROM semantic_facts").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM turn_log").fetchone()[0] == 1
    conn.close()

    monkeypatch.undo()
    monkeypatch.setattr(store, "DB_PATH", legacy)
    reopen(monkeypatch)  # the fixed code migrates the untouched database
    assert user_version(legacy) == 1


MIGRATE_IN_A_PROCESS = """
import os, sys, time
start = float(sys.argv[1])
from backend.memory import store
while time.time() < start:
    time.sleep(0.001)
with store.connection() as conn:
    print(conn.execute("PRAGMA user_version").fetchone()[0])
"""


def test_two_processes_migrate_the_same_legacy_database_at_once(tmp_path):
    path = legacy_db(tmp_path / "shared.db")
    env = {**os.environ, "PAPEER_MEMORY_DB": str(path)}
    start = str(time.time() + 2.0)  # both have imported by then; they open the file together
    procs = [
        subprocess.Popen([sys.executable, "-c", MIGRATE_IN_A_PROCESS, start], cwd=REPO, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    results = [p.communicate(timeout=60) for p in procs]
    for proc, (out, err) in zip(procs, results):
        assert proc.returncode == 0, err
        assert out.strip() == "1"
    names = columns(path, "semantic_facts") + columns(path, "turn_log")
    assert all(names.count(name) == 1 for name in NEW_FACT_COLUMNS + NEW_TURN_COLUMNS)
    assert user_version(path) == 1


def test_legacy_facts_still_recall_through_their_old_points(legacy, monkeypatch, seed, qdrant, emb):
    reopen(monkeypatch)
    from backend.memory import vectors

    # The point as the old code wrote it: same payload as today.
    vectors.upsert_fact(OLD_FACT_ID, "user-a", "field", emb.embed_query("Works on robotics."), qdrant)
    hits = retrieve.fetch_facts("user-a", emb.embed_query("Works on robotics."), client=qdrant)
    assert [f["id"] for f in hits] == [OLD_FACT_ID]
    text, _ = retrieve.format_memory(hits, [], [])
    assert "- [field] Works on robotics. (unverified)" in text


def test_data_survives_a_restart(legacy, monkeypatch, seed):
    reopen(monkeypatch)
    seed.turns("user-a", "s-new", ["I work on SLAM."], message_at="2026-12-01T00:00:00+00:00")
    reopen(monkeypatch)
    pending = store.pending_turns("user-a")
    assert [t["message_at"] for t in pending] == [None, "2026-12-01T00:00:00+00:00"]
    assert len(store.active_facts("user-a")) == 1


def test_a_consolidation_that_cannot_run_never_raises(seed, qdrant, emb, make_llm):
    """Chat calls this on a background thread; it must swallow failures."""
    seed.turns("user-a", "s-1", ["I work on robotics."])
    llm = make_llm({})  # every model call fails (no canned response)
    assert consolidate.consolidate_user("user-a", client=qdrant, embeddings=emb, llm=llm) == 0
