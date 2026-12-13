"""SQLite source of truth for long-term memory.

Qdrant only indexes these rows; every read is hydrated from here, so a stray
vector can never surface a deleted or superseded fact.

A new connection is opened per operation and never shared across threads:
consolidation runs on background threads, and a shared sqlite3 connection is
not safe to use concurrently. WAL + busy_timeout let readers proceed while a
consolidation commits, and let concurrent writers (including other uvicorn
workers) queue instead of failing with "database is locked".
"""

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

DB_PATH = Path(os.environ.get("PAPEER_MEMORY_DB", "memory.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS semantic_facts (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    fact              TEXT NOT NULL,
    category          TEXT NOT NULL,
    evidence_quote    TEXT NOT NULL,
    source_session_id TEXT,
    confidence        REAL NOT NULL,
    status            TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded')),
    superseded_by     TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_user_status ON semantic_facts (user_id, status);

CREATE TABLE IF NOT EXISTS episodes (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL UNIQUE,
    summary     TEXT NOT NULL,
    topics      TEXT NOT NULL DEFAULT '[]',
    papers      TEXT NOT NULL DEFAULT '[]',
    turn_count  INTEGER NOT NULL DEFAULT 0,
    started_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    -- Qdrant point currently indexing this episode. Each summary version gets
    -- a fresh point so a rolled-back consolidation never overwrites a live one.
    vector_id   TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_user_updated ON episodes (user_id, updated_at);

CREATE TABLE IF NOT EXISTS turn_log (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT NOT NULL,
    session_id       TEXT NOT NULL,
    user_message     TEXT NOT NULL,
    assistant_answer TEXT NOT NULL,
    route            TEXT,
    created_at       TEXT NOT NULL,
    consolidated     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_turns_user_pending ON turn_log (user_id, consolidated);
"""

_initialized: set[str] = set()
_init_lock = threading.Lock()


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


# ── Connections ──────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    # isolation_level=None: no implicit transactions, so `transaction()` is
    # the only place a write lock is taken and its scope is explicit.
    conn = sqlite3.connect(DB_PATH, timeout=5, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    key = str(Path(DB_PATH).resolve())
    if key not in _initialized:
        with _init_lock:
            if key not in _initialized:
                # Converting a fresh file to WAL needs an exclusive lock and
                # ignores busy_timeout, so concurrent first connections fail
                # with "database is locked". Convert once, under the lock,
                # before any other connection gets here.
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                _initialized.add(key)
    # WAL is persistent, so after the conversion this is a cheap no-op.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE takes the write lock up front, so a claim-and-write is
    serialized against every other writer, in this process or another."""
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()


def _fact(row: sqlite3.Row) -> dict:
    return dict(row)


def _episode(row: sqlite3.Row) -> dict:
    out = dict(row)
    out["topics"] = json.loads(out.get("topics") or "[]")
    out["papers"] = json.loads(out.get("papers") or "[]")
    return out


# ── Turn log ─────────────────────────────────────────────────────────────────

def log_turn(
    user_id: str, session_id: str, user_message: str, assistant_answer: str, route: str | None
) -> int:
    with connection() as conn:
        cur = conn.execute(
            "INSERT INTO turn_log (user_id, session_id, user_message, assistant_answer, route, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, session_id, user_message, assistant_answer, route, now_iso()),
        )
        return int(cur.lastrowid)


def pending_stats(user_id: str) -> tuple[int, str | None]:
    """(unconsolidated turn count, created_at of the oldest one)."""
    with connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*), MIN(created_at) FROM turn_log WHERE user_id = ? AND consolidated = 0",
            (user_id,),
        ).fetchone()
    return int(row[0]), row[1]


def pending_turns(user_id: str) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM turn_log WHERE user_id = ? AND consolidated = 0 ORDER BY id",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def claim_turns(conn: sqlite3.Connection, turn_ids: list[int]) -> int:
    """Mark exactly these turns consolidated. The `consolidated = 0` guard is
    the claim: a rowcount short of len(turn_ids) means another run took them
    or they were deleted, and the caller must roll back."""
    if not turn_ids:
        return 0
    marks = ",".join("?" * len(turn_ids))
    cur = conn.execute(
        f"UPDATE turn_log SET consolidated = 1 WHERE id IN ({marks}) AND consolidated = 0",
        turn_ids,
    )
    return cur.rowcount


def delete_old_turns(*, consolidated_before: str, any_before: str) -> int:
    """Delete turns (every user): consolidated ones created before
    consolidated_before, and all ones created before any_before. A pending
    turn deleted mid-consolidation makes that run lose its claim and roll back."""
    with transaction() as conn:
        cur = conn.execute(
            "DELETE FROM turn_log WHERE (consolidated = 1 AND created_at < ?) OR created_at < ?",
            (consolidated_before, any_before),
        )
        return cur.rowcount


# ── Semantic facts ───────────────────────────────────────────────────────────

def active_facts(user_id: str) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM semantic_facts WHERE user_id = ? AND status = 'active'"
            " ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return [_fact(r) for r in rows]


def active_facts_by_id(user_id: str, fact_ids: list[str]) -> dict[str, dict]:
    if not fact_ids:
        return {}
    marks = ",".join("?" * len(fact_ids))
    with connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM semantic_facts WHERE user_id = ? AND status = 'active' AND id IN ({marks})",
            [user_id, *fact_ids],
        ).fetchall()
    return {r["id"]: _fact(r) for r in rows}


def count_active_facts(user_id: str, conn: sqlite3.Connection | None = None) -> int:
    """Pass `conn` to count inside an open transaction (the cap check)."""
    sql = "SELECT COUNT(*) FROM semantic_facts WHERE user_id = ? AND status = 'active'"
    if conn is not None:
        return int(conn.execute(sql, (user_id,)).fetchone()[0])
    with connection() as own:
        return int(own.execute(sql, (user_id,)).fetchone()[0])


def insert_fact(
    conn: sqlite3.Connection,
    *,
    fact_id: str,
    user_id: str,
    fact: str,
    category: str,
    evidence_quote: str,
    source_session_id: str,
    confidence: float,
) -> None:
    ts = now_iso()
    conn.execute(
        "INSERT INTO semantic_facts (id, user_id, fact, category, evidence_quote, source_session_id,"
        " confidence, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
        (fact_id, user_id, fact, category, evidence_quote, source_session_id, confidence, ts, ts),
    )


def touch_fact(conn: sqlite3.Connection, user_id: str, fact_id: str) -> int:
    cur = conn.execute(
        "UPDATE semantic_facts SET updated_at = ? WHERE id = ? AND user_id = ? AND status = 'active'",
        (now_iso(), fact_id, user_id),
    )
    return cur.rowcount


def supersede_fact(conn: sqlite3.Connection, user_id: str, old_id: str, new_id: str) -> int:
    cur = conn.execute(
        "UPDATE semantic_facts SET status = 'superseded', superseded_by = ?, updated_at = ?"
        " WHERE id = ? AND user_id = ? AND status = 'active'",
        (new_id, now_iso(), old_id, user_id),
    )
    return cur.rowcount


# ── Episodes ─────────────────────────────────────────────────────────────────

def episode_for_session(user_id: str, session_id: str) -> dict | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM episodes WHERE user_id = ? AND session_id = ?", (user_id, session_id)
        ).fetchone()
    return _episode(row) if row else None


def episodes_by_id(user_id: str, episode_ids: list[str]) -> dict[str, dict]:
    if not episode_ids:
        return {}
    marks = ",".join("?" * len(episode_ids))
    with connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM episodes WHERE user_id = ? AND id IN ({marks})",
            [user_id, *episode_ids],
        ).fetchall()
    return {r["id"]: _episode(r) for r in rows}


def recent_episodes(user_id: str, limit: int, exclude_session_id: str | None = None) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM episodes WHERE user_id = ? AND session_id IS NOT ?"
            " ORDER BY updated_at DESC LIMIT ?",
            (user_id, exclude_session_id, limit),
        ).fetchall()
    return [_episode(r) for r in rows]


def list_episodes(user_id: str) -> list[dict]:
    return recent_episodes(user_id, limit=-1)


def write_episode(
    conn: sqlite3.Connection,
    *,
    episode_id: str,
    user_id: str,
    session_id: str,
    previous: dict | None,
    summary: str,
    topics: list[str],
    papers: list[str],
    added_turns: int,
    started_at: str,
    vector_id: str,
) -> tuple[str, int]:
    """Insert or update the session's episode; returns (episode_id, rowcount).

    The update is conditional on the vector_id the summary was built from, so
    if another run rewrote the episode meanwhile the rowcount is 0 and the
    caller rolls back instead of overwriting a newer summary with a stale one.
    """
    ts = now_iso()
    if previous is None:
        try:
            conn.execute(
                "INSERT INTO episodes (id, user_id, session_id, summary, topics, papers, turn_count,"
                " started_at, updated_at, vector_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (episode_id, user_id, session_id, summary, json.dumps(topics), json.dumps(papers),
                 added_turns, started_at, ts, vector_id),
            )
        except sqlite3.IntegrityError:
            # Another run created this session's episode first.
            return episode_id, 0
        return episode_id, 1
    cur = conn.execute(
        "UPDATE episodes SET summary = ?, topics = ?, papers = ?, turn_count = turn_count + ?,"
        " updated_at = ?, vector_id = ? WHERE id = ? AND user_id = ? AND vector_id IS ?",
        (summary, json.dumps(topics), json.dumps(papers), added_turns, ts, vector_id,
         previous["id"], user_id, previous.get("vector_id")),
    )
    return previous["id"], cur.rowcount


# ── Deletion ─────────────────────────────────────────────────────────────────
# Each returns the Qdrant point ids that indexed the deleted rows, so the
# caller can remove them too.

def delete_fact(user_id: str, fact_id: str) -> bool:
    with transaction() as conn:
        cur = conn.execute(
            "DELETE FROM semantic_facts WHERE id = ? AND user_id = ?", (fact_id, user_id)
        )
        return cur.rowcount > 0


def session_fact_ids(user_id: str, session_id: str) -> list[str]:
    """Ids of the facts learned in a session (read only)."""
    with connection() as conn:
        return [
            r[0] for r in conn.execute(
                "SELECT id FROM semantic_facts WHERE user_id = ? AND source_session_id = ?",
                (user_id, session_id),
            )
        ]


def delete_session_memory(user_id: str, session_id: str) -> dict[str, list[str]]:
    with transaction() as conn:
        fact_ids = [
            r[0] for r in conn.execute(
                "SELECT id FROM semantic_facts WHERE user_id = ? AND source_session_id = ?",
                (user_id, session_id),
            )
        ]
        episode_vectors = [
            r[0] for r in conn.execute(
                "SELECT vector_id FROM episodes WHERE user_id = ? AND session_id = ?",
                (user_id, session_id),
            ) if r[0]
        ]
        conn.execute(
            "DELETE FROM semantic_facts WHERE user_id = ? AND source_session_id = ?",
            (user_id, session_id),
        )
        conn.execute("DELETE FROM episodes WHERE user_id = ? AND session_id = ?", (user_id, session_id))
        conn.execute("DELETE FROM turn_log WHERE user_id = ? AND session_id = ?", (user_id, session_id))
    return {"fact_ids": fact_ids, "episode_vector_ids": episode_vectors}


def delete_user_memory(user_id: str) -> None:
    with transaction() as conn:
        conn.execute("DELETE FROM semantic_facts WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM episodes WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM turn_log WHERE user_id = ?", (user_id,))
