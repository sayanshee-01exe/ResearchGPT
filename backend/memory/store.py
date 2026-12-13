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

# The schema before M1 (schema version 0). Every database starts from it, new
# or old, and `_migrate` brings it up to SCHEMA_VERSION, so a fresh database
# and an upgraded one always end up identical. Kept verbatim: tests build
# synthetic legacy databases from it.
LEGACY_SCHEMA_V1 = """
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

# Schema version 1 (M1a). Additive only: ALTER TABLE ... ADD COLUMN, so rows
# written before it keep working and nothing is rebuilt. `status` keeps its
# CHECK ('active', 'superseded'); changing that would need a table rebuild.
SCHEMA_VERSION = 1
_V1_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "semantic_facts": [
        # Slots of the assertion, checked against the evidence before a fact
        # is stored. NULL on legacy rows.
        ("attribute", "TEXT"),
        ("value", "TEXT"),
        ("polarity", "TEXT"),  # positive | negative
        ("temporal", "TEXT"),  # past | current | unspecified
        ("scope", "TEXT"),
        # When the user said it (request arrival), "turn:<turn_log.id>", and
        # the prompt versions that extracted and validated it.
        ("statement_at", "TEXT"),
        ("source_message_id", "TEXT"),
        ("prompt_versions", "TEXT"),
        # Rows from before validation existed become legacy_unverified;
        # every insert names its status explicitly.
        ("verification_status", "TEXT NOT NULL DEFAULT 'legacy_unverified'"),
    ],
    "turn_log": [
        ("attempts", "INTEGER NOT NULL DEFAULT 0"),
        ("next_attempt_at", "TEXT"),
        ("failure_hash", "TEXT"),
        ("abandoned_at", "TEXT"),
        ("message_at", "TEXT"),
    ],
}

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
                conn.executescript(LEGACY_SCHEMA_V1)
                _migrate(conn)
                _initialized.add(key)
    # WAL is persistent, so after the conversion this is a cheap no-op.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring the schema up to SCHEMA_VERSION, safely against other processes.

    user_version is the fast path. Otherwise the columns are re-read under
    BEGIN IMMEDIATE (the write lock), so two processes migrating at once
    cannot both add a column: the second waits, then finds it there. SQLite
    DDL is transactional, so any failure rolls back every column added so
    far and leaves user_version unchanged.
    """
    if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            for table, columns in _V1_COLUMNS.items():
                existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                for name, ddl in columns:
                    if name in existing:
                        continue
                    try:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
                    except sqlite3.OperationalError as e:
                        if "duplicate column name" not in str(e):
                            raise
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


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
    user_id: str,
    session_id: str,
    user_message: str,
    assistant_answer: str,
    route: str | None,
    message_at: str | None = None,
) -> int:
    """`message_at`: when the message arrived (a fact's statement time);
    NULL when unknown, and consolidation then falls back to created_at."""
    with connection() as conn:
        cur = conn.execute(
            "INSERT INTO turn_log (user_id, session_id, user_message, assistant_answer, route, created_at,"
            " message_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, session_id, user_message, assistant_answer, route, now_iso(), message_at),
        )
        return int(cur.lastrowid)


# Unconsolidated, not given up on, and due: a turn whose last attempt failed
# waits until next_attempt_at.
_DUE = (
    "user_id = ? AND consolidated = 0 AND abandoned_at IS NULL"
    " AND (next_attempt_at IS NULL OR next_attempt_at <= ?)"
)


def pending_stats(user_id: str, now: str | None = None) -> tuple[int, str | None]:
    """(due turn count, created_at of the oldest one)."""
    with connection() as conn:
        row = conn.execute(
            f"SELECT COUNT(*), MIN(created_at) FROM turn_log WHERE {_DUE}", (user_id, now or now_iso())
        ).fetchone()
    return int(row[0]), row[1]


def pending_turns(user_id: str, now: str | None = None) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM turn_log WHERE {_DUE} ORDER BY id", (user_id, now or now_iso())
        ).fetchall()
    return [dict(r) for r in rows]


def schedule_retry(
    user_id: str, turn_id: int, *, attempts: int, next_attempt_at: str, failure_hash: str | None
) -> int:
    """Record a failed attempt on a still-pending turn."""
    with transaction() as conn:
        return conn.execute(
            "UPDATE turn_log SET attempts = ?, next_attempt_at = ?, failure_hash = ?"
            " WHERE id = ? AND user_id = ? AND consolidated = 0",
            (attempts, next_attempt_at, failure_hash, turn_id, user_id),
        ).rowcount


def abandon_turn(user_id: str, turn_id: int, *, attempts: int, failure_hash: str | None) -> int:
    """Give up on a pending turn: nothing is learned from it until
    reset_abandoned_turns (python -m backend.maintenance --retry-abandoned-memory)."""
    with transaction() as conn:
        return conn.execute(
            "UPDATE turn_log SET attempts = ?, failure_hash = ?, abandoned_at = ?"
            " WHERE id = ? AND user_id = ? AND consolidated = 0",
            (attempts, failure_hash, now_iso(), turn_id, user_id),
        ).rowcount


def reset_abandoned_turns() -> int:
    """Make every abandoned turn (all users) pending again, with a fresh
    retry budget. Returns how many."""
    with transaction() as conn:
        return conn.execute(
            "UPDATE turn_log SET abandoned_at = NULL, attempts = 0, next_attempt_at = NULL,"
            " failure_hash = NULL WHERE abandoned_at IS NOT NULL AND consolidated = 0"
        ).rowcount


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
    verification_status: str,
    attribute: str | None = None,
    value: str | None = None,
    polarity: str | None = None,
    temporal: str | None = None,
    scope: str | None = None,
    statement_at: str | None = None,
    source_message_id: str | None = None,
    prompt_versions: str | None = None,
) -> None:
    """`verification_status` has no default on purpose: every insert says
    whether its fact went through validation."""
    ts = now_iso()
    conn.execute(
        "INSERT INTO semantic_facts (id, user_id, fact, category, evidence_quote, source_session_id,"
        " confidence, status, created_at, updated_at, attribute, value, polarity, temporal, scope,"
        " statement_at, source_message_id, prompt_versions, verification_status)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (fact_id, user_id, fact, category, evidence_quote, source_session_id, confidence, ts, ts,
         attribute, value, polarity, temporal, scope, statement_at, source_message_id, prompt_versions,
         verification_status),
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
