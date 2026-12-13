"""Where LangGraph keeps chat checkpoints: a SQLite file by default, Postgres
when DATABASE_URL is set.

Postgres uses the sync PostgresSaver (langgraph-checkpoint-postgres 3.0.5)
over a psycopg ConnectionPool, with the settings the saver needs: autocommit
(setup() runs CREATE INDEX CONCURRENTLY), dict_row (it reads rows by column
name) and prepare_threshold=0. The saver serialises its own calls with a
threading.Lock, so it uses one pool connection at a time; the others serve
check_available() and reconnects.

setup() creates and migrates the tables. Two workers starting together could
race on its migration bookkeeping, so it runs under a Postgres advisory lock
taken on a standalone connection, not one of the pool's. The lock is polled
with pg_try_advisory_lock, never waited for with pg_advisory_lock: setup()
runs CREATE INDEX CONCURRENTLY, which waits for every open transaction,
including a second worker's blocked pg_advisory_lock call, which in turn waits
for the first worker's lock. Postgres does not detect that cycle; both hang.
"""

import hashlib
import logging
import os
import sqlite3
import time
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.guardrails.output import describe_error

logger = logging.getLogger(__name__)

DB_POOL_MAX = int(os.environ.get("DB_POOL_MAX", "4"))
DB_POOL_TIMEOUT_S = float(os.environ.get("DB_POOL_TIMEOUT_S", "5"))
DB_CONNECT_TIMEOUT_S = float(os.environ.get("DB_CONNECT_TIMEOUT_S", "5"))

# A stable 64-bit advisory lock key, apart from the per-chat lock keys.
SETUP_LOCK_KEY = int.from_bytes(hashlib.blake2b(b"papeer:checkpoint-setup", digest_size=8).digest(), "big", signed=True)
SETUP_LOCK_WAIT_S = 120.0
SETUP_LOCK_POLL_S = 0.2
_sleep, _clock = time.sleep, time.monotonic  # patched in tests


class DatabaseUnavailable(Exception):
    """The checkpoint database cannot serve this request now (HTTP 503).
    reason: "pool_exhausted" or "unreachable"."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def as_unavailable(error: BaseException) -> DatabaseUnavailable | None:
    """The DatabaseUnavailable a database error means, or None for any other error."""
    from psycopg import OperationalError
    from psycopg_pool import PoolTimeout

    if isinstance(error, DatabaseUnavailable):
        return error
    if isinstance(error, PoolTimeout):  # a subclass of OperationalError: first
        return DatabaseUnavailable("pool_exhausted")
    if isinstance(error, OperationalError):  # includes a closed pool
        return DatabaseUnavailable("unreachable")
    return None


def database_url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()


def describe_target(url: str) -> str:
    """host:port/dbname, never the password."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(url)
    except Exception:
        return "(unparseable DATABASE_URL)"
    return f"{info.get('host', 'localhost')}:{info.get('port', 5432)}/{info.get('dbname', '')}"


class Checkpoints:
    """The saver plus what the app needs around it."""

    def __init__(self, saver: Any, kind: str, target: str, *, pool: Any = None, conn: Any = None):
        self.saver, self.kind, self.target = saver, kind, target
        self._pool, self._conn = pool, conn

    def check_available(self) -> None:
        """Raise DatabaseUnavailable unless a query can run now. SQLite: always fine."""
        if self._pool is None:
            return
        try:
            with self._pool.connection() as conn:
                conn.execute("SELECT 1")
        except Exception as e:
            unavailable = as_unavailable(e)
            if unavailable is None:
                raise
            raise unavailable from e

    def close(self) -> None:
        """Under the saver's own lock, so no checkpoint call is cut off midway;
        a call that starts afterwards fails, and its turn is repaired later."""
        lock = getattr(self.saver, "lock", None)
        got = lock.acquire(timeout=5) if lock is not None else False
        try:
            if self._pool is not None:
                self._pool.close()
            if self._conn is not None and got:  # never close SQLite under a running statement
                self._conn.close()
        finally:
            if got:
                lock.release()


def make_checkpointer(
    *,
    sqlite_path: str,
    url: str | None = None,
    pool_factory: Callable[..., Any] | None = None,
    connect: Callable[..., Any] | None = None,
) -> Checkpoints:
    url = database_url() if url is None else url.strip()
    if not url:
        conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        return Checkpoints(SqliteSaver(conn), "sqlite", str(sqlite_path), conn=conn)
    return _postgres(url, pool_factory, connect)


def _postgres(url: str, pool_factory: Callable[..., Any] | None, connect: Callable[..., Any] | None) -> Checkpoints:
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Connection
    from psycopg.conninfo import conninfo_to_dict
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    target = describe_target(url)
    if DB_POOL_MAX < 2:
        raise RuntimeError(
            f"DB_POOL_MAX is {DB_POOL_MAX}; it must be at least 2 (the checkpoint saver holds one "
            "connection while availability checks need another)"
        )
    kwargs = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "connect_timeout": max(1, round(DB_CONNECT_TIMEOUT_S)),
    }
    pool = (pool_factory or ConnectionPool)(
        url,
        min_size=1,
        max_size=DB_POOL_MAX,
        timeout=DB_POOL_TIMEOUT_S,
        open=False,
        check=ConnectionPool.check_connection,
        kwargs=kwargs,
        name="papeer-checkpoints",
    )
    try:
        pool.open(wait=True, timeout=DB_CONNECT_TIMEOUT_S)
        saver = PostgresSaver(pool)
        _setup(saver, url, connect or Connection.connect)
    except Exception as e:
        pool.close()
        detail = describe_error(e)
        try:
            password = conninfo_to_dict(url).get("password")
        except Exception:
            password = None
        if password:
            detail = detail.replace(password, "***")
        # `from None`: the original error's traceback could carry the URL.
        raise RuntimeError(f"DATABASE_URL is set but Postgres at {target} cannot be used: {detail}") from None
    logger.info("checkpoints: Postgres %s (pool max %d)", target, DB_POOL_MAX)
    return Checkpoints(saver, "postgres", target, pool=pool)


def _setup(saver: Any, url: str, connect: Callable[..., Any]) -> None:
    """saver.setup() under an advisory lock held on its own connection,
    released on unlock or, at the latest, when that connection closes. The
    lock is polled (see the module docstring for why it is never waited on)."""
    with connect(url, autocommit=True, connect_timeout=max(1, round(DB_CONNECT_TIMEOUT_S))) as conn:
        deadline = _clock() + SETUP_LOCK_WAIT_S
        while not conn.execute("SELECT pg_try_advisory_lock(%s)", (SETUP_LOCK_KEY,)).fetchone()[0]:
            if _clock() >= deadline:
                raise RuntimeError(f"another process has held the checkpoint setup lock for over {SETUP_LOCK_WAIT_S:g} s")
            _sleep(SETUP_LOCK_POLL_S)
        try:
            saver.setup()
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (SETUP_LOCK_KEY,))
