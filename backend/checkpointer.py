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
taken on a standalone connection, not one of the pool's. That lock uses the
two-integer form, pg_advisory_lock(int4, int4), a key space of its own: the
per-chat locks (backend/thread_lock.py) use the single 64-bit form, so the two
can never collide. The lock is polled
with pg_try_advisory_lock, never waited for with pg_advisory_lock: setup()
runs CREATE INDEX CONCURRENTLY, which waits for every open transaction,
including a second worker's blocked pg_advisory_lock call, which in turn waits
for the first worker's lock. Postgres does not detect that cycle; both hang.
"""

import fcntl
import functools
import hashlib
import logging
import math
import os
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.guardrails.output import describe_error

logger = logging.getLogger(__name__)



def env_number(name: str, default: str, *, minimum: float, maximum: float,
               integer: bool = False, above: bool = False) -> float:
    """A numeric setting, refused at startup unless it is a finite number in
    [minimum, maximum] (or (minimum, maximum] with above=True)."""
    raw = os.environ.get(name, "").strip() or default
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value):
        raise RuntimeError(f"{name}={raw!r} must be a finite number")
    if integer and value != int(value):
        raise RuntimeError(f"{name}={raw!r} must be a whole number")
    low_ok = value > minimum if above else value >= minimum
    if not low_ok or value > maximum:
        bound = f"above {minimum:g}" if above else f"at least {minimum:g}"
        raise RuntimeError(f"{name}={raw!r} must be {bound} and at most {maximum:g}")
    return int(value) if integer else value


DB_POOL_MAX = int(env_number("DB_POOL_MAX", "4", minimum=1, maximum=1000, integer=True))
DB_POOL_TIMEOUT_S = env_number("DB_POOL_TIMEOUT_S", "5", minimum=0, maximum=600, above=True)
DB_CONNECT_TIMEOUT_S = env_number("DB_CONNECT_TIMEOUT_S", "5", minimum=0, maximum=600, above=True)


def _int4_pair(namespace: bytes) -> tuple[int, int]:
    digest = hashlib.blake2b(namespace, digest_size=8).digest()
    return (int.from_bytes(digest[:4], "big", signed=True), int.from_bytes(digest[4:], "big", signed=True))


# The two-integer advisory lock key of setup(); see the module docstring.
SETUP_LOCK_KEYS = _int4_pair(b"papeer:checkpoint-setup")
SETUP_LOCK_WAIT_S = 120.0
SETUP_LOCK_POLL_S = 0.2
_sleep, _clock = time.sleep, time.monotonic  # patched in tests


class DatabaseUnavailable(Exception):
    """The database cannot serve this request now (HTTP 503). reason:
    "pool_exhausted", "unreachable", "lock_capacity" (every chat-lock
    connection is in use) or "draining" (shutting down)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class LockLost(Exception):
    """This turn no longer holds its chat's lock (or never did): the write or
    side effect it was about to make is refused."""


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


POOLER_PORTS = {6432, 6543}


def refuse_pooler(url: str) -> None:
    """Session-level advisory locks need one backend per connection; a
    transaction-mode pooler (PgBouncer, Supabase 6543, Neon "-pooler") hands
    each statement to any backend. Refuse URLs that look like one, unless
    DB_ALLOW_POOLER=1 (unsupported for transaction mode; see README)."""
    from psycopg.conninfo import conninfo_to_dict

    allow = os.environ.get("DB_ALLOW_POOLER", "0").strip() or "0"
    if allow not in ("0", "1"):
        raise RuntimeError(f"DB_ALLOW_POOLER={allow!r} must be 0 or 1")
    if allow == "1":
        return
    try:
        info = conninfo_to_dict(url)
    except Exception:
        return  # unparseable: the connection attempt reports it
    host = str(info.get("host", "")).lower()
    try:
        port = int(str(info.get("port", "5432")).split(",")[0])
    except ValueError:
        port = 5432
    if "pooler" in host or "pgbouncer" in host or port in POOLER_PORTS:
        raise RuntimeError(
            f"DATABASE_URL ({describe_target(url)}) looks like a connection pooler; the chat locks need "
            "a direct (session) connection. Use the direct database URL, or set DB_ALLOW_POOLER=1 for a "
            "session-mode pooler (transaction mode is not supported)"
        )


def redact_password(text: str, url: str) -> str:
    from psycopg.conninfo import conninfo_to_dict

    try:
        password = conninfo_to_dict(url).get("password")
    except Exception:
        password = None
    # A very short password would turn every match of it into "***".
    return text.replace(password, "***") if password and len(password) >= 4 else text


def describe_target(url: str) -> str:
    """host:port/dbname, never the password."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(url)
    except Exception:
        return "(unparseable DATABASE_URL)"
    return f"{info.get('host', 'localhost')}:{info.get('port', 5432)}/{info.get('dbname', '')}"


# Shutdown never waits for the saver's lock longer than this.
CLOSE_LOCK_WAIT_S = 5.0


# ── SQLite maintenance lock ──────────────────────────────────────────────────
# The API and `python -m backend.maintenance` are separate processes on one
# SQLite file. A flock on "<checkpoints file>.maint.lock" keeps destructive
# maintenance (prune, vacuum, expiry with --apply) away from a running API:
# the API holds it SHARED from before it opens SQLite until it has closed it;
# maintenance takes it EXCLUSIVE, non-blocking, before opening SQLite, and
# refuses if the API (or another maintenance run) holds it. Paths are made
# canonical (absolute, symlinks resolved) so both sides lock the same file.
# Postgres needs none of this: there the per-chat advisory locks coordinate.

def maintenance_lock_path(db_path: str | os.PathLike) -> Path:
    return Path(os.path.realpath(os.path.abspath(os.fspath(db_path))) + ".maint.lock")


def take_maintenance_lock(db_path: str | os.PathLike, *, exclusive: bool) -> int | None:
    """The lock's file descriptor (closing it releases the lock), or None
    when another process holds it in a conflicting mode. Never blocks."""
    fd = os.open(maintenance_lock_path(db_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _shared_maintenance_lock(db_path: str | os.PathLike, wait_s: float) -> int:
    """The API's shared lock; while maintenance holds it exclusively, retried
    for up to wait_s, then startup fails."""
    deadline = time.monotonic() + wait_s
    while True:
        fd = take_maintenance_lock(db_path, exclusive=False)
        if fd is not None:
            return fd
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"maintenance is running on {os.path.realpath(os.path.abspath(os.fspath(db_path)))}; "
                "start the app again once it has finished"
            )
        time.sleep(0.1)


class Checkpoints:
    """The saver plus what the app needs around it."""

    def __init__(self, saver: Any, kind: str, target: str, *, pool: Any = None, conn: Any = None,
                 maintenance_fd: int | None = None):
        self.saver, self.kind, self.target = saver, kind, target
        self._pool, self._conn = pool, conn
        self._maintenance_fd = maintenance_fd

    def check_ready(self) -> None:
        """Readiness: raise DatabaseUnavailable unless the store answers a
        real query now. SQLite: the file opened read-only (its own short-lived
        connection, never the saver's) and its schema read; Postgres: a pool
        query (check_available)."""
        if self._pool is not None:
            self.check_available()
            return
        if self.kind != "sqlite":
            return
        uri = Path(self.target).resolve().as_uri() + "?mode=ro"  # spaces and the like are escaped
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=2)
            try:
                conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
            finally:
                conn.close()
        except sqlite3.Error as e:
            raise DatabaseUnavailable("unreachable") from e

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

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """A pool connection for a short query (Postgres only)."""
        if self._pool is None:
            raise RuntimeError("no Postgres pool")
        with self._pool.connection() as conn:
            yield conn

    def close(self, timeout: float = CLOSE_LOCK_WAIT_S, deadline: float | None = None) -> bool:
        """Under the saver's own lock, taken with a timeout (never waited for
        without bound), so no checkpoint call is cut off midway; a call that
        starts afterwards fails, and its turn is repaired later. True when the
        lock was taken: no checkpoint call was running at close.

        deadline (a time.monotonic() value, from shutdown): every wait here
        uses the time left until it instead of a fresh timeout."""
        deadline = time.monotonic() + timeout if deadline is None else deadline

        def left() -> float:
            return max(0.0, deadline - time.monotonic())

        lock = getattr(self.saver, "lock", None)
        got = lock.acquire(timeout=left()) if lock is not None else False
        try:
            if self._pool is not None:
                # Connections still checked out are only closed when returned.
                self._pool.close(timeout=left())
            if self._conn is not None and got:  # never close SQLite under a running statement
                self._conn.close()
                self._release_maintenance_lock()
        finally:
            if got:
                lock.release()
        return got

    def _release_maintenance_lock(self) -> None:
        """Only once SQLite is closed; otherwise the process exit frees it."""
        fd, self._maintenance_fd = self._maintenance_fd, None
        if fd is not None:
            os.close(fd)


def make_checkpointer(
    *,
    sqlite_path: str,
    url: str | None = None,
    pool_factory: Callable[..., Any] | None = None,
    connect: Callable[..., Any] | None = None,
) -> Checkpoints:
    url = database_url() if url is None else url.strip()
    if not url:
        # The maintenance lock first: SQLite is never opened while
        # destructive maintenance runs on it.
        fd = _shared_maintenance_lock(sqlite_path, DB_CONNECT_TIMEOUT_S)
        try:
            conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        except BaseException:
            os.close(fd)
            raise
        return Checkpoints(SqliteSaver(conn), "sqlite", str(sqlite_path), conn=conn, maintenance_fd=fd)
    return _postgres(url, pool_factory, connect)


def _postgres(url: str, pool_factory: Callable[..., Any] | None, connect: Callable[..., Any] | None) -> Checkpoints:
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Connection
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    target = describe_target(url)
    refuse_pooler(url)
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
        detail = redact_password(describe_error(e), url)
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
        while not conn.execute("SELECT pg_try_advisory_lock(%s::int4, %s::int4)", SETUP_LOCK_KEYS).fetchone()[0]:
            if _clock() >= deadline:
                raise RuntimeError(f"another process has held the checkpoint setup lock for over {SETUP_LOCK_WAIT_S:g} s")
            _sleep(SETUP_LOCK_POLL_S)
        try:
            saver.setup()
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s::int4, %s::int4)", SETUP_LOCK_KEYS)


# ── Write guard ──────────────────────────────────────────────────────────────

LEASE_KEY = "papeer_lock_lease"


def guard_writes(saver: Any, locks: Any) -> Any:
    """Refuse checkpoint writes from anything but a running chat turn that
    holds its chat's lock. The turn's LockLease (backend/thread_lock.py) rides
    in config["configurable"][LEASE_KEY]; each put/put_writes is registered as
    in flight under the lock's mutex, atomically with the ownership check and
    the shutdown "closed" flag (locks.write_slot).

    This narrows the stale-writer window; it is not fencing. The lock can be
    lost between the check and the write, and a write already admitted may
    complete. Every legitimate write in this app (graph.stream and recovery's
    update_state, both inside a chat turn) carries a lease; any other path
    fails loudly with LockLost."""

    def lease_of(config: dict) -> Any:
        configurable = config.get("configurable") or {}
        lease = configurable.get(LEASE_KEY)
        if lease is None:
            raise LockLost("checkpoint write outside a chat turn")
        if configurable.get("thread_id") != lease.session_id:
            raise LockLost("checkpoint write for another chat than the turn's")
        return lease

    def guarded(method: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(method)  # keeps the signature: LangGraph inspects put_writes for task_path
        def call(config, *args, **kwargs):
            lease = lease_of(config)
            if lease.work is not None:
                lease.work.check_write()
            with locks.write_slot(lease.session_id, lease.token):
                return method(config, *args, **kwargs)

        return call

    saver.put = guarded(saver.put)
    saver.put_writes = guarded(saver.put_writes)
    return saver
