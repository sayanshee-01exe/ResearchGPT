"""One request at a time per chat thread.

Two requests on the same thread would interleave writes to its checkpoint,
so every endpoint that runs the graph on a thread, or deletes it, holds that
thread's lock. A busy thread answers 409 at once; nothing queues.

Two implementations behind one interface, chosen once at startup by
thread_locks.configure() (after the environment is loaded):
- InProcessThreadLock (no DATABASE_URL): this process only.
- PostgresThreadLock (DATABASE_URL): a session-level advisory lock held on a
  dedicated connection per holder, so every worker and the maintenance
  command see the same holders.

Ownership is per token. A holder's work is an Execution (created → running →
done); a lock is released only once its execution is done, and only the
token's own execution may write (write_allowed / write_slot, used by the
checkpoint write guard in backend/checkpointer.py). Loss is latched: once a
token has lost its lock it never owns it again.

Without fencing tokens in the checkpoint writes themselves, none of this is
strict prevention of a stale writer: a turn whose lock connection drops can
still finish a write it had already started. See README.
"""

import hashlib
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from backend.checkpointer import (
    DB_CONNECT_TIMEOUT_S,
    DatabaseUnavailable,
    LockLost,
    as_unavailable,
    database_url,
    describe_target,
    env_number,
    redact_password,
    refuse_pooler,
)
from backend.deadlines import Work
from backend.guardrails.output import describe_error

logger = logging.getLogger(__name__)

# A holder with no activity (renew) this long gets a WARNING, repeated every
# TTL. In-process, a holder whose execution never started (or is done) may
# then be taken over; a running one never is.
THREAD_LOCK_TTL_S = env_number("THREAD_LOCK_TTL_S", "300", minimum=0, maximum=86400, above=True)
# Postgres: dedicated lock connections per process (a non-blocking limit:
# full means 503), the heartbeat interval, and how long a finished stream
# waits for its execution to stop before handing the release to a thread.
DB_LOCK_CONNECTIONS_MAX = int(env_number("DB_LOCK_CONNECTIONS_MAX", "16", minimum=1, maximum=1000, integer=True))
DB_LOCK_HEARTBEAT_S = env_number("DB_LOCK_HEARTBEAT_S", "5", minimum=0, maximum=300, above=True)
DB_LOCK_RELEASE_WAIT_S = env_number("DB_LOCK_RELEASE_WAIT_S", "10", minimum=0, maximum=3600, above=True)

IDLE_CHECK_S = 30.0
STALE_BEATS = 4  # no good heartbeat for this many intervals: the lock counts as lost
HEARTBEAT_RETRY_S = 1.0
RELEASE_RETRY_S = 1.0  # then doubling, up to:
RELEASE_RETRY_MAX_S = 30.0

BUSY_BODY = {"code": "thread_busy", "message": "This chat is still answering. Please wait a moment."}

CREATED, RUNNING, FINISHING, DONE = "created", "running", "finishing", "done"


class ThreadBusy(Exception):
    """The thread's lock is held by another request (HTTP 409)."""


class Execution:
    """The work done under one holder's lock. Its state changes only through
    the lock (under the lock's mutex), so a takeover and a start cannot race.
    DONE means its graph operations have finished and no guarded write is in
    flight; `done` is set then."""

    def __init__(self, session_id: str, token: str):
        self.session_id = session_id
        self._token = token
        self.state = CREATED
        self.in_flight = 0
        self.done = threading.Event()

    def __repr__(self) -> str:
        return f"Execution({self.session_id!r}, {self.state})"


class LockLease:
    """The turn's claim to its chat's lock, carried to the checkpoint write
    guard in the graph config. Deliberately not a str/int: LangGraph copies
    primitive `configurable` values into stored checkpoint metadata, and
    LangChain into tracing metadata. It never prints its token, copies as
    itself, and refuses to be pickled, so persisting it fails loudly."""

    __slots__ = ("session_id", "token", "work")

    def __init__(self, session_id: str, token: str, work: Work | None = None):
        self.session_id = session_id
        self.token = token
        self.work = work  # the turn's deadline: an answer that is over writes nothing more

    def __repr__(self) -> str:
        return "LockLease(<redacted>)"

    __str__ = __repr__

    def __copy__(self) -> "LockLease":
        return self

    def __deepcopy__(self, memo: dict) -> "LockLease":
        return self

    def __reduce__(self):
        raise TypeError("a chat lock lease cannot be pickled or stored")


class ThreadLock(Protocol):
    kind: str

    def acquire(self, session_id: str) -> str | None:
        """A token, or None when the thread is busy. Postgres may raise
        DatabaseUnavailable (lock_capacity, unreachable, draining)."""

    def execution(self, session_id: str, token: str) -> Execution | None: ...

    def begin(self, execution: Execution) -> bool:
        """created → running, only while its token owns the lock."""

    def end(self, execution: Execution) -> None:
        """Its work has stopped: done once no guarded write is in flight."""

    def abandon_if_unstarted(self, execution: Execution) -> bool: ...

    def renew(self, session_id: str, token: str) -> bool:
        """Activity: False unless token owns the lock and its execution runs."""

    def write_allowed(self, session_id: str, token: str) -> bool:
        """The same rule as renew, without recording activity."""

    def holds(self, session_id: str, token: str) -> bool:
        """Token owns the lock, whatever its execution's state."""

    def write_slot(self, session_id: str, token: str): ...

    def release(self, session_id: str, token: str) -> bool:
        """Free the lock; a no-op (True) unless token holds it. Only an
        execution that is done, or never started (it is abandoned then), can
        be released; a running or finishing one is refused. False: refused or
        the clean-up is incomplete; retry later."""

    def is_busy(self, session_id: str) -> bool: ...


class _Holder:
    def __init__(self, session_id: str, token: str, now: float):
        self.session_id = session_id
        self.token = token
        self.execution = Execution(session_id, token)
        self.lost = False
        self.releasing = False
        self.last_activity = now
        self.last_ok = now
        self.warned_at: float | None = None
        self.release_refused = False


def _remaining(deadline: float) -> float:
    """Seconds left until a time.monotonic() deadline (never negative)."""
    return max(0.0, deadline - time.monotonic())


class _BaseLock:
    kind = ""

    def __init__(self, *, ttl_s: float, clock: Callable[[], float]):
        self.ttl_s = ttl_s
        self.clock = clock
        self._mutex = threading.RLock()
        self._acquired = threading.Condition(self._mutex)  # notified when _acquiring falls
        self._holders: dict[str, Any] = {}
        self._draining = False  # no new acquisitions
        self._shut = False  # lock connections closed: nobody owns anything
        self._writes_closed = False  # the write guard's "closed" flag
        self._acquiring = 0
        self._in_flight = 0
        self._monitor: threading.Thread | None = None
        self._monitor_stop = threading.Event()

    # ── ownership (callers hold the mutex) ──

    def _fresh(self, holder: Any) -> bool:
        return True

    def _owner(self, session_id: str, token: str) -> Any:
        holder = self._holders.get(session_id)
        if holder is None or holder.token != token or holder.releasing or holder.lost or self._shut:
            return None
        if not self._fresh(holder):
            self._mark_lost(holder, "no successful heartbeat for too long")
            return None
        return holder

    def _mark_lost(self, holder: Any, why: str) -> None:
        if not holder.lost:
            holder.lost = True
            logger.warning("thread lock on %s lost (%s); its turn stops at its next step", holder.session_id, why)

    @staticmethod
    def _finish(execution: Execution) -> None:
        execution.state = DONE
        execution.done.set()

    def _release_allowed(self, holder: Any) -> bool:
        """Under the mutex. A created execution is abandoned here (it can
        never begin afterwards; no write was ever admitted for it); a running
        or finishing one is never released: only its finisher does that, once
        it is done."""
        execution = holder.execution
        if execution.state == CREATED:
            self._finish(execution)
            return True
        if execution.state == DONE:
            return True
        if not holder.release_refused:
            holder.release_refused = True
            logger.warning("release of the lock on %s refused: its turn is still %s", holder.session_id, execution.state)
        return False

    def _begin_close(self, deadline: float, force: bool = False) -> list[Any] | None:
        """Close's decision, atomic with draining, acquisition tracking and
        the execution check: one mutex hold sets draining, waits (bounded) for
        acquisitions in flight to finish tracking, checks that nothing runs,
        and sets _shut, after which no holder can begin or write. None: unsafe
        to close (an acquisition or execution is still active)."""
        with self._mutex:
            self._draining = True
            while self._acquiring > 0 and not force:
                left = _remaining(deadline)
                if left <= 0:
                    break
                self._acquired.wait(min(left, 0.05))
            active = [h.session_id for h in self._holders.values()
                      if h.execution.state in (RUNNING, FINISHING) or h.execution.in_flight]
            if not force and (self._acquiring > 0 or active):
                logger.error(
                    "chat locks not closed: %d acquisition(s) in progress, turn(s) still running on %s; "
                    "their locks stay held until the process exits",
                    self._acquiring, ", ".join(active) or "none",
                )
                return None
            self._shut = True
            holders = list(self._holders.values())
            for holder in holders:
                holder.releasing = True
            return holders

    # ── the protocol ──

    def execution(self, session_id: str, token: str) -> Execution | None:
        with self._mutex:
            holder = self._holders.get(session_id)
            return holder.execution if holder is not None and holder.token == token else None

    def begin(self, execution: Execution) -> bool:
        with self._mutex:
            if execution.state != CREATED:
                return False
            holder = self._owner(execution.session_id, execution._token)
            if holder is None or holder.execution is not execution:
                self._finish(execution)
                return False
            execution.state = RUNNING
            return True

    def end(self, execution: Execution) -> None:
        with self._mutex:
            if execution.state in (CREATED, RUNNING):
                if execution.in_flight:
                    execution.state = FINISHING
                else:
                    self._finish(execution)

    def abandon_if_unstarted(self, execution: Execution) -> bool:
        with self._mutex:
            if execution.state == CREATED:
                self._finish(execution)
                return True
            return False

    def renew(self, session_id: str, token: str) -> bool:
        with self._mutex:
            holder = self._owner(session_id, token)
            if holder is None:
                return False
            holder.last_activity = self.clock()
            return holder.execution.state == RUNNING

    def write_allowed(self, session_id: str, token: str) -> bool:
        with self._mutex:
            holder = self._owner(session_id, token)
            return holder is not None and holder.execution.state == RUNNING

    def holds(self, session_id: str, token: str) -> bool:
        with self._mutex:
            return self._owner(session_id, token) is not None

    @contextmanager
    def write_slot(self, session_id: str, token: str) -> Iterator[None]:
        """One guarded write: refused unless allowed, registered as in flight
        atomically with that check and with the shutdown "closed" flag."""
        with self._mutex:
            if self._writes_closed:
                raise LockLost("the checkpoint store is closing")
            holder = self._owner(session_id, token)
            if holder is None or holder.execution.state != RUNNING:
                raise LockLost(f"the turn on chat {session_id} no longer holds its lock")
            execution = holder.execution
            execution.in_flight += 1
            self._in_flight += 1
        try:
            yield
        finally:
            with self._mutex:
                execution.in_flight -= 1
                self._in_flight -= 1
                if execution.in_flight == 0 and execution.state == FINISHING:
                    self._finish(execution)

    # ── shutdown and monitoring ──

    def drain(self) -> None:
        """Refuse new acquisitions (shutdown step a)."""
        with self._mutex:
            self._draining = True

    def close_writes(self) -> None:
        """The write guard's closed flag (shutdown step d, first)."""
        with self._mutex:
            self._writes_closed = True

    def writes_in_flight(self) -> int:
        with self._mutex:
            return self._in_flight

    def acquisitions_in_progress(self) -> int:
        with self._mutex:
            return self._acquiring

    def executions(self) -> list[Execution]:
        with self._mutex:
            return [h.execution for h in self._holders.values()]

    def check_idle(self, now: float | None = None) -> None:
        """WARN about holders silent for the TTL, once per TTL. Never releases."""
        now = self.clock() if now is None else now
        with self._mutex:
            for holder in self._holders.values():
                if holder.releasing:
                    continue
                idle = now - holder.last_activity
                if idle >= self.ttl_s and (holder.warned_at is None or now - holder.warned_at >= self.ttl_s):
                    holder.warned_at = now
                    logger.warning(
                        "thread lock on %s has had no activity for %.0f s; it is kept while its turn may still run",
                        holder.session_id, idle,
                    )

    def start_monitor(self) -> None:
        if self._monitor is not None:
            return
        self._monitor_stop.clear()

        def run() -> None:
            while not self._monitor_stop.wait(IDLE_CHECK_S):
                try:
                    self.check_idle()
                except Exception:
                    logger.exception("thread lock idle check failed")

        self._monitor = threading.Thread(target=run, name="thread-lock-idle-monitor", daemon=True)
        self._monitor.start()

    def stop_threads(self, timeout: float = 5.0, deadline: float | None = None) -> None:
        deadline = time.monotonic() + timeout if deadline is None else deadline
        self._monitor_stop.set()
        if self._monitor is not None:
            self._monitor.join(_remaining(deadline))
            self._monitor = None


class InProcessThreadLock(_BaseLock):
    """This process only. A holder silent for the TTL whose execution never
    started (or is done) is taken over; a running one never is: a WARNING
    only, so a stale turn can never write under a new holder."""

    kind = "inprocess"

    def __init__(self, ttl_s: float | None = None, clock: Callable[[], float] = time.monotonic):
        super().__init__(ttl_s=THREAD_LOCK_TTL_S if ttl_s is None else ttl_s, clock=clock)

    def _expired(self, holder: _Holder, now: float) -> bool:
        return holder.last_activity + self.ttl_s <= now

    def acquire(self, session_id: str) -> str | None:
        with self._mutex:
            if self._draining:
                raise DatabaseUnavailable("draining")
            now = self.clock()
            holder = self._holders.get(session_id)
            if holder is not None:
                if not self._expired(holder, now):
                    return None
                idle = now - holder.last_activity
                if holder.execution.state in (RUNNING, FINISHING):
                    if holder.warned_at is None or now - holder.warned_at >= self.ttl_s:
                        holder.warned_at = now
                        logger.warning(
                            "thread lock on %s idle for %.0f s but its turn is still running; not taken over",
                            session_id, idle,
                        )
                    return None
                holder.lost = True
                self.abandon_if_unstarted(holder.execution)
                logger.warning("stale thread lock on %s taken over after %.0f s idle", session_id, idle)
            token = uuid.uuid4().hex
            self._holders[session_id] = _Holder(session_id, token, now)
            return token

    def release(self, session_id: str, token: str) -> bool:
        with self._mutex:
            holder = self._holders.get(session_id)
            if holder is None or holder.token != token:
                return True
            if not self._release_allowed(holder):
                return False
            holder.releasing = True
            del self._holders[session_id]
        return True

    def is_busy(self, session_id: str) -> bool:
        with self._mutex:
            holder = self._holders.get(session_id)
            if holder is None:
                return False
            takeable = self._expired(holder, self.clock()) and holder.execution.state in (CREATED, DONE)
            return not takeable

    def close(self, deadline: float | None = None) -> bool:
        """False (nothing closed) while an execution is still active."""
        deadline = time.monotonic() + 5.0 if deadline is None else deadline
        if self._begin_close(deadline) is None:
            return False
        self.stop_threads(deadline=deadline)
        return True

    def reset(self) -> None:
        """Tests only."""
        self._begin_close(time.monotonic(), force=True)
        self.stop_threads()
        with self._mutex:
            self._holders.clear()
            self._draining = self._shut = self._writes_closed = False
            self._acquiring = self._in_flight = 0


# ── Postgres ─────────────────────────────────────────────────────────────────

_NAMESPACE = b"papeer:thread-lock:"
_HELD_SQL = """
SELECT EXISTS (
  SELECT 1 FROM pg_locks
  WHERE locktype = 'advisory' AND pid = pg_backend_pid()
    AND database = (SELECT oid FROM pg_database WHERE datname = current_database())
    AND classid = (%s)::bigint::oid AND objid = (%s)::bigint::oid AND objsubid = 1
    AND mode = 'ExclusiveLock' AND granted
)"""
_BUSY_SQL = """
SELECT EXISTS (
  SELECT 1 FROM pg_locks
  WHERE locktype = 'advisory'
    AND database = (SELECT oid FROM pg_database WHERE datname = current_database())
    AND classid = (%s)::bigint::oid AND objid = (%s)::bigint::oid AND objsubid = 1 AND granted
)"""


def lock_key(session_id: str) -> int:
    """A signed 64-bit key, namespaced so it cannot meet another feature's
    keys (Python's hash() is salted per process: never usable here). Two
    chats share a key with probability about n²/2⁶⁵ for n live turns; a
    collision only makes one of them answer 409."""
    digest = hashlib.blake2b(_NAMESPACE + session_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def key_parts(key: int) -> tuple[int, int]:
    """(classid, objid) as pg_locks shows a pg_advisory_lock(bigint) key."""
    return (key >> 32) & 0xFFFFFFFF, key & 0xFFFFFFFF


def _scalar(row: Any) -> Any:
    return next(iter(row.values())) if isinstance(row, dict) else row[0]


def lock_connect_kwargs(url: str, *, heartbeat_s: float, connect_timeout_s: float) -> dict:
    """Connection settings of a lock connection. The URL's own `options`
    (a search_path, say) are kept: ours are appended, never replace them."""
    from psycopg.conninfo import conninfo_to_dict

    existing = str(conninfo_to_dict(url).get("options", "") or "")
    statement_ms = max(100, round(heartbeat_s * 1000))
    ours = (
        "-c tcp_keepalives_idle=30 -c tcp_keepalives_interval=10 -c tcp_keepalives_count=3 "
        f"-c statement_timeout={statement_ms} -c idle_session_timeout=0 "
        "-c idle_in_transaction_session_timeout=0"
    )
    kwargs: dict[str, Any] = {
        "autocommit": True,
        "connect_timeout": max(1, round(connect_timeout_s)),
        "keepalives": 1,
        "keepalives_idle": 10,
        "keepalives_interval": 5,
        "keepalives_count": 3,
        "options": f"{existing} {ours}".strip(),
    }
    if sys.platform.startswith("linux"):  # libpq honours it on Linux only
        kwargs["tcp_user_timeout"] = 30000
    return kwargs


class _Permit:
    """One capacity permit, released exactly once."""

    def __init__(self, semaphore: threading.BoundedSemaphore):
        self._semaphore = semaphore
        self._lock = threading.Lock()
        self.released = False

    def release(self) -> None:
        with self._lock:
            if not self.released:
                self.released = True
                self._semaphore.release()


class _PgHolder(_Holder):
    def __init__(self, session_id: str, token: str, now: float, conn: Any, permit: _Permit, key: int):
        super().__init__(session_id, token, now)
        self.conn = conn
        self.permit = permit
        self.key = key
        self.parts = key_parts(key)
        self.conn_mutex = threading.Lock()  # heartbeat vs release on the connection
        self.cleanup_mutex = threading.Lock()
        self.stop = threading.Event()
        self.heartbeat: threading.Thread | None = None


def _close_quietly(conn: Any) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _connection_dead(conn: Any) -> bool:
    return bool(getattr(conn, "closed", False) or getattr(conn, "broken", False))


class PostgresThreadLock(_BaseLock):
    """pg_try_advisory_lock(bigint) on one dedicated connection per holder,
    opened at acquire and closed at release (never pooled). Connection-bound:
    the lock lasts exactly as long as that session, is never taken over, and
    is freed by Postgres if the session dies."""

    kind = "postgres"

    def __init__(
        self,
        url: str,
        *,
        query_connection: Callable[[], Any] | None = None,
        max_connections: int | None = None,
        heartbeat_s: float | None = None,
        ttl_s: float | None = None,
        connect_timeout_s: float | None = None,
        connect: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(ttl_s=THREAD_LOCK_TTL_S if ttl_s is None else ttl_s, clock=clock)
        self.url = url
        self.heartbeat_s = DB_LOCK_HEARTBEAT_S if heartbeat_s is None else heartbeat_s
        self.max_connections = DB_LOCK_CONNECTIONS_MAX if max_connections is None else max_connections
        self.connect_timeout_s = DB_CONNECT_TIMEOUT_S if connect_timeout_s is None else connect_timeout_s
        if self.ttl_s <= self.heartbeat_s:
            raise RuntimeError(
                f"THREAD_LOCK_TTL_S ({self.ttl_s:g}) must be longer than DB_LOCK_HEARTBEAT_S ({self.heartbeat_s:g})"
            )
        self._permits = threading.BoundedSemaphore(self.max_connections)
        self._connect_fn = connect
        self._query_connection = query_connection
        self.connect_kwargs = lock_connect_kwargs(
            url, heartbeat_s=self.heartbeat_s, connect_timeout_s=self.connect_timeout_s
        )
        # Bounds for release: the heartbeat's query is bounded by
        # statement_timeout, plus one retry.
        self.join_wait_s = 2 * self.heartbeat_s + HEARTBEAT_RETRY_S + 1

    def _connect(self, **kwargs: Any) -> Any:
        if self._connect_fn is not None:
            return self._connect_fn(self.url, **kwargs)
        import psycopg

        return psycopg.connect(self.url, **kwargs)

    def _fresh(self, holder: Any) -> bool:
        return self.clock() - holder.last_ok <= STALE_BEATS * self.heartbeat_s

    # ── acquire / release ──

    def acquire(self, session_id: str) -> str | None:
        with self._mutex:
            if self._draining:
                raise DatabaseUnavailable("draining")
            if session_id in self._holders:  # held here, or still releasing
                return None
            if not self._permits.acquire(blocking=False):
                raise DatabaseUnavailable("lock_capacity")
            self._acquiring += 1
        permit = _Permit(self._permits)
        conn = None
        key = lock_key(session_id)
        try:
            try:
                conn = self._connect(**self.connect_kwargs)
                got = bool(_scalar(conn.execute("SELECT pg_try_advisory_lock(%s::bigint)", (key,)).fetchone()))
            except Exception as e:
                unavailable = as_unavailable(e)
                if unavailable is None:
                    raise
                raise unavailable from e
            if not got:
                _close_quietly(conn)
                permit.release()
                return None
            token = uuid.uuid4().hex
            with self._mutex:
                if self._draining or session_id in self._holders:
                    draining = self._draining
                    holder = None
                else:
                    holder = _PgHolder(session_id, token, self.clock(), conn, permit, key)
                    self._holders[session_id] = holder
            if holder is None:
                self._unlock_and_close(conn, key)
                permit.release()
                if draining:
                    raise DatabaseUnavailable("draining")
                return None
            conn = None  # the holder owns it now
            try:
                self._start_heartbeat(holder)
            except BaseException:
                with self._mutex:
                    holder.releasing = True
                self._cleanup(holder)
                raise
            return token
        except BaseException:
            if conn is not None:
                self._unlock_and_close(conn, key)
            permit.release()
            raise
        finally:
            with self._mutex:
                self._acquiring -= 1
                self._acquired.notify_all()

    @staticmethod
    def _unlock_and_close(conn: Any, key: int) -> None:
        try:
            conn.execute("SELECT pg_advisory_unlock(%s::bigint)", (key,))
        except Exception:
            pass  # closing the session frees it anyway
        _close_quietly(conn)

    def release(self, session_id: str, token: str) -> bool:
        with self._mutex:
            holder = self._holders.get(session_id)
            if holder is None or holder.token != token:
                return True
            if not self._release_allowed(holder):
                return False
            holder.releasing = True
        return self._cleanup(holder)

    def _cleanup(self, holder: _PgHolder, deadline: float | None = None) -> bool:
        """Stop the heartbeat, unlock, close; the permit and the registry entry
        go only once the connection is really closed. False: retry later (the
        entry stays, releasing, so this process never acquires it twice).

        deadline (shutdown): every wait is bounded by the time left until it,
        never a fresh full timeout, and the connection is only closed (closing
        the session frees its lock) without an unlock query."""
        def wait_s(cap: float) -> float:
            return cap if deadline is None else min(cap, _remaining(deadline))

        if not holder.cleanup_mutex.acquire(timeout=wait_s(2 * self.join_wait_s + 1)):
            logger.error("thread lock on %s: another clean-up is still running; release will be retried",
                         holder.session_id)
            return False
        try:
            if holder.permit.released:
                return True
            holder.stop.set()
            beat = holder.heartbeat
            if beat is not None and beat is not threading.current_thread():
                beat.join(wait_s(self.join_wait_s))
                if beat.is_alive():
                    logger.error("thread lock on %s: its heartbeat did not stop; release will be retried",
                                 holder.session_id)
                    return False
            if not holder.conn_mutex.acquire(timeout=wait_s(self.join_wait_s)):
                logger.error("thread lock on %s: its connection is busy; release will be retried", holder.session_id)
                return False
            try:
                if deadline is None:
                    self._unlock_and_close(holder.conn, holder.key)
                else:
                    _close_quietly(holder.conn)
            finally:
                holder.conn_mutex.release()
            if not getattr(holder.conn, "closed", True):
                logger.error("thread lock on %s: its connection did not close; release will be retried",
                             holder.session_id)
                return False
            holder.permit.release()
            with self._mutex:
                if self._holders.get(holder.session_id) is holder:
                    del self._holders[holder.session_id]
            return True
        finally:
            holder.cleanup_mutex.release()

    # ── heartbeat ──

    def _start_heartbeat(self, holder: _PgHolder) -> None:
        thread = threading.Thread(target=self._beat, args=(holder,), name="thread-lock-heartbeat", daemon=True)
        holder.heartbeat = thread
        thread.start()

    def _beat(self, holder: _PgHolder) -> None:
        while not holder.stop.wait(self.heartbeat_s):
            if holder.lost:
                return
            outcome = self._check(holder)
            if outcome == "held":
                with self._mutex:
                    if not holder.lost:  # latched: a late success never revives it
                        holder.last_ok = self.clock()
            elif outcome in ("gone", "broken", "failed"):
                with self._mutex:
                    self._mark_lost(holder, {"gone": "not held by its connection any more",
                                             "broken": "its connection broke",
                                             "failed": "its heartbeat query failed twice"}[outcome])
                return
            elif outcome == "stop":
                return
            # "skip": release has the connection; try again next interval

    def _check(self, holder: _PgHolder) -> str:
        if not holder.conn_mutex.acquire(timeout=self.heartbeat_s):
            return "skip"
        try:
            for attempt in (1, 2):
                if holder.stop.is_set():
                    return "stop"
                try:
                    row = holder.conn.execute(_HELD_SQL, holder.parts).fetchone()
                    return "held" if _scalar(row) else "gone"
                except Exception as e:
                    if _connection_dead(holder.conn):
                        return "broken"
                    if attempt == 2:
                        logger.debug("heartbeat of %s failed: %s", holder.session_id, describe_error(e))
                        return "failed"
                if holder.stop.wait(HEARTBEAT_RETRY_S):
                    return "stop"
            return "failed"
        finally:
            holder.conn_mutex.release()

    # ── is_busy and checks ──

    @contextmanager
    def _query(self) -> Iterator[Any]:
        if self._query_connection is not None:
            with self._query_connection() as conn:
                yield conn
            return
        conn = self._connect(autocommit=True, connect_timeout=max(1, round(self.connect_timeout_s)))
        try:
            yield conn
        finally:
            _close_quietly(conn)

    def is_busy(self, session_id: str) -> bool:
        """pg_locks, read only: never try-locks (that would take the lock)."""
        with self._mutex:
            if session_id in self._holders:
                return True
        try:
            with self._query() as conn:
                row = conn.execute(_BUSY_SQL, key_parts(lock_key(session_id))).fetchone()
        except Exception as e:
            unavailable = as_unavailable(e)
            if unavailable is None:
                raise
            raise unavailable from e
        return bool(_scalar(row))

    def self_check(self) -> None:
        """At startup: a lock connection opens, and keeps one backend across
        statements (a transaction-mode pooler may not). Not proof: a pooler
        can return the same backend by chance."""
        conn = self._connect(**self.connect_kwargs)
        try:
            pids = {_scalar(conn.execute("SELECT pg_backend_pid()").fetchone()) for _ in range(3)}
        finally:
            _close_quietly(conn)
        if len(pids) != 1:
            raise RuntimeError("the backend changed between statements on one connection; "
                               "a transaction-mode pooler cannot hold session advisory locks")

    # ── shutdown ──

    def stop_threads(self, timeout: float = 5.0, deadline: float | None = None) -> None:
        deadline = time.monotonic() + timeout if deadline is None else deadline
        super().stop_threads(deadline=deadline)
        with self._mutex:
            holders = list(self._holders.values())
        for holder in holders:
            holder.stop.set()
        for holder in holders:
            if holder.heartbeat is not None:
                holder.heartbeat.join(_remaining(deadline))

    def close(self, deadline: float | None = None) -> bool:
        """Close every lock connection (after the checkpoint store; see
        backend/api.py shutdown), all within one deadline. False: closing was
        unsafe (an execution still active: nothing is closed, the process exit
        frees the locks) or some connection could not be closed in time."""
        deadline = time.monotonic() + 5.0 if deadline is None else deadline
        holders = self._begin_close(deadline)
        if holders is None:
            return False
        self.stop_threads(deadline=deadline)
        return all([self._cleanup(holder, deadline) for holder in holders])

    def reset(self) -> None:
        """Tests only: close everything and allow new acquisitions."""
        holders = self._begin_close(time.monotonic(), force=True)
        self.stop_threads()
        for holder in holders or []:
            self._cleanup(holder)
        with self._mutex:
            self._holders.clear()
            self._draining = self._shut = self._writes_closed = False
            self._acquiring = self._in_flight = 0


# ── The process's lock ───────────────────────────────────────────────────────

def make_thread_lock(url: str, *, query_connection: Callable[[], Any] | None = None,
                     connect: Callable[..., Any] | None = None) -> Any:
    """Postgres when url is set, else in-process. A Postgres lock that cannot
    be used stops startup; it never falls back to the in-process lock."""
    if not url:
        return InProcessThreadLock()
    target = describe_target(url)
    refuse_pooler(url)  # its message names no password
    try:
        lock = PostgresThreadLock(url, query_connection=query_connection, connect=connect)
        lock.self_check()
    except Exception as e:
        detail = redact_password(describe_error(e), url)
        raise RuntimeError(f"DATABASE_URL is set but the Postgres thread lock at {target} cannot be used: {detail}") from None
    logger.info("thread locks: Postgres %s (at most %d lock connections)", target, lock.max_connections)
    return lock


class ThreadLocks:
    """The one chat lock of this process. Every module imports this same
    object; configure() must be called once the environment is loaded (the
    API after make_checkpointer; maintenance after load_dotenv), and any use
    before that raises rather than guessing."""

    def __init__(self) -> None:
        self._impl: Any = None
        self._configure_mutex = threading.Lock()

    @property
    def impl(self) -> Any:
        impl = self._impl
        if impl is None:
            raise RuntimeError("thread lock not configured: call thread_locks.configure() after loading the environment")
        return impl

    @property
    def configured(self) -> bool:
        return self._impl is not None

    def configure(self, *, query_connection: Callable[[], Any] | None = None,
                  connect: Callable[..., Any] | None = None) -> Any:
        url = database_url()
        kind = "postgres" if url else "inprocess"
        with self._configure_mutex:
            if self._impl is not None:
                if self._impl.kind != kind:
                    raise RuntimeError(f"thread lock already configured as {self._impl.kind}; "
                                       f"DATABASE_URL now asks for {kind}")
                return self._impl
            impl = make_thread_lock(url, query_connection=query_connection, connect=connect)
            impl.start_monitor()
            self._impl = impl
            return impl

    def install(self, impl: Any) -> Any:
        """Tests: use this lock (the previous one is returned, not closed)."""
        with self._configure_mutex:
            previous, self._impl = self._impl, impl
            return previous

    def __getattr__(self, name: str) -> Any:
        return getattr(self.impl, name)


thread_locks = ThreadLocks()


def release_until_done(lock: Any, session_id: str, token: str) -> None:
    """Release, retrying until the lock's clean-up is complete, however long
    that takes: only the wait between two tries has a limit. Until then its
    holder stays registered, the chat answers 409, never a second turn, and
    with Postgres its connection keeps its permit (so there are never more
    retry threads than permits). A release that never succeeds needs a restart:
    the shutdown closes the connection itself, through the same clean-up, and
    the process exit ends whatever is left (Postgres then frees the lock)."""
    wait = RELEASE_RETRY_S
    while True:
        try:
            if lock.release(session_id, token):
                return
        except Exception as e:
            logger.error("releasing the lock on %s failed: %s; retrying", session_id, describe_error(e))
        time.sleep(wait)
        wait = min(2 * wait, RELEASE_RETRY_MAX_S)


def release_soon(lock: Any, session_id: str, token: str, released: Callable[[], None] = lambda: None) -> None:
    """Release now; if the clean-up is incomplete, finish it in a thread, the
    only one that retries this lock. `released` is called once, when the lock
    really is."""
    def retry() -> None:
        release_until_done(lock, session_id, token)
        released()

    try:
        if lock.release(session_id, token):
            return released()
    except Exception as e:
        logger.error("releasing the lock on %s failed: %s; retrying", session_id, describe_error(e))
    threading.Thread(target=retry, name="thread-lock-release", daemon=True).start()


@contextmanager
def holding(lock: Any, session_id: str, released: Callable[[], None] = lambda: None) -> Iterator[str]:
    """Hold the thread for the block, which counts as its running execution;
    ThreadBusy when another request has it. If the execution cannot start
    (begin refused or raised), everything acquired is given back and LockLost
    is raised: the block never runs. `released` is called once, when the lock
    is not held any more (or was never got), which may be after the block."""
    try:
        token = lock.acquire(session_id)
        if token is None:
            raise ThreadBusy(session_id)
    except BaseException:
        released()
        raise
    execution = lock.execution(session_id, token)

    def give_back() -> None:
        # Never started: done at once, then the lock, its connection, its
        # permit and its registry entry go.
        try:
            if execution is not None:
                lock.end(execution)
        finally:
            release_soon(lock, session_id, token, released)

    try:
        started = execution is not None and lock.begin(execution)
    except Exception as e:
        give_back()
        raise LockLost(f"could not start work on chat {session_id}") from e
    if not started:
        give_back()
        raise LockLost(f"lost the lock on chat {session_id} before its work started")
    try:
        yield token
    finally:
        lock.end(execution)
        release_soon(lock, session_id, token, released)
