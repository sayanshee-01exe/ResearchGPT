"""PostgresThreadLock over a fake psycopg (no Postgres): capacity, error
mapping, exactly-once clean-up, the heartbeat's failure modes, draining,
poolers, connection settings and the process-wide singleton."""

import logging
import threading
import time

import anyio
import psycopg
import pytest

from backend import thread_lock
from backend.checkpointer import DatabaseUnavailable, LockLost, refuse_pooler
from backend.thread_lock import (
    PostgresThreadLock,
    ThreadLocks,
    holding,
    key_parts,
    lock_connect_kwargs,
    lock_key,
    make_thread_lock,
    thread_locks,
)

URL = "postgresql://papeer:s3cret-pw@db.internal:5432/papeer"


class Cursor:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return (self.value,)


class FakeServer:
    """Session advisory locks, as Postgres keeps them: per connection, freed
    when it closes."""

    def __init__(self):
        self.mutex = threading.Lock()
        self.locks: dict[int, "FakeConn"] = {}
        self.conns: list["FakeConn"] = []
        self.sql: list[str] = []
        self.connect_error: Exception | None = None
        self.connect_gate: threading.Event | None = None
        self.connect_entered = threading.Event()
        self.next_pid = 100
        self.pid_changes = False

    def connect(self, url, **kwargs):
        self.connect_entered.set()
        if self.connect_gate is not None:
            assert self.connect_gate.wait(10)
        if self.connect_error is not None:
            raise self.connect_error
        with self.mutex:
            self.next_pid += 1
            conn = FakeConn(self, self.next_pid, kwargs)
            self.conns.append(conn)
        return conn

    def unlocks(self) -> int:
        return sum(1 for s in self.sql if "pg_advisory_unlock" in s)


class FakeConn:
    def __init__(self, server, pid, kwargs):
        self.server, self.pid, self.kwargs = server, pid, kwargs
        self.closed = False
        self.broken = False
        self.hang: threading.Event | None = None  # the heartbeat query waits for it
        self.heartbeat_errors: list[Exception] = []
        self.heartbeats = 0

    def execute(self, sql, params=None):
        server = self.server
        server.sql.append(sql)
        if self.closed:
            raise psycopg.OperationalError("the connection is closed")
        if "pg_try_advisory_lock" in sql:
            with server.mutex:
                holder = server.locks.get(params[0])
                if holder is None or holder.closed:
                    server.locks[params[0]] = self
                    return Cursor(True)
                return Cursor(holder is self)
        if "pg_advisory_unlock" in sql:
            with server.mutex:
                if server.locks.get(params[0]) is self:
                    del server.locks[params[0]]
                    return Cursor(True)
            return Cursor(False)
        if "pid = pg_backend_pid()" in sql:  # the heartbeat
            self.heartbeats += 1
            if self.hang is not None:
                self.hang.wait(30)
            if self.heartbeat_errors:
                raise self.heartbeat_errors.pop(0)
            with server.mutex:
                return Cursor(any(c is self for k, c in server.locks.items() if key_parts(k) == tuple(params)))
        if "FROM pg_locks" in sql:  # is_busy
            with server.mutex:
                return Cursor(any(key_parts(k) == tuple(params) and not c.closed for k, c in server.locks.items()))
        if "pg_backend_pid()" in sql:
            if server.pid_changes:
                server.next_pid += 1
                return Cursor(server.next_pid)
            return Cursor(self.pid)
        return Cursor(None)

    def close(self):
        self.closed = True
        with self.server.mutex:
            for key in [k for k, c in self.server.locks.items() if c is self]:
                del self.server.locks[key]


class QueryPool:
    """The API's pool: is_busy runs on it."""

    def __init__(self, server):
        self.server = server
        self.used = 0

    def __call__(self):
        from contextlib import contextmanager

        @contextmanager
        def connection():
            self.used += 1
            conn = self.server.connect(URL)
            try:
                yield conn
            finally:
                conn.close()

        return connection()


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def make_lock(server):
    made = []

    def make(**kwargs):
        kwargs.setdefault("heartbeat_s", 0.05)
        kwargs.setdefault("ttl_s", 30)
        kwargs.setdefault("max_connections", 4)
        lock = PostgresThreadLock(URL, connect=server.connect, **kwargs)
        made.append(lock)
        return lock

    yield make
    for lock in made:
        lock.reset()


def running(lock, sid):
    token = lock.acquire(sid)
    execution = lock.execution(sid, token)
    assert lock.begin(execution)
    return token, execution


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def permits(lock) -> int:
    return lock._permits._value


# ── capacity and errors ──────────────────────────────────────────────────────

def test_one_dedicated_connection_per_holder_and_the_second_gets_none(make_lock, server):
    a, b = make_lock(), make_lock()  # two workers
    token = a.acquire("chat")
    assert token and b.acquire("chat") is None
    assert len([c for c in server.conns if not c.closed]) == 1  # B closed its connection at once
    assert permits(b) == b.max_connections
    assert a.release("chat", token)
    assert all(c.closed for c in server.conns) and permits(a) == a.max_connections
    assert b.acquire("chat")


def test_capacity_is_non_blocking_and_recovers(make_lock):
    lock = make_lock(max_connections=2)
    one, two = lock.acquire("a"), lock.acquire("b")
    started = time.monotonic()
    with pytest.raises(DatabaseUnavailable) as info:
        lock.acquire("c")
    assert info.value.reason == "lock_capacity" and time.monotonic() - started < 0.5
    lock.release("a", one)
    assert lock.acquire("c")


def test_an_unreachable_database_is_unavailable_and_returns_the_permit(make_lock, server):
    lock = make_lock(max_connections=1)
    server.connect_error = psycopg.OperationalError("connection refused")
    for _ in range(3):
        with pytest.raises(DatabaseUnavailable) as info:
            lock.acquire("a")
        assert info.value.reason == "unreachable"
    assert permits(lock) == 1
    server.connect_error = None
    assert lock.acquire("a")


def test_a_failure_between_lock_and_registration_unlocks_closes_and_returns_the_permit(make_lock, server, monkeypatch):
    lock = make_lock(max_connections=1)

    def boom(*args, **kwargs):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(thread_lock, "_PgHolder", boom)
    with pytest.raises(RuntimeError, match="registration failed"):
        lock.acquire("a")
    assert server.locks == {} and all(c.closed for c in server.conns)
    assert permits(lock) == 1 and lock._holders == {} and lock.acquisitions_in_progress() == 0
    monkeypatch.undo()
    assert lock.acquire("a")


def test_a_failure_starting_the_heartbeat_cleans_up_once(make_lock, server, monkeypatch):
    lock = make_lock(max_connections=1)
    monkeypatch.setattr(lock, "_start_heartbeat", lambda holder: (_ for _ in ()).throw(RuntimeError("no threads")))
    with pytest.raises(RuntimeError, match="no threads"):
        lock.acquire("a")
    assert server.locks == {} and permits(lock) == 1 and lock._holders == {}


def test_acquisition_completing_after_draining_began_is_released_at_once(make_lock, server):
    lock = make_lock()
    server.connect_gate = threading.Event()
    box = {}

    def acquire():
        try:
            box["token"] = lock.acquire("a")
        except Exception as e:
            box["error"] = e

    worker = threading.Thread(target=acquire)
    worker.start()
    assert server.connect_entered.wait(5)
    assert lock.acquisitions_in_progress() == 1
    lock.drain()
    server.connect_gate.set()
    worker.join(5)
    assert isinstance(box.get("error"), DatabaseUnavailable) and box["error"].reason == "draining"
    assert server.locks == {} and lock._holders == {} and permits(lock) == lock.max_connections
    assert lock.acquisitions_in_progress() == 0


def test_release_with_a_wrong_or_stale_token_is_a_no_op(make_lock, server):
    lock = make_lock()
    token = lock.acquire("a")
    assert lock.release("a", "not-the-token")
    assert lock.release("b", token)
    assert len(server.locks) == 1 and lock.is_busy("a")
    lock.release("a", token)
    new = lock.acquire("a")
    assert lock.release("a", token)  # the old token, late
    assert len(server.locks) == 1 and lock.holds("a", new)


def given_back_once(lock, server, execution):
    """What clean-up owes, whichever path ran it. (That Postgres frees an
    advisory lock with its session is the fake server's assumption too.)"""
    assert permits(lock) == lock.max_connections  # a BoundedSemaphore: twice would raise
    assert lock._holders == {} and server.locks == {}
    assert all(c.closed for c in server.conns) and execution.done.is_set()
    return True


@pytest.mark.parametrize("winner", ["release", "shutdown", "shutdown, long before"])
def test_release_and_shutdown_clean_up_once_in_either_order(make_lock, server, monkeypatch, winner):
    """The winner is held inside its clean-up until the other one waits for it."""
    lock = make_lock(max_connections=1)
    token, execution = running(lock, "a")
    lock.end(execution)
    holder, results = lock._holders["a"], []
    inside, go_on = threading.Event(), threading.Event()
    real_close = holder.conn.close

    def slow_close():
        inside.set()
        assert go_on.wait(10)
        real_close()

    holder.conn.close = slow_close
    paths = {"release": lambda: results.append(lock.release("a", token)), "shutdown": lambda: results.append(lock.close())}
    first, second = ("release", "shutdown") if winner == "release" else ("shutdown", "release")
    leading, following = threading.Thread(target=paths[first]), threading.Thread(target=paths[second])
    leading.start()
    assert inside.wait(5)
    if winner == "shutdown, long before":
        go_on.set()
        leading.join(10)
    following.start()
    if not go_on.is_set():
        following.join(0.2)
        assert following.is_alive() and results == [] and permits(lock) == 0  # nothing given back yet
        go_on.set()
    for thread in (leading, following):
        thread.join(10)
    assert results == [True, True] and given_back_once(lock, server, execution)
    # Only a normal release asks for the unlock; a shutdown closes the session.
    assert server.unlocks() == (1 if winner == "release" else 0)
    assert lock.release("a", token) and lock.close() and given_back_once(lock, server, execution)


def test_two_cleanup_paths_at_once_release_exactly_once(make_lock, server):
    """Unforced: the scheduler picks the order, and what is owed is the same."""
    lock = make_lock(max_connections=1)
    token, execution = running(lock, "a")
    lock.end(execution)  # done: release and close may both proceed
    barrier = threading.Barrier(3)
    results = []

    def release():
        barrier.wait()
        results.append(lock.release("a", token))

    def close():
        barrier.wait()
        results.append(lock.close())

    threads = [threading.Thread(target=release), threading.Thread(target=release), threading.Thread(target=close)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert results == [True] * 3 and given_back_once(lock, server, execution)
    assert server.unlocks() <= 1  # none if the shutdown came first


# ── heartbeat ────────────────────────────────────────────────────────────────

def test_a_lost_lock_is_flagged_by_the_heartbeat(make_lock, server, caplog):
    lock = make_lock()
    token, _ = running(lock, "a")
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        with server.mutex:
            server.locks.clear()  # e.g. the server restarted the session's lock table
        wait_for(lambda: not lock.renew("a", token))
    assert not lock.write_allowed("a", token)
    assert "thread lock on a lost (not held by its connection any more)" in caplog.text


def test_a_broken_connection_is_flagged_at_once(make_lock, server):
    lock = make_lock()
    token, _ = running(lock, "a")
    conn = server.conns[-1]
    conn.broken = True
    conn.heartbeat_errors = [psycopg.OperationalError("server closed the connection unexpectedly")]
    wait_for(lambda: not lock.write_allowed("a", token))
    time.sleep(0.2)
    assert conn.heartbeats == 1  # no retry: broken is final


def test_another_error_is_retried_once_before_flagging(make_lock, server):
    lock = make_lock()
    token, _ = running(lock, "a")
    conn = server.conns[-1]
    conn.heartbeat_errors = [psycopg.errors.QueryCanceled("statement timeout")]
    time.sleep(1.4)  # the retry after 1 s succeeds
    assert lock.write_allowed("a", token)
    conn.heartbeat_errors = [psycopg.errors.QueryCanceled("statement timeout")] * 2
    wait_for(lambda: not lock.write_allowed("a", token), timeout=5)


def test_a_hung_heartbeat_makes_renew_false_and_a_late_success_never_revives_it(make_lock, server):
    lock = make_lock(heartbeat_s=0.05)
    token, _ = running(lock, "a")
    conn = server.conns[-1]
    conn.hang = threading.Event()  # the query hangs: no successful heartbeat any more
    wait_for(lambda: not lock.renew("a", token), timeout=5)  # stale after 4 intervals
    conn.hang.set()  # the hung query returns, and later ones succeed
    conn.hang = None
    time.sleep(0.3)
    assert not lock.renew("a", token) and not lock.write_allowed("a", token)
    with pytest.raises(LockLost):
        with lock.write_slot("a", token):
            pass


def test_heartbeat_and_release_at_once(make_lock, server):
    lock = make_lock(heartbeat_s=0.05, max_connections=1)
    token, execution = running(lock, "a")
    conn = server.conns[-1]
    conn.hang = threading.Event()
    wait_for(lambda: conn.heartbeats >= 1)  # a heartbeat is inside its query
    lock.end(execution)
    box = {}
    releaser = threading.Thread(target=lambda: box.setdefault("ok", lock.release("a", token)))
    releaser.start()
    time.sleep(0.1)
    assert releaser.is_alive()  # waits for the heartbeat (bounded)
    conn.hang.set()
    releaser.join(5)
    assert box["ok"] and conn.closed and permits(lock) == 1


def test_a_heartbeat_that_does_not_stop_keeps_the_entry_and_the_permit(make_lock, server, caplog):
    lock = make_lock(heartbeat_s=0.05, max_connections=1)
    lock.join_wait_s = 0.2
    token, execution = running(lock, "a")
    conn = server.conns[-1]
    conn.hang = threading.Event()
    wait_for(lambda: conn.heartbeats >= 1)
    lock.end(execution)
    with caplog.at_level(logging.ERROR, logger="backend.thread_lock"):
        assert lock.release("a", token) is False
    assert "its heartbeat did not stop; release will be retried" in caplog.text
    assert permits(lock) == 0 and "a" in lock._holders and not conn.closed
    assert lock.acquire("a") is None  # releasing: never acquired twice by this process
    conn.hang.set()
    wait_for(lambda: lock.release("a", token))  # the retry completes it
    assert conn.closed and permits(lock) == 1 and lock._holders == {}


# ── is_busy, settings, poolers ───────────────────────────────────────────────

def test_is_busy_reads_pg_locks_on_the_query_connection_and_never_takes_the_lock(make_lock, server):
    pool = QueryPool(server)
    a = make_lock()
    b = PostgresThreadLock(URL, connect=server.connect, query_connection=pool, heartbeat_s=0.05, ttl_s=30)
    try:
        assert not b.is_busy("a")
        assert not any("pg_try_advisory_lock" in s for s in server.sql)
        token = a.acquire("a")
        assert b.is_busy("a") and pool.used == 2
        a.release("a", token)
        assert not b.is_busy("a")
    finally:
        b.reset()


def test_is_busy_maps_database_errors(make_lock, server):
    lock = make_lock()
    server.connect_error = psycopg.OperationalError("down")
    with pytest.raises(DatabaseUnavailable):
        lock.is_busy("a")


def test_keys_are_namespaced_64_bit_and_split_as_pg_locks_shows_them():
    key = lock_key("2c1f6a8e-0000-4000-8000-000000000000")
    assert -(2 ** 63) <= key < 2 ** 63 and key == lock_key("2c1f6a8e-0000-4000-8000-000000000000")
    classid, objid = key_parts(key)
    assert ((classid << 32) | objid) == key & 0xFFFFFFFFFFFFFFFF
    assert lock_key("a") != lock_key("b")


def test_lock_connections_keep_the_urls_options_and_add_keepalives_and_timeouts():
    url = "postgresql://u:p@127.0.0.1:5432/papeer_test?options=-c%20search_path%3Dpgtest_x"
    kwargs = lock_connect_kwargs(url, heartbeat_s=5, connect_timeout_s=5)
    options = kwargs["options"]
    assert options.startswith("-c search_path=pgtest_x ")
    for setting in ("tcp_keepalives_idle=30", "tcp_keepalives_interval=10", "tcp_keepalives_count=3",
                    "statement_timeout=5000", "idle_session_timeout=0", "idle_in_transaction_session_timeout=0"):
        assert f"-c {setting}" in options
    assert kwargs["keepalives"] == 1 and kwargs["autocommit"] is True and kwargs["connect_timeout"] == 5
    import sys

    assert ("tcp_user_timeout" in kwargs) == sys.platform.startswith("linux")


@pytest.mark.parametrize("url", [
    "postgresql://u:p@db.internal:6543/papeer",
    "postgresql://u:p@db.internal:6432/papeer",
    "postgresql://u:p@ep-cool-123-pooler.eu.aws.neon.tech:5432/papeer",
    "postgresql://u:p@pgbouncer.internal:5432/papeer",
])
def test_known_poolers_are_refused_unless_allowed(monkeypatch, url):
    with pytest.raises(RuntimeError, match="looks like a connection pooler"):
        refuse_pooler(url)
    monkeypatch.setenv("DB_ALLOW_POOLER", "1")
    refuse_pooler(url)
    monkeypatch.setenv("DB_ALLOW_POOLER", "yes")
    with pytest.raises(RuntimeError, match="DB_ALLOW_POOLER"):
        refuse_pooler(url)


def test_a_direct_url_is_not_refused():
    refuse_pooler(URL)


def test_a_backend_that_changes_between_statements_stops_startup(server):
    server.pid_changes = True
    with pytest.raises(RuntimeError) as info:
        make_thread_lock(URL, connect=server.connect)
    message = str(info.value)
    assert "backend changed between statements" in message and "s3cret-pw" not in message
    assert "db.internal:5432/papeer" in message


def test_heartbeat_must_be_shorter_than_the_ttl(server):
    with pytest.raises(RuntimeError, match="THREAD_LOCK_TTL_S"):
        PostgresThreadLock(URL, connect=server.connect, heartbeat_s=10, ttl_s=5)


def test_holding_releases_on_exception(make_lock, server):
    lock = make_lock()
    with pytest.raises(RuntimeError):
        with holding(lock, "a"):
            raise RuntimeError("boom")
    assert server.locks == {}
    wait_for(lambda: lock._holders == {})


# ── the process-wide lock ────────────────────────────────────────────────────

def test_every_module_shares_one_configured_lock():
    from backend import api, maintenance

    assert api.thread_locks is maintenance.thread_locks is thread_lock.thread_locks
    assert thread_lock.thread_locks.configured


def test_an_unconfigured_lock_refuses_to_be_used():
    locks = ThreadLocks()
    with pytest.raises(RuntimeError, match="thread lock not configured"):
        locks.acquire("a")


def test_configure_picks_in_process_without_a_database_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    locks = ThreadLocks()
    impl = locks.configure()
    try:
        assert impl.kind == "inprocess" and locks.configure() is impl
    finally:
        impl.close()


def test_configure_picks_postgres_with_a_database_url(monkeypatch, server):
    monkeypatch.setenv("DATABASE_URL", URL)
    locks = ThreadLocks()
    impl = locks.configure(connect=server.connect)
    try:
        assert isinstance(impl, PostgresThreadLock) and impl.kind == "postgres"
        assert locks.configure(connect=server.connect) is impl
        monkeypatch.setenv("DATABASE_URL", "")
        with pytest.raises(RuntimeError, match="already configured as postgres"):
            locks.configure()
    finally:
        impl.reset()


def test_an_unusable_postgres_lock_raises_and_never_falls_back(monkeypatch, server):
    monkeypatch.setenv("DATABASE_URL", URL)
    server.connect_error = psycopg.OperationalError("connection to db.internal failed: password s3cret-pw rejected")
    locks = ThreadLocks()
    with pytest.raises(RuntimeError) as info:
        locks.configure(connect=server.connect)
    assert "Postgres thread lock at db.internal:5432/papeer cannot be used" in str(info.value)
    assert "s3cret-pw" not in str(info.value)
    assert not locks.configured  # no in-process lock was put in its place


def test_a_pooler_url_stops_configure(monkeypatch, server):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.internal:6543/papeer")
    with pytest.raises(RuntimeError, match="looks like a connection pooler"):
        ThreadLocks().configure(connect=server.connect)


def test_repeated_start_and_close_leaves_no_threads(make_lock):
    before = threading.active_count()
    for _ in range(10):
        lock = make_lock()
        lock.start_monitor()
        token, execution = running(lock, "a")
        lock.end(execution)
        assert lock.close()
    time.sleep(0.2)
    assert threading.active_count() <= before


# ── C2c: close is atomic with acquisitions in flight; one shutdown deadline ──

def test_close_waits_for_an_acquisition_in_flight_which_is_then_refused(make_lock, server):
    lock = make_lock()
    server.connect_gate = threading.Event()
    box = {}

    def acquire():
        try:
            box["token"] = lock.acquire("a")
        except Exception as e:
            box["error"] = e

    worker = threading.Thread(target=acquire)
    worker.start()
    assert server.connect_entered.wait(5)
    closer = threading.Thread(target=lambda: box.setdefault("closed", lock.close(deadline=time.monotonic() + 5)))
    closer.start()
    time.sleep(0.2)
    assert closer.is_alive()  # close waits for the acquisition to finish tracking, it does not skip it
    server.connect_gate.set()
    worker.join(5)
    closer.join(5)
    assert isinstance(box.get("error"), DatabaseUnavailable) and box["error"].reason == "draining"
    assert box["closed"] is True
    assert server.locks == {} and all(c.closed for c in server.conns)
    assert lock._holders == {} and permits(lock) == lock.max_connections


def test_an_acquire_after_close_never_opens_a_connection(make_lock, server):
    lock = make_lock()
    assert lock.close(deadline=time.monotonic() + 1)
    with pytest.raises(DatabaseUnavailable) as info:
        lock.acquire("a")
    assert info.value.reason == "draining"
    assert server.conns == [] and permits(lock) == lock.max_connections


def test_close_with_a_stuck_holder_returns_by_its_deadline_and_closes_the_rest(make_lock, server, caplog):
    lock = make_lock()
    lock.join_wait_s = 10  # a fresh per-step timeout would take ≥ 10 s
    executions = {}
    for sid in ["a", "b", "c", "d"]:
        token, execution = running(lock, sid)
        lock.end(execution)  # done, not yet released
        executions[sid] = (token, execution)
    stuck = lock._holders["b"]
    unstick = threading.Event()
    entered = threading.Event()

    def hold_connection():  # a thread stuck while using b's connection
        with stuck.conn_mutex:
            entered.set()
            unstick.wait(30)

    blocker = threading.Thread(target=hold_connection)
    blocker.start()
    assert entered.wait(5)
    try:
        started = time.monotonic()
        with caplog.at_level(logging.ERROR, logger="backend.thread_lock"):
            closed = lock.close(deadline=started + 0.5)
        elapsed = time.monotonic() - started
        assert closed is False and elapsed < 0.5 + 2  # bounded by the one deadline (generous tolerance)
        assert "b: its connection is busy" in caplog.text
        assert not stuck.conn.closed and "b" in lock._holders  # kept, never forced
        assert all(lock._holders.get(s) is None for s in ["a", "c", "d"])
        assert sum(1 for c in server.conns if c.closed) == 3
    finally:
        unstick.set()
        blocker.join(5)


def test_api_shutdown_with_held_locks_and_a_blocked_clean_up_ends_by_its_deadline(server, monkeypatch, caplog):
    from backend import api

    lock = PostgresThreadLock(URL, connect=server.connect, heartbeat_s=0.05, ttl_s=30, max_connections=8)
    lock.join_wait_s = 10
    previous = thread_locks.install(lock)
    monkeypatch.setattr(api, "CLOSE_LOCK_WAIT_S", 1.0)
    monkeypatch.setattr(api, "checkpoints", type("C", (), {"close": staticmethod(lambda deadline=None: True)})())
    for sid in ["a", "b", "c", "d"]:  # four chats whose turns ended but were not yet released
        token, execution = running(lock, sid)
        lock.end(execution)
    stuck = lock._holders["c"]
    stuck.cleanup_mutex.acquire()  # another clean-up of c is wedged
    try:
        started = time.monotonic()
        with caplog.at_level(logging.ERROR):
            anyio.run(api.shutdown, 0.2, 0.2)
        elapsed = time.monotonic() - started
        assert elapsed < 0.2 + 0.2 + 1.0 + 2  # grace + cancel + close wait, plus a generous tolerance
        assert "another clean-up is still running" in caplog.text
        assert "its chat locks stay held until the process exits" in caplog.text
        assert set(lock._holders) == {"c"}  # the three others closed, c kept
    finally:
        stuck.cleanup_mutex.release()
        lock.reset()
        thread_locks.install(previous)
