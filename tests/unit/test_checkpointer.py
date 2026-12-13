"""backend/checkpointer.py: SQLite unless DATABASE_URL is set. Hermetic: the
Postgres pool and connections are fakes; no Postgres is reached."""

import sqlite3
from contextlib import contextmanager

import psycopg
import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import PoolTimeout

from backend import checkpointer
from backend.checkpointer import DatabaseUnavailable, make_checkpointer

URL = "postgresql://papeer:s3cret-pw@db.internal:5432/papeer"


class FakePool:
    instances: list["FakePool"] = []

    def __init__(self, conninfo, **kwargs):
        self.conninfo, self.kwargs = conninfo, kwargs
        self.open_error = None
        self.connection_error = None
        self.connections = 0
        self.closed = False
        FakePool.instances.append(self)

    def open(self, wait=False, timeout=30.0):
        self.opened = (wait, timeout)
        if self.open_error:
            raise self.open_error

    @contextmanager
    def connection(self):
        self.connections += 1
        if self.connection_error:
            raise self.connection_error

        class Conn:
            def execute(self, sql, *args):
                return None

        yield Conn()

    def close(self):
        self.closed = True


class FakeConnection:
    """A standalone connection (not from the pool); records what it runs.
    busy: how many lock attempts fail first (another worker holds it)."""

    busy = 0

    def __init__(self, events, url, kwargs):
        self.events, self.url, self.kwargs = events, url, kwargs

    def execute(self, sql, params=None):
        got = True
        if "pg_try_advisory_lock" in sql:
            got = FakeConnection.busy == 0
            FakeConnection.busy = max(0, FakeConnection.busy - 1)
            self.events.append(("lock", tuple(params)) if got else ("busy", tuple(params)))
        elif "pg_advisory_lock" in sql:  # a blocking wait: never used (it deadlocks with setup)
            self.events.append(("blocking-lock", tuple(params)))
        elif "pg_advisory_unlock" in sql:
            self.events.append(("unlock", tuple(params)))
        return type("Cursor", (), {"fetchone": staticmethod(lambda: (got,))})()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.events.append(("close", None))


@pytest.fixture
def fakes(monkeypatch):
    FakePool.instances = []
    FakeConnection.busy = 0
    monkeypatch.setattr(checkpointer, "_sleep", lambda s: None)
    events = []
    monkeypatch.setattr(PostgresSaver, "setup", lambda self: events.append(("setup", None)))

    def connect(url, **kwargs):
        return FakeConnection(events, url, kwargs)

    def make(url=URL, **kw):
        return make_checkpointer(sqlite_path="unused.db", url=url, pool_factory=FakePool, connect=connect, **kw)

    return make, events


def test_sqlite_without_database_url(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "   ")
    store = make_checkpointer(sqlite_path=str(tmp_path / "cp.db"))
    assert store.kind == "sqlite" and isinstance(store.saver, SqliteSaver)
    store.check_available()  # a no-op
    monkeypatch.delenv("DATABASE_URL")
    assert make_checkpointer(sqlite_path=str(tmp_path / "cp.db")).kind == "sqlite"


def test_database_url_selects_postgres_with_the_saver_settings(fakes, monkeypatch):
    make, events = fakes
    monkeypatch.setenv("DATABASE_URL", URL)
    monkeypatch.setattr(checkpointer, "DB_POOL_MAX", 7)
    store = make_checkpointer(sqlite_path="unused.db", pool_factory=FakePool, connect=lambda url, **kw: FakeConnection(events, url, kw))

    assert store.kind == "postgres" and isinstance(store.saver, PostgresSaver)
    pool = FakePool.instances[-1]
    assert store.saver.conn is pool and pool.conninfo == URL
    assert pool.kwargs["max_size"] == 7 and pool.kwargs["min_size"] == 1 and pool.kwargs["open"] is False
    assert pool.kwargs["timeout"] == checkpointer.DB_POOL_TIMEOUT_S
    settings = pool.kwargs["kwargs"]
    assert settings["autocommit"] is True and settings["prepare_threshold"] == 0
    assert settings["row_factory"] is dict_row
    assert pool.opened == (True, checkpointer.DB_CONNECT_TIMEOUT_S)
    assert store.target == "db.internal:5432/papeer"


def test_setup_runs_under_an_advisory_lock_on_its_own_connection(fakes):
    make, events = fakes
    make()
    key = checkpointer.SETUP_LOCK_KEYS
    assert events == [("lock", key), ("setup", None), ("unlock", key), ("close", None)]
    assert FakePool.instances[-1].connections == 0  # the lock never used a pool connection


def test_setup_polls_the_lock_while_another_worker_holds_it(fakes):
    make, events = fakes
    FakeConnection.busy = 2
    make()
    key = checkpointer.SETUP_LOCK_KEYS
    assert events == [("busy", key), ("busy", key), ("lock", key), ("setup", None), ("unlock", key), ("close", None)]


def test_setup_gives_up_when_the_lock_is_never_free(fakes, monkeypatch):
    make, events = fakes
    FakeConnection.busy = 10**9
    ticks = iter(range(0, 10**6, 30))
    monkeypatch.setattr(checkpointer, "_clock", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="held the checkpoint setup lock for over 120 s"):
        make()
    assert ("setup", None) not in events and FakePool.instances[-1].closed


def test_a_failing_setup_still_unlocks_and_stops_startup(fakes, monkeypatch):
    make, events = fakes
    monkeypatch.setattr(PostgresSaver, "setup", lambda self: (_ for _ in ()).throw(RuntimeError("migration 7 failed")))
    with pytest.raises(RuntimeError, match="migration 7 failed"):
        make()
    assert [e[0] for e in events] == ["lock", "unlock", "close"]
    assert FakePool.instances[-1].closed


def test_a_pool_smaller_than_two_is_refused(fakes, monkeypatch):
    make, _ = fakes
    monkeypatch.setattr(checkpointer, "DB_POOL_MAX", 1)
    with pytest.raises(RuntimeError, match="DB_POOL_MAX is 1; it must be at least 2"):
        make()
    assert FakePool.instances == []


@pytest.mark.parametrize("error", [
    PoolTimeout("pool initialization incomplete after 5.0 sec"),
    psycopg.OperationalError('password authentication failed for user "papeer" (password s3cret-pw)'),
])
def test_an_unreachable_database_stops_startup_without_the_password(fakes, monkeypatch, error):
    make, _ = fakes
    monkeypatch.setattr(FakePool, "open", lambda self, wait=False, timeout=30.0: (_ for _ in ()).throw(error))
    with pytest.raises(RuntimeError) as info:
        make()
    message = str(info.value)
    assert message.startswith("DATABASE_URL is set but Postgres at db.internal:5432/papeer cannot be used")
    assert "s3cret-pw" not in message and info.value.__cause__ is None
    assert FakePool.instances[-1].closed


@pytest.mark.parametrize("error, reason", [
    (PoolTimeout("couldn't get a connection after 5.00 sec"), "pool_exhausted"),
    (psycopg.OperationalError("server closed the connection unexpectedly"), "unreachable"),
])
def test_check_available_maps_database_errors(fakes, error, reason):
    make, _ = fakes
    store = make()
    store.check_available()  # healthy
    FakePool.instances[-1].connection_error = error
    with pytest.raises(DatabaseUnavailable) as info:
        store.check_available()
    assert info.value.reason == reason


def test_check_available_lets_other_errors_through(fakes):
    make, _ = fakes
    store = make()
    FakePool.instances[-1].connection_error = ValueError("a bug")
    with pytest.raises(ValueError):
        store.check_available()


def test_close_closes_sqlite_so_later_writes_fail(tmp_path):
    store = make_checkpointer(sqlite_path=str(tmp_path / "cp.db"), url="")
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        store.saver.conn.execute("SELECT 1")


def test_the_default_suite_cannot_open_a_postgres_connection():
    from backend import api

    with pytest.raises(RuntimeError, match="must not open a Postgres connection"):
        psycopg.connect("postgresql://127.0.0.1:1/x_test")
    with pytest.raises(RuntimeError, match="must not open a Postgres connection"):
        psycopg.Connection.connect("postgresql://127.0.0.1:1/x_test")
    assert api.checkpoints.kind == "sqlite"


@pytest.mark.parametrize("url, ok", [
    ("postgresql://papeer:pw@127.0.0.1:54329/papeer_test", True),
    ("postgresql://papeer:pw@localhost/papeer_test", True),
    ("host=/tmp dbname=papeer_test user=papeer", True),
    ("postgresql://papeer:pw@127.0.0.1:54329/papeer", False),  # not a _test database
    ("postgresql://papeer:pw@db.railway.internal:5432/papeer_test", False),  # not local
    ("postgresql://papeer:pw@10.0.0.5/papeer_test", False),
])
def test_test_database_url_must_be_local_and_named_test(url, ok):
    from conftest import approved_test_database

    if ok:
        assert approved_test_database(url) == url
    else:
        with pytest.raises(ValueError):
            approved_test_database(url)
