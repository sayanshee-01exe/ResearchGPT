"""The ThreadLock contract, for both implementations. The Postgres ones run
only with -m postgres (TEST_DATABASE_URL, a local *_test database); advisory
locks are database-wide, so every test uses fresh session ids."""

import threading
import uuid
from collections import Counter

import pytest

from backend.checkpointer import DatabaseUnavailable, LockLost
from backend.thread_lock import DONE, InProcessThreadLock, PostgresThreadLock, ThreadBusy, holding


@pytest.fixture(params=["inprocess", pytest.param("postgres", marks=pytest.mark.postgres)])
def make_lock(request):
    made = []
    if request.param == "inprocess":
        shared = InProcessThreadLock(ttl_s=300)

        def make():  # one process: every "instance" is the same lock
            return shared
    else:
        url = request.getfixturevalue("pg_url")

        def make():
            lock = PostgresThreadLock(url, heartbeat_s=0.2, ttl_s=30, max_connections=16)
            made.append(lock)
            return lock

    yield make
    for lock in made:
        lock.reset()


@pytest.fixture
def sid():
    return lambda: f"contract-{uuid.uuid4()}"


def running(lock, session_id):
    token = lock.acquire(session_id)
    assert token
    execution = lock.execution(session_id, token)
    assert lock.begin(execution)
    return token, execution


def test_a_held_thread_is_busy_for_everyone_else(make_lock, sid):
    a, b, s = make_lock(), make_lock(), sid()
    token = a.acquire(s)
    assert token and b.acquire(s) is None and a.acquire(s) is None
    assert a.is_busy(s) and b.is_busy(s)
    assert a.release(s, token)
    assert not b.is_busy(s)
    assert b.acquire(s)


def test_threads_are_independent(make_lock, sid):
    lock, s1, s2 = make_lock(), sid(), sid()
    t1 = lock.acquire(s1)
    assert t1 and lock.acquire(s2)
    lock.release(s1, t1)
    assert not lock.is_busy(s1) and lock.is_busy(s2)


def test_a_wrong_or_stale_token_release_is_a_no_op(make_lock, sid):
    lock, s = make_lock(), sid()
    old = lock.acquire(s)
    lock.release(s, "not-the-token")
    assert lock.is_busy(s)
    lock.release(s, old)
    new = lock.acquire(s)
    lock.release(s, old)  # late, from the earlier holder
    assert lock.is_busy(s) and lock.holds(s, new)
    lock.release(s, new)


def test_a_stale_token_cannot_renew_or_write(make_lock, sid):
    lock, s = make_lock(), sid()
    old, old_execution = running(lock, s)
    lock.end(old_execution)  # only a finished execution is released
    assert lock.release(s, old)
    new, _ = running(lock, s)
    assert not lock.renew(s, old) and not lock.write_allowed(s, old)
    with pytest.raises(LockLost):
        with lock.write_slot(s, old):
            pass
    assert lock.renew(s, new) and lock.write_allowed(s, new)
    lock.release(s, new)


def test_holding_releases_on_exception_and_raises_when_busy(make_lock, sid):
    lock, other, s = make_lock(), make_lock(), sid()
    with pytest.raises(RuntimeError):
        with holding(lock, s):
            assert other.is_busy(s)
            raise RuntimeError("boom")
    import time

    deadline = time.monotonic() + 5
    while lock.is_busy(s) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not other.is_busy(s)
    with holding(lock, s):
        with pytest.raises(ThreadBusy):
            with holding(other, s):
                pass


def test_is_busy_never_takes_the_lock(make_lock, sid):
    a, b, s = make_lock(), make_lock(), sid()
    for _ in range(20):
        assert not b.is_busy(s)
    token = a.acquire(s)  # is_busy left nothing behind
    assert token
    a.release(s, token)


def test_renew_follows_the_execution(make_lock, sid):
    lock, s = make_lock(), sid()
    token = lock.acquire(s)
    execution = lock.execution(s, token)
    assert not lock.renew(s, token)  # created: not running yet
    assert lock.begin(execution) and lock.renew(s, token)
    lock.end(execution)
    assert execution.state == DONE and not lock.renew(s, token)
    lock.release(s, token)
    assert not lock.renew(s, token)


def test_begin_refuses_a_token_that_no_longer_holds_the_lock(make_lock, sid):
    lock, s = make_lock(), sid()
    token = lock.acquire(s)
    execution = lock.execution(s, token)
    lock.release(s, token)
    assert not lock.begin(execution) and execution.done.is_set()


def test_write_allowed_only_for_the_holders_running_token(make_lock, sid):
    lock, s1, s2 = make_lock(), sid(), sid()
    t1, _ = running(lock, s1)
    t2, _ = running(lock, s2)
    assert lock.write_allowed(s1, t1) and lock.write_allowed(s2, t2)
    assert not lock.write_allowed(s1, t2) and not lock.write_allowed(s2, t1)
    lock.release(s1, t1)
    lock.release(s2, t2)


def test_the_registry_is_thread_safe(make_lock, sid, request):
    postgres = "postgres" in request.node.callspec.id
    lock = make_lock()
    sessions = [sid() for _ in range(5)]
    workers, rounds = (8, 5) if postgres else (50, 40)
    active: Counter = Counter()
    guard = threading.Lock()
    errors = []

    def work(n):
        for i in range(rounds):
            s = sessions[(n + i) % len(sessions)]
            try:
                token = lock.acquire(s)
            except DatabaseUnavailable:
                continue
            if token is None:
                continue
            with guard:
                active[s] += 1
                if active[s] > 1:
                    errors.append(s)
            with guard:
                active[s] -= 1
            assert lock.release(s, token)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []
    assert not any(lock.is_busy(s) for s in sessions)


# ── C2c: release only finished or abandoned work; holding gives back on a
# failed start; close is atomic with the execution check ─────────────────────

def free_permits(lock):
    return lock._permits._value if hasattr(lock, "_permits") else None


def wait_until(predicate, timeout=5.0):
    import time

    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_release_refuses_a_running_or_finishing_execution(make_lock, sid):
    lock, s = make_lock(), sid()
    token, execution = running(lock, s)
    assert lock.release(s, token) is False  # running: only its finisher releases it
    assert lock.write_allowed(s, token)  # still held and running
    with lock.write_slot(s, token):
        lock.end(execution)  # its graph is done, but a write is still in flight
        assert execution.state == "finishing"
        assert lock.release(s, token) is False
    assert execution.state == DONE
    assert lock.release(s, token)
    wait_until(lambda: not lock.is_busy(s))


def test_release_of_an_unstarted_execution_abandons_it(make_lock, sid):
    lock, s = make_lock(), sid()
    token = lock.acquire(s)
    execution = lock.execution(s, token)
    assert lock.release(s, token)  # begin never ran, no write was admitted
    assert execution.state == DONE and execution.done.is_set()
    assert not lock.begin(execution)  # and it can never start afterwards
    wait_until(lambda: not lock.is_busy(s))


@pytest.mark.parametrize("how", ["refused", "raises"])
def test_holding_gives_everything_back_when_its_execution_cannot_start(make_lock, sid, monkeypatch, how):
    lock, s = make_lock(), sid()
    permits = free_permits(lock)
    if how == "refused":  # the lock is lost between acquire and begin
        real_acquire = lock.acquire

        def acquire_then_lose(session_id):
            token = real_acquire(session_id)
            with lock._mutex:
                lock._mark_lost(lock._holders[session_id], "test")
            return token

        monkeypatch.setattr(lock, "acquire", acquire_then_lose)
    else:
        def begin_fails(execution):
            raise RuntimeError("begin failed")

        monkeypatch.setattr(lock, "begin", begin_fails)
    ran = []
    with pytest.raises(LockLost):
        with holding(lock, s):
            ran.append(True)
    assert ran == []  # the block never ran
    wait_until(lambda: s not in lock._holders)  # registry entry (and, Postgres, connection) gone
    assert free_permits(lock) == permits
    assert not lock.is_busy(s)


def test_close_refuses_while_an_execution_runs_and_no_created_one_begins_after_it(make_lock, sid):
    import time

    lock, running_s, created_s = make_lock(), sid(), sid()
    token, execution = running(lock, running_s)
    created_token = lock.acquire(created_s)
    created = lock.execution(created_s, created_token)
    assert lock.close(deadline=time.monotonic() + 1) is False  # unsafe: nothing closed
    assert lock.write_allowed(running_s, token) and lock.is_busy(running_s)
    lock.end(execution)
    assert lock.close(deadline=time.monotonic() + 5)
    assert not lock.begin(created)  # closed atomically with the check: nothing starts afterwards
    assert not lock.write_allowed(running_s, token)
    with pytest.raises(DatabaseUnavailable):
        lock.acquire(sid())
