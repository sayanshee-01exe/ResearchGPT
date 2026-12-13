"""The per-thread lock (backend/thread_lock.py)."""

import logging

import pytest

from backend.thread_lock import InProcessThreadLock, ThreadBusy, holding


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def lock(clock):
    return InProcessThreadLock(ttl_s=300, clock=clock)


def test_one_holder_per_thread_and_threads_are_independent(lock):
    token = lock.acquire("a")
    assert token
    assert lock.acquire("a") is None
    assert lock.is_busy("a")
    assert lock.acquire("b") and lock.is_busy("b")
    lock.release("a", token)
    assert not lock.is_busy("a")
    assert lock.acquire("a")


def test_release_needs_the_holders_token(lock):
    token = lock.acquire("a")
    lock.release("a", "not-the-token")
    assert lock.is_busy("a")
    lock.release("a", token)
    assert not lock.is_busy("a")


def test_stale_lock_is_taken_over_and_the_old_release_is_a_no_op(lock, clock, caplog):
    old = lock.acquire("a")
    clock.now += 301  # no renew for longer than the TTL
    assert not lock.is_busy("a")
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        new = lock.acquire("a")
    assert new and new != old
    assert "stale thread lock on a taken over after 301 s idle" in caplog.text
    lock.release("a", old)  # the old turn finishing late
    assert lock.is_busy("a")
    assert lock.acquire("a") is None  # the new holder keeps it
    lock.release("a", new)
    assert not lock.is_busy("a")


def test_renew_makes_the_ttl_an_idle_timeout(lock, clock):
    token = lock.acquire("a")
    for _ in range(5):  # 5 x 200 s: far past the TTL in total, never idle that long
        clock.now += 200
        lock.renew("a", token)
    assert lock.acquire("a") is None
    lock.renew("a", "not-the-token")
    clock.now += 301
    assert lock.acquire("a")  # a stranger's renew did not extend it


def test_holding_raises_when_busy_and_always_releases(lock):
    with pytest.raises(ThreadBusy):
        with holding(lock, "a"):
            with holding(lock, "a"):
                pass
    assert not lock.is_busy("a")
    with pytest.raises(RuntimeError):
        with holding(lock, "a"):
            raise RuntimeError("boom")
    assert not lock.is_busy("a")


# ── C2b: execution states, ownership, the lease, idle warnings ───────────────

import copy  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import threading  # noqa: E402

from backend.checkpointer import DatabaseUnavailable, LockLost, env_number  # noqa: E402
from backend.thread_lock import DONE, FINISHING, RUNNING, LockLease  # noqa: E402


def running(lock, sid):
    token = lock.acquire(sid)
    execution = lock.execution(sid, token)
    assert lock.begin(execution)
    return token, execution


def test_a_running_turn_is_never_taken_over_only_warned_about(lock, clock, caplog):
    token, execution = running(lock, "a")
    clock.now += 301
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        assert lock.acquire("a") is None
        assert lock.acquire("a") is None  # warned once per TTL, not per attempt
    assert caplog.text.count("not taken over") == 1
    assert lock.is_busy("a")
    assert lock.write_allowed("a", token)  # the running turn still owns it
    clock.now += 300
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        assert lock.acquire("a") is None
    assert caplog.text.count("not taken over") == 2


def test_an_unstarted_holder_taken_over_can_never_start(lock, clock):
    old = lock.acquire("a")
    old_execution = lock.execution("a", old)
    clock.now += 301
    new = lock.acquire("a")
    assert new and new != old
    assert old_execution.state == DONE and old_execution.done.is_set()
    assert not lock.begin(old_execution)
    assert not lock.renew("a", old) and not lock.write_allowed("a", old)


def test_renew_and_write_allowed_need_a_running_execution_of_the_token(lock):
    token = lock.acquire("a")
    execution = lock.execution("a", token)
    assert not lock.renew("a", token) and not lock.write_allowed("a", token)  # created, not running
    assert lock.holds("a", token)
    assert lock.begin(execution)
    assert lock.renew("a", token) and lock.write_allowed("a", token)
    assert not lock.renew("a", "other") and not lock.write_allowed("a", "other")
    lock.end(execution)
    assert execution.state == DONE
    assert not lock.renew("a", token) and not lock.write_allowed("a", token)
    with pytest.raises(LockLost):
        with lock.write_slot("a", token):
            pass


def test_loss_is_latched(lock):
    token, _ = running(lock, "a")
    with lock._mutex:
        lock._mark_lost(lock._holders["a"], "test")
    assert not lock.renew("a", token) and not lock.write_allowed("a", token) and not lock.holds("a", token)
    with lock._mutex:
        lock._holders["a"].last_ok = lock.clock()  # a later success does not revive it
    assert not lock.write_allowed("a", token)


def test_an_execution_is_done_only_when_its_guarded_writes_are_through(lock):
    token, execution = running(lock, "a")
    inside, leave = threading.Event(), threading.Event()

    def write():
        with lock.write_slot("a", token):
            inside.set()
            assert leave.wait(5)

    writer = threading.Thread(target=write)
    writer.start()
    assert inside.wait(5)
    assert lock.writes_in_flight() == 1
    lock.end(execution)
    assert execution.state == FINISHING and not execution.done.is_set()
    with pytest.raises(LockLost):  # no new write once it is ending
        with lock.write_slot("a", token):
            pass
    leave.set()
    writer.join(5)
    assert execution.state == DONE and execution.done.is_set() and lock.writes_in_flight() == 0


def test_the_closed_flag_refuses_writes(lock):
    token, _ = running(lock, "a")
    lock.close_writes()
    with pytest.raises(LockLost, match="closing"):
        with lock.write_slot("a", token):
            pass


def test_draining_refuses_new_acquisitions(lock):
    lock.drain()
    with pytest.raises(DatabaseUnavailable) as info:
        lock.acquire("a")
    assert info.value.reason == "draining"


def test_abandon_only_an_unstarted_execution(lock):
    token = lock.acquire("a")
    execution = lock.execution("a", token)
    assert lock.abandon_if_unstarted(execution) and execution.done.is_set()
    token2, execution2 = running(lock, "b")
    assert not lock.abandon_if_unstarted(execution2) and execution2.state == RUNNING


def test_idle_holders_are_warned_about_once_per_ttl_and_kept(lock, clock, caplog):
    token, _ = running(lock, "a")
    with caplog.at_level(logging.WARNING, logger="backend.thread_lock"):
        clock.now += 299
        lock.check_idle()
        assert "no activity" not in caplog.text
        clock.now += 1
        lock.check_idle()
        lock.check_idle()
        assert caplog.text.count("thread lock on a has had no activity for 300 s") == 1
        clock.now += 300
        lock.check_idle()
    assert caplog.text.count("has had no activity") == 2
    assert lock.write_allowed("a", token)  # never released


def test_the_lease_never_shows_its_token_copies_as_itself_and_cannot_be_pickled():
    lease = LockLease("chat-1", "f" * 32)
    assert "f" * 32 not in repr(lease) and "f" * 32 not in str(lease) and "f" * 32 not in f"{lease}"
    config = {"configurable": {"thread_id": "chat-1", "papeer_lock_lease": lease}}
    assert copy.copy(lease) is lease
    deep = copy.deepcopy(config)
    assert deep["configurable"]["papeer_lock_lease"] is lease and deep is not config
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(lease)
    with pytest.raises(TypeError):
        pickle.dumps(config)


@pytest.mark.parametrize("value, ok", [
    ("5", True), ("0.5", True), ("nan", False), ("inf", False), ("-inf", False),
    ("-1", False), ("0", False), ("301", False), ("abc", False), ("", True),
])
def test_numeric_settings_are_validated(monkeypatch, value, ok):
    monkeypatch.setenv("SOME_SETTING_S", value)
    if ok:
        assert math.isfinite(env_number("SOME_SETTING_S", "5", minimum=0, maximum=300, above=True))
    else:
        with pytest.raises(RuntimeError, match="SOME_SETTING_S"):
            env_number("SOME_SETTING_S", "5", minimum=0, maximum=300, above=True)


def test_whole_number_settings_refuse_fractions(monkeypatch):
    monkeypatch.setenv("SOME_MAX", "2.5")
    with pytest.raises(RuntimeError, match="whole number"):
        env_number("SOME_MAX", "16", minimum=1, maximum=1000, integer=True)
