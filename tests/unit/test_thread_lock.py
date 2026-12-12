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
