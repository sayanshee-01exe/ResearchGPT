"""Rate limiters, driven by a fake clock."""

import os
import subprocess
import sys
import threading
import time

import pytest

from backend import guardrails
from backend.guardrails import ratelimit
from backend.guardrails.ratelimit import (
    ConcurrencyLimiter,
    Limited,
    SlidingWindowLimiter,
    reserve,
    retry_after_header,
)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def test_window_allows_up_to_the_limit_then_reports_the_wait(clock):
    limiter = SlidingWindowLimiter(clock)
    for i in range(3):
        assert limiter.hit("u", limit=3, window_s=60) is None
        clock.now += 10
    # Events at 1000, 1010, 1020; now 1030: the first frees at 1060.
    assert limiter.hit("u", limit=3, window_s=60) == pytest.approx(30)


def test_window_slides(clock):
    limiter = SlidingWindowLimiter(clock)
    for _ in range(3):
        limiter.hit("u", 3, 60)
    clock.now += 59.9
    assert limiter.hit("u", 3, 60) is not None
    clock.now += 0.1
    assert limiter.hit("u", 3, 60) is None  # all three expired together
    assert limiter.hit("u", 3, 60) is None


def test_refused_hits_are_not_counted(clock):
    limiter = SlidingWindowLimiter(clock)
    limiter.hit("u", 1, 60)
    for _ in range(5):
        assert limiter.hit("u", 1, 60) is not None
    clock.now += 60
    assert limiter.hit("u", 1, 60) is None


def test_window_is_per_key(clock):
    limiter = SlidingWindowLimiter(clock)
    assert limiter.hit("a", 1, 60) is None
    assert limiter.hit("b", 1, 60) is None
    assert limiter.hit("a", 1, 60) is not None


def test_window_is_thread_safe(clock):
    limiter = SlidingWindowLimiter(clock)
    allowed = []

    def worker():
        for _ in range(50):
            if limiter.hit("u", 100, 60) is None:
                allowed.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(allowed) == 100


# ── Bounded tables ───────────────────────────────────────────────────────────

def test_expired_keys_are_removed_a_bounded_number_at_a_time(clock, monkeypatch):
    monkeypatch.setattr(ratelimit, "SWEEP_MAX", 10)
    limiter = SlidingWindowLimiter(clock)
    for i in range(25):
        limiter.hit(f"k{i}", 1, 60)
    clock.now += 60
    sizes = []
    for _ in range(3):
        limiter.hit("new", 100, 60)
        sizes.append(len(limiter._events))
    assert sizes == [16, 6, 1]  # ten expired keys per call, "new" stays


def test_a_key_flood_never_erases_an_active_history(clock, monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_KEYS", 5)
    limiter = SlidingWindowLimiter(clock)
    for _ in range(3):
        limiter.hit("attacker", 3, 60)  # the least recently used key from here on
    clock.now += 1
    refused = []
    for i in range(50):
        try:
            reserve((limiter, f"flood{i}", 3, 60))
        except Limited as e:
            refused.append((e.full, e.wait_s))
    assert len(limiter._events) == 5
    assert refused == [(True, pytest.approx(59))] * 46  # until the oldest key frees
    assert limiter.hit("attacker", 3, 60) == pytest.approx(59)  # still limited
    assert limiter.hit("flood0", 3, 60) is None  # a key it knows is still served
    clock.now += 59
    assert limiter.hit("newcomer", 3, 60) is None  # room again


def test_slot_keys_are_bounded_and_removed(monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_KEYS", 2)
    slots = ConcurrencyLimiter()
    a = slots.acquire("a", 2)
    assert slots.acquire("b", 1)  # never released
    assert slots.acquire("c", 1) is None  # full: a newcomer waits, no owner loses a slot
    assert slots.acquire("a", 2)  # someone already in it may still take their second
    slots.reset()
    a = slots.acquire("a", 1)
    slots.release("a", a)
    assert slots._slots == {}


def test_a_limit_of_zero_refuses_everything(clock):
    limiter = SlidingWindowLimiter(clock)
    limiter.hit("k", 1, 60)
    assert limiter.hit("k", 0, 60) == limiter.hit("new", 0, 60) == 60 and set(limiter._events) == {"k"}


# ── Reservations ─────────────────────────────────────────────────────────────

def test_a_request_is_admitted_by_every_limit_or_recorded_by_none(clock):
    pair, address = SlidingWindowLimiter(clock), SlidingWindowLimiter(clock)
    address.hit("ip", 1, 90)
    clock.now += 10
    with pytest.raises(Limited) as refused:
        reserve((pair, "ada+ip", 5, 60), (address, "ip", 1, 90))
    assert (refused.value.full, refused.value.wait_s) == (False, pytest.approx(80))
    assert "ada+ip" not in pair._events and len(address._events["ip"]) == 1


def test_the_wait_satisfies_every_limit(clock):
    short, long = SlidingWindowLimiter(clock), SlidingWindowLimiter(clock)
    short.hit("k", 1, 60), long.hit("k", 1, 900)
    with pytest.raises(Limited) as refused:
        reserve((short, "k", 1, 60), (long, "k", 1, 900))
    assert refused.value.wait_s == pytest.approx(900)


def test_a_refund_removes_only_its_own_attempt_and_only_once(clock):
    limiter = SlidingWindowLimiter(clock)
    [mine] = reserve((limiter, "k", 5, 60))
    [same_instant] = reserve((limiter, "k", 5, 60))
    clock.now += 10
    limiter.hit("k", 5, 60)
    for _ in range(3):
        mine.refund()
    assert list(limiter._events["k"]) == [1000.0, 1010.0]
    clock.now += 55  # same_instant has expired; the later attempt has not
    assert limiter.hit("k", 1, 60) == pytest.approx(5)
    same_instant.refund()
    assert list(limiter._events.get("k", ())) == [1010.0]


def test_refunding_the_last_attempt_forgets_the_key(clock):
    limiter = SlidingWindowLimiter(clock)
    [only] = reserve((limiter, "k", 1, 60))
    only.refund()
    assert limiter._events == {} and limiter.hit("k", 1, 60) is None


# ── Concurrent streams ───────────────────────────────────────────────────────

def test_concurrency_limit_and_release():
    slots = ConcurrencyLimiter()
    a, b = slots.acquire("u", 2), slots.acquire("u", 2)
    assert a and b and a != b
    assert slots.acquire("u", 2) is None and slots.held("u") == 2
    slots.release("u", a)
    slots.release("u", a)  # releasing twice is harmless, and never frees b
    assert slots.held("u") == 1
    assert slots.acquire("u", 2) and slots.acquire("u", 2) is None


def test_a_slot_outlives_the_old_120_second_lease(monkeypatch):
    """It is its owner's until released, however long the answer takes."""
    slots = ConcurrencyLimiter()
    mine = slots.acquire("u", 1)
    now = time.monotonic()
    for later in (119, 121, 181, 86_400):
        monkeypatch.setattr(time, "monotonic", lambda: now + later)
        assert slots.held("u") == 1 and slots.acquire("u", 1) is None
    slots.release("u", mine)
    assert slots.acquire("u", 1)


def test_many_requests_at_once_never_exceed_the_limit_past_the_old_lease(monkeypatch):
    slots, now, later = ConcurrencyLimiter(), time.monotonic(), [0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now + later[0])
    owned, refused, start = [], [], threading.Barrier(20)

    def ask():
        start.wait()
        slot = slots.acquire("u", 2)
        (owned if slot else refused).append(slot)

    for later[0] in (0, 121):  # nobody has stopped in between
        threads = [threading.Thread(target=ask) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert len(set(owned)) == slots.held("u") == 2
    assert len(refused) == 38


def test_the_removed_lease_setting_is_reported_without_its_value():
    code = "import logging; logging.basicConfig(); import backend.guardrails"
    for value, warned in (("7654321", True), ("", False)):
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={**os.environ, "RATE_CHAT_LEASE_S": value})
        assert run.returncode == 0 and ("RATE_CHAT_LEASE_S is set but no longer used" in run.stderr) == warned
        assert "7654321" not in run.stderr


@pytest.mark.parametrize("seconds, header", [(0.01, "1"), (1.0, "1"), (1.2, "2"), (59.5, "60")])
def test_retry_after_is_whole_seconds_at_least_one(seconds, header):
    assert retry_after_header(seconds) == header


def test_defaults():
    assert guardrails.RATE_CHAT_PER_MIN == 20
    assert guardrails.RATE_INGEST_PER_HOUR == 10
    assert guardrails.RATE_CHAT_CONCURRENT == 2
