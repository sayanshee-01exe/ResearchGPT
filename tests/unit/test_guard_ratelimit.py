"""Rate limiters, driven by a fake clock."""

import threading

import pytest

from backend import guardrails
from backend.guardrails.ratelimit import ConcurrencyLimiter, SlidingWindowLimiter, retry_after_header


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


def test_concurrency_limit_and_release(clock):
    slots = ConcurrencyLimiter(clock)
    a, _ = slots.acquire("u", limit=2, lease_s=120)
    b, _ = slots.acquire("u", limit=2, lease_s=120)
    assert a and b and a != b
    lease, wait = slots.acquire("u", 2, 120)
    assert lease is None and wait == pytest.approx(120)
    slots.release("u", a)
    slots.release("u", a)  # releasing twice is harmless
    assert slots.acquire("u", 2, 120)[0] is not None


def test_leases_expire(clock):
    slots = ConcurrencyLimiter(clock)
    slots.acquire("u", 1, 120)
    clock.now += 119
    assert slots.acquire("u", 1, 120) == (None, pytest.approx(1))
    clock.now += 1
    assert slots.acquire("u", 1, 120)[0] is not None
    assert slots.held("u") == 1


@pytest.mark.parametrize("seconds, header", [(0.01, "1"), (1.0, "1"), (1.2, "2"), (59.5, "60")])
def test_retry_after_is_whole_seconds_at_least_one(seconds, header):
    assert retry_after_header(seconds) == header


def test_defaults():
    assert guardrails.RATE_CHAT_PER_MIN == 20
    assert guardrails.RATE_INGEST_PER_HOUR == 10
    assert guardrails.RATE_CHAT_CONCURRENT == 2
    assert guardrails.RATE_CHAT_LEASE_S == 120
