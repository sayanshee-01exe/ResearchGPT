"""In-process rate limits, keyed by user id; for login and signup, by client
address (auth_throttle.py).

PER-PROCESS ONLY: every limiter below lives in this Python process's memory.
That is correct for today's deployment (a single uvicorn process), but with
several workers or replicas each one would count separately and a user would
get N times the limit. Move this state to Redis (or similar) before running
more than one worker.

Limits are read from backend.guardrails on every call, so tests and
configuration changes take effect without rebuilding the limiters.

Every table is bounded. Expired keys go first; an active one is never evicted,
because that would hand its owner a clean slate. So a table full of active
keys refuses new ones until the oldest expires: a flood of keys costs
newcomers their access for a while, never the limits already in force.
"""

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Hashable
from itertools import islice

from backend.checkpointer import env_number

MAX_KEYS = int(env_number("RATE_LIMITER_MAX_KEYS", "10000", minimum=100, maximum=1_000_000, integer=True))
SWEEP_MAX = 100  # expired keys removed per call: enough to make room, never a long pause

# One lock for every window, so reserve() can check several and record in all
# of them or in none.
_windows_lock = threading.Lock()


class Limited(Exception):
    """Not admitted; nothing was recorded. `full`: not this key's doing, the
    table holds MAX_KEYS other active keys."""

    def __init__(self, wait_s: float, full: bool = False):
        super().__init__("rate limited")
        self.wait_s, self.full = wait_s, full


class SlidingWindowLimiter:
    """At most `limit` events per `window_s` seconds per key. Use one
    `window_s` per limiter: the order of expiry relies on it."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._events: dict[Hashable, deque[float]] = {}  # least recently admitted key first

    def hit(self, key: Hashable, limit: int, window_s: float) -> float | None:
        """Record an event and return None, or return the seconds until one
        is allowed (nothing is recorded then)."""
        try:
            reserve((self, key, limit, window_s))
        except Limited as e:
            return e.wait_s
        return None

    def reset(self) -> None:
        with _windows_lock:
            self._events.clear()

    # The rest runs under _windows_lock, for reserve() and Reservation.

    def _refusal(self, key: Hashable, limit: int, window_s: float, now: float) -> Limited | None:
        if limit < 1:
            return Limited(window_s)
        expired = now - window_s
        for old in list(islice(self._events, SWEEP_MAX)):
            if self._events[old][-1] > expired:
                break
            del self._events[old]
        events = self._events.get(key)
        while events and events[0] <= expired:
            events.popleft()
        if events:
            return Limited(events[-limit] + window_s - now) if len(events) >= limit else None
        self._events.pop(key, None)
        if len(self._events) < MAX_KEYS:
            return None
        oldest = next(iter(self._events.values()))
        return Limited(oldest[-1] + window_s - now, full=True)

    def _record(self, key: Hashable, now: float) -> None:
        events = self._events.pop(key, None) or deque()
        events.append(now)
        self._events[key] = events


class Reservation:
    """One recorded event, which refund() takes back: that one only, once."""

    def __init__(self, limiter: SlidingWindowLimiter, key: Hashable, at: float):
        self._limiter, self._key, self._at = limiter, key, at

    def refund(self) -> None:
        with _windows_lock:
            events = self._limiter._events.get(self._key, ())
            if self._at in events:  # else it has expired
                events.remove(self._at)
                if not events:
                    del self._limiter._events[self._key]
            self._at = None


def reserve(*rules: tuple[SlidingWindowLimiter, Hashable, int, float]) -> list[Reservation]:
    """Admit one request under every rule (limiter, key, limit, window_s) and
    record it in each, or record it in none and raise Limited with the
    longest wait."""
    with _windows_lock:
        now = [limiter.clock() for limiter, *_ in rules]
        refusals = [r for rule, at in zip(rules, now) if (r := rule[0]._refusal(*rule[1:], at))]
        if refusals:
            raise max(refusals, key=lambda r: r.wait_s)
        for (limiter, key, *_), at in zip(rules, now):
            limiter._record(key, at)
        return [Reservation(limiter, key, at) for (limiter, key, *_), at in zip(rules, now)]


class ConcurrencyLimiter:
    """At most `limit` slots held at once per key. A slot never expires: it is
    its owner's until released, however long the work takes, or a stuck
    request would let its user start one more. So whoever acquires one must
    release it on every path; a restart is the only other way out."""

    def __init__(self):
        self._slots: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    def acquire(self, key: str, limit: int) -> str | None:
        """The slot's id, or None when the key (or the table) is full."""
        with self._lock:
            slots = self._slots.get(key, set())
            if len(slots) >= limit or (not slots and len(self._slots) >= MAX_KEYS):
                return None
            slot = uuid.uuid4().hex
            self._slots[key] = slots | {slot}
            return slot

    def release(self, key: str, slot: str) -> None:
        with self._lock:
            left = self._slots.pop(key, set()) - {slot}
            if left:
                self._slots[key] = left

    def held(self, key: str) -> int:
        with self._lock:
            return len(self._slots.get(key, ()))

    def reset(self) -> None:
        with self._lock:
            self._slots.clear()


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))


# The app's limiters. Chat and /btw share the chat window and slots; files,
# URLs and arXiv share the ingest window.
chat_window = SlidingWindowLimiter()
chat_slots = ConcurrencyLimiter()
ingest_window = SlidingWindowLimiter()
# Login and signup: see auth_throttle.py.
login_pairs = SlidingWindowLimiter()  # failures, per account and address
login_addresses = SlidingWindowLimiter()  # failures, per address
login_requests = SlidingWindowLimiter()  # every admitted login, per address
signups = SlidingWindowLimiter()  # every admitted signup, per address
# Every request with a body, before it is read: see admission.py. Two tables, so
# that a flood of addresses cannot fill the one that logged-in users need.
user_requests = SlidingWindowLimiter()
address_requests = SlidingWindowLimiter()
diagnostics = SlidingWindowLimiter()  # log lines, per fixed reason


def reset_all() -> None:
    for limiter in (chat_window, chat_slots, ingest_window, login_pairs, login_addresses, login_requests,
                    signups, user_requests, address_requests, diagnostics):
        limiter.reset()
