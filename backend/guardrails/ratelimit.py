"""In-process rate limits, keyed by user id.

PER-PROCESS ONLY: every limiter below lives in this Python process's memory.
That is correct for today's deployment (a single uvicorn process), but with
several workers or replicas each one would count separately and a user would
get N times the limit. Move this state to Redis (or similar) before running
more than one worker.

Limits are read from backend.guardrails on every call, so tests and
configuration changes take effect without rebuilding the limiters.
"""

import math
import threading
import time
import uuid
from collections import defaultdict, deque


class SlidingWindowLimiter:
    """At most `limit` events per `window_s` seconds per key."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window_s: float) -> float | None:
        """Record an event and return None, or return the seconds until one
        is allowed (nothing is recorded then)."""
        now = self.clock()
        with self._lock:
            events = self._events[key]
            while events and events[0] <= now - window_s:
                events.popleft()
            if len(events) >= limit:
                return events[0] + window_s - now
            events.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


class ConcurrencyLimiter:
    """At most `limit` leases held at once per key. A lease expires after
    `lease_s` even if never released, so a stream that dies without running
    its cleanup cannot lock a user out for good."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._leases: dict[str, dict[str, float]] = defaultdict(dict)
        self._lock = threading.Lock()

    def acquire(self, key: str, limit: int, lease_s: float) -> tuple[str | None, float]:
        """(lease id, 0) on success, or (None, seconds until a lease frees)."""
        now = self.clock()
        with self._lock:
            leases = self._leases[key]
            for lease, expires in list(leases.items()):
                if expires <= now:
                    del leases[lease]
            if len(leases) >= limit:
                return None, min(leases.values()) - now
            lease = uuid.uuid4().hex
            leases[lease] = now + lease_s
            return lease, 0.0

    def release(self, key: str, lease: str) -> None:
        with self._lock:
            self._leases[key].pop(lease, None)

    def held(self, key: str) -> int:
        now = self.clock()
        with self._lock:
            return sum(1 for expires in self._leases[key].values() if expires > now)

    def reset(self) -> None:
        with self._lock:
            self._leases.clear()


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))


# The app's limiters. Chat and /btw share the chat window and slots; files,
# URLs and arXiv share the ingest window.
chat_window = SlidingWindowLimiter()
chat_slots = ConcurrencyLimiter()
ingest_window = SlidingWindowLimiter()


def reset_all() -> None:
    chat_window.reset()
    chat_slots.reset()
    ingest_window.reset()
