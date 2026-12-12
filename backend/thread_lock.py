"""One request at a time per chat thread.

Two requests on the same thread would interleave writes to its checkpoint,
so every endpoint that runs the graph on a thread, or deletes it, holds that
thread's lock. A busy thread answers 409 at once; nothing queues.

The lock is per process: with several uvicorn workers, two requests on one
thread can reach different workers, and recovery in one worker could take
another worker's live turn for an interrupted one. Run one worker until this
is backed by a shared lock (PR C: a Postgres advisory lock behind the same
interface).
"""

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol

logger = logging.getLogger(__name__)

# An idle timeout: renew() pushes it back on every streamed event, so only a
# holder that has gone quiet this long (a leaked lock) is taken over.
THREAD_LOCK_TTL_S = float(os.environ.get("THREAD_LOCK_TTL_S", "300"))

BUSY_BODY = {"code": "thread_busy", "message": "This chat is still answering. Please wait a moment."}


class ThreadBusy(Exception):
    """The thread's lock is held by another request (HTTP 409)."""


class ThreadLock(Protocol):
    def acquire(self, session_id: str) -> str | None:
        """A token, or None when the thread is busy."""

    def renew(self, session_id: str, token: str) -> None:
        """Push the holder's expiry back; a no-op unless token holds the lock."""

    def release(self, session_id: str, token: str) -> None:
        """Free the lock; a no-op unless token holds it (a late release after
        a takeover must not free the new holder)."""

    def is_busy(self, session_id: str) -> bool:
        """Whether a live holder has the thread."""


class InProcessThreadLock:
    def __init__(self, ttl_s: float | None = None, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = THREAD_LOCK_TTL_S if ttl_s is None else ttl_s
        self.clock = clock
        self._held: dict[str, tuple[str, float]] = {}  # session_id -> (token, expires_at)
        self._mutex = threading.Lock()

    def acquire(self, session_id: str) -> str | None:
        with self._mutex:
            now = self.clock()
            held = self._held.get(session_id)
            if held is not None:
                if held[1] > now:
                    return None
                idle = now - held[1] + self.ttl_s
                logger.warning("stale thread lock on %s taken over after %.0f s idle", session_id, idle)
            token = uuid.uuid4().hex
            self._held[session_id] = (token, now + self.ttl_s)
            return token

    def renew(self, session_id: str, token: str) -> None:
        with self._mutex:
            held = self._held.get(session_id)
            if held is not None and held[0] == token:
                self._held[session_id] = (token, self.clock() + self.ttl_s)

    def release(self, session_id: str, token: str) -> None:
        with self._mutex:
            held = self._held.get(session_id)
            if held is not None and held[0] == token:
                del self._held[session_id]

    def is_busy(self, session_id: str) -> bool:
        with self._mutex:
            held = self._held.get(session_id)
            return held is not None and held[1] > self.clock()

    def reset(self) -> None:
        """Tests only."""
        with self._mutex:
            self._held.clear()


@contextmanager
def holding(lock: ThreadLock, session_id: str) -> Iterator[str]:
    """Hold the thread for the block; ThreadBusy when another request has it."""
    token = lock.acquire(session_id)
    if token is None:
        raise ThreadBusy(session_id)
    try:
        yield token
    finally:
        lock.release(session_id, token)


thread_locks = InProcessThreadLock()
