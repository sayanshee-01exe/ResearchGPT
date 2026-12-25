"""What this process is still working on, and the first moment of a shutdown.

Every expensive operation (chat, /btw, chat delete, document load, memory job)
is in `running` from before it starts until its work has really stopped and its
chat lock, if it has one, is really released, not until its HTTP response has
ended. Python cannot stop a thread blocked in DNS,
SQLite, a file or CPU work: such an operation stays listed, and keeps what it
uses, for as long as that takes.
"""

import logging
import signal
import threading
import time
from collections.abc import Callable
from typing import Any

from backend.checkpointer import DatabaseUnavailable
from backend.guardrails.output import describe_error

logger = logging.getLogger(__name__)


class Operation:
    def __init__(self, kind: str, session_id: str | None, cancel: Callable[[], None]):
        self.kind, self.session_id, self.cancel, self.since = kind, session_id, cancel, time.monotonic()

    def __str__(self) -> str:  # for the log: no content, no user
        chat = f" on {self.session_id}" if self.session_id else ""
        return f"{self.kind}{chat} ({time.monotonic() - self.since:.0f} s)"


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._operations: set[Operation] = set()
        self._draining = False

    def add(self, kind: str, session_id: str | None = None, cancel: Callable[[], None] = lambda: None) -> Operation:
        """One step with the check for a shutdown: whatever drain() did not
        find here is refused. `cancel` must not block."""
        operation = Operation(kind, session_id, cancel)
        with self._lock:
            if self._draining:
                raise DatabaseUnavailable("draining")
            self._operations.add(operation)
        return operation

    def remove(self, operation: Operation) -> None:
        with self._lock:
            self._operations.discard(operation)

    @property
    def draining(self) -> bool:
        return self._draining

    def drain(self) -> None:
        with self._lock:
            self._draining = True

    def operations(self) -> list[Operation]:
        with self._lock:
            return list(self._operations)

    def cancel_all(self) -> None:
        for operation in self.operations():
            try:
                operation.cancel()
            except Exception as e:  # the others still have to be asked
                logger.error("could not cancel %s: %s", operation, describe_error(e))


running = Registry()


class SignalHook:
    """Calls `begin` on the event loop as soon as SIGTERM or SIGINT arrives,
    then lets the handler that was there (uvicorn's) do what it always does.

    Uvicorn runs the app's own shutdown only after its wait for open requests,
    too late to tell their clients anything. The handler itself only schedules:
    a signal can interrupt a thread that holds any lock.

    Where it cannot be installed (not the main thread, or no Python handler to
    pass the signal on to), shutdown begins at the lifespan's end instead."""

    def __init__(self, loop: Any, begin: Callable[[], Any]):
        self._loop, self._begin = loop, begin
        self._previous: dict[int, Any] = {}

    def install(self) -> None:
        on_main_thread = threading.current_thread() is threading.main_thread()
        for number in (signal.SIGTERM, signal.SIGINT) if on_main_thread else ():
            previous = signal.getsignal(number)
            if not callable(previous) or isinstance(getattr(previous, "__self__", None), SignalHook):
                continue  # nothing to pass it on to, or hooked already
            self._previous[number] = previous
            signal.signal(number, self._handle)
        if signal.SIGTERM not in self._previous:
            logger.info("shutdown will begin when the server has closed its requests, not at SIGTERM")

    def _handle(self, number: int, frame: Any) -> None:
        try:
            self._loop.call_soon_threadsafe(self._begin)
        except RuntimeError:
            pass  # the loop is closed: the shutdown is over
        self._previous[number](number, frame)

    def restore(self) -> None:
        for number, previous in self._previous.items():
            if signal.getsignal(number) == self._handle:  # else someone else's, which may pass signals on to it
                signal.signal(number, previous)
