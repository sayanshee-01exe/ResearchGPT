"""The parts of the resource lifecycle on their own: registration against a
shutdown, helper threads, the protected write phase, the signal hook."""

import asyncio
import logging
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from backend import context, deadlines, thread_lock
from backend.checkpointer import DatabaseUnavailable
from backend.deadlines import Stopped, Work, active, limit, submit, unbroken
from backend.lifecycle import Registry, SignalHook


class LockWith:
    """A lock that runs `first` just before it is taken for the first time:
    whatever another thread could do at that moment, on every run."""

    def __init__(self, real, first):
        self.real, self.first = real, first

    def __enter__(self):
        first, self.first = self.first, None
        if first:
            first()
        return self.real.__enter__()

    def __exit__(self, *error):
        return self.real.__exit__(*error)


# ── Registration and shutdown ────────────────────────────────────────────────

def test_an_operation_is_refused_or_seen_by_the_shutdown_never_neither():
    registry = Registry()
    registry._lock = LockWith(registry._lock, registry.drain)  # shutdown begins while it is being added
    with pytest.raises(DatabaseUnavailable) as refused:
        registry.add("chat turn")
    assert refused.value.reason == "draining" and registry.operations() == []


def test_many_threads_registering_during_a_drain():
    registry, barrier, added = Registry(), threading.Barrier(9), []

    def add():
        barrier.wait()
        for _ in range(200):
            try:
                added.append(registry.add("x"))
            except DatabaseUnavailable:
                return

    threads = [threading.Thread(target=add) for _ in range(8)]
    for thread in threads:
        thread.start()
    barrier.wait()
    registry.drain()
    seen = registry.operations()
    for thread in threads:
        thread.join(10)
    assert set(seen) == set(added) == set(registry.operations())


def test_one_failing_cancel_does_not_spare_the_others(caplog):
    registry, asked = Registry(), []

    def fail():
        asked.append(1)
        raise RuntimeError("no")

    for cancel in (fail, lambda: asked.append(1), fail):
        registry.add("chat turn", "s-1", cancel)
    registry.cancel_all()
    assert len(asked) == 3 and caplog.text.count("could not cancel chat turn on s-1") == 2


# ── Helper threads ───────────────────────────────────────────────────────────

@pytest.fixture
def pool():
    with ThreadPoolExecutor(max_workers=1) as executor:
        yield executor


class Executor:
    """Runs `during` inside submit(), then queues, runs or refuses the call."""

    def __init__(self, during=lambda: None, fails=False):
        self.during, self.fails, self.queue = during, fails, []

    def submit(self, call):
        self.queue.append(call)
        self.during()
        if self.fails:
            raise RuntimeError("can't start new thread")


def test_a_helper_is_owned_before_the_executor_hears_of_it():
    """The clean-up runs between the two: it finds the helper and drops it."""
    work, seen, ran = Work(30), [], []

    def clean_up():
        seen.append(work.wait_helpers(0))
        work.seal_helpers()
        seen.append(work.wait_helpers(0))

    executor = Executor(clean_up)
    with active(work):
        helper = submit(executor, ran.append, 1)
        assert seen == [False, True] and helper.cancelled()
        executor.queue.pop()()  # its turn comes later
        with pytest.raises(Stopped):
            submit(executor, ran.append, 2)
    assert ran == [] and executor.queue == []


def test_a_call_the_executor_queued_but_refused_never_runs():
    work, ran = Work(30), []
    executor = Executor(fails=True)
    with active(work), pytest.raises(RuntimeError, match="can't start"):
        submit(executor, ran.append, 1)
    assert work.wait_helpers(0)
    executor.queue.pop()()  # ThreadPoolExecutor: an older worker gets to it
    assert ran == []


def test_a_real_executor_without_threads_left(monkeypatch):
    gate, ran, work = threading.Event(), [], Work(30)

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.submit(gate.wait, 10)
        with monkeypatch.context() as patch, active(work):
            patch.setattr(threading.Thread, "start", no_thread)
            with pytest.raises(RuntimeError):
                submit(executor, ran.append, 1)
        assert work.wait_helpers(0)
        gate.set()
    assert ran == []  # the pool has emptied its queue


def test_a_refused_call_that_runs_all_the_same_stays_owned(pool):
    work, gate, entered = Work(30), threading.Event(), threading.Event()

    class Racy:
        def submit(self, call):
            pool.submit(call)
            assert entered.wait(5)
            raise RuntimeError("can't start new thread")

    with active(work), pytest.raises(RuntimeError):
        submit(Racy(), lambda: (entered.set(), gate.wait(10)))
    assert not work.wait_helpers(0.05)
    gate.set()
    assert work.wait_helpers(5)


def test_a_helper_started_just_before_the_cancel(pool):
    """It keeps its answer's end time and cancel flag, and stays owned."""
    work, gate, entered, seen = Work(30), threading.Event(), threading.Event(), []

    def helper():
        entered.set()
        gate.wait(10)
        seen.append(deadlines._scope.get().work)
        work.check()

    with active(work), limit(7):
        until = deadlines._scope.get().end
        ends = submit(pool, lambda: deadlines._scope.get().end)
        started = submit(pool, helper)
    assert ends.result(5) == until and entered.wait(5)
    work.interrupt()
    work.seal_helpers()
    assert not work.wait_helpers(0.05)
    gate.set()
    assert work.wait_helpers(5) and seen == [work]
    assert isinstance(started.exception(), Stopped)


def test_a_helper_that_ends_while_the_clean_up_claims_it(pool):
    work, gate = Work(30), threading.Event()
    with active(work):
        helper = submit(pool, gate.wait, 10)
    real = helper.cancel

    def cancel():  # the clean-up has listed it; it ends before it is asked
        gate.set()
        helper.result(5)
        return real()

    helper.cancel = cancel
    work.seal_helpers()
    assert helper.done() and not helper.cancelled() and work.wait_helpers(5)


def test_sealing_drops_helpers_that_wait_and_keeps_the_one_that_runs(pool):
    work, gate, entered, ran = Work(30), threading.Event(), threading.Event(), []
    with active(work):
        running = submit(pool, lambda: (entered.set(), gate.wait(10)))
        assert entered.wait(5)
        waiting = submit(pool, ran.append, 1)
    work.seal_helpers()
    assert waiting.cancelled() and not running.done() and not work.wait_helpers(0.05)
    gate.set()
    assert work.wait_helpers(5) and ran == []


def test_a_cancelled_answer_starts_no_helper(pool):
    work, ran = Work(30), []
    work.cancel()
    with active(work), pytest.raises(Stopped):
        submit(pool, ran.append, 1)
    assert ran == [] and work.wait_helpers(0)


def test_a_helper_that_cannot_be_started_is_not_waited_for(pool):
    work = Work(30)
    pool.shutdown()
    with active(work), pytest.raises(RuntimeError):
        submit(pool, lambda: None)
    assert work.wait_helpers(0)


def test_a_summary_that_takes_too_long_costs_only_the_summary(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(context, "summary_llm", SimpleNamespace(invoke=lambda request: gate.wait(10)))
    monkeypatch.setattr(context, "HISTORY_SUMMARY_TIMEOUT_S", 0.05)
    work = Work(30)
    try:
        with active(work):
            with pytest.raises(TimeoutError):
                context.summarize("", [])
            assert not work.cancelled and not work.timed_out()
            assert not work.wait_helpers(0)  # given up on, but still running and still owned
        assert work.complete_answer()  # and the answer goes on to its end
    finally:
        gate.set()
    assert work.wait_helpers(5)


# ── Complete, interrupted, protected ─────────────────────────────────────────

def test_an_answer_is_complete_or_interrupted_never_both():
    complete = Work(30)
    assert complete.complete_answer() and not complete.interrupt() and not complete.cancelled
    complete.check_write()
    interrupted = Work(30)
    assert interrupted.interrupt() and interrupted.cancelled and not interrupted.complete_answer()
    with pytest.raises(Stopped):
        interrupted.check_write()


def test_the_reason_is_there_before_the_cancel_can_be_seen():
    work, seen = Work(30), []
    real = work._cancelled.set
    work._cancelled.set = lambda: (seen.append(work.reason), real())
    assert work.interrupt("first") and work.interrupt("second")
    assert seen[0] == work.reason == "first"


def test_a_cancel_does_not_replace_a_declared_time_out():
    work = Work(0)
    assert work.timed_out() and work.interrupt("shutdown")
    assert work.reason is None and work.timed_out() and work.cancelled


def test_a_cancel_at_the_door_of_the_write_phase_keeps_it_shut():
    work, wrote = Work(30), []
    work._lock = LockWith(work._lock, work.interrupt)  # just before the phase is entered
    with active(work), pytest.raises(Stopped):
        with unbroken():
            wrote.append(1)
    assert wrote == []


def test_a_cancel_inside_the_write_phase_waits_for_its_end():
    work = Work(30)
    with active(work):
        with unbroken():
            assert work.interrupt()
            work.check()  # the phase notices nothing
            assert not work.cancelled
        assert work.cancelled
        with pytest.raises(Stopped), unbroken():
            pytest.fail("a second phase began")
    with unbroken():  # no work: maintenance runs the same code
        pass


# ── Releasing a lock that will not be released ───────────────────────────────

def test_the_release_is_retried_ever_more_slowly_and_never_given_up(monkeypatch, caplog):
    waits, answers = [], [False, RuntimeError("no")] + [False] * 6 + [True]

    def release(session_id, token):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(thread_lock, "time", SimpleNamespace(sleep=waits.append))
    thread_lock.release_until_done(SimpleNamespace(release=release), "s-1", "secret-token")
    assert waits == [1, 2, 4, 8, 16, 30, 30, 30] and answers == []
    assert "secret-token" not in caplog.text


class StubbornLock(thread_lock.InProcessThreadLock):
    """Its release does nothing until it is repaired."""

    def __init__(self):
        super().__init__()
        self.repaired, self.tries = threading.Event(), 0

    def release(self, session_id, token):
        self.tries += 1
        return self.repaired.is_set() and super().release(session_id, token)


def retry_threads():
    return [t for t in threading.enumerate() if t.name == "thread-lock-release"]


def test_one_thread_retries_a_lock_and_never_a_newer_owners(monkeypatch):
    monkeypatch.setattr(thread_lock, "RELEASE_RETRY_S", 0.01)
    monkeypatch.setattr(thread_lock, "RELEASE_RETRY_MAX_S", 0.02)
    before, lock, released = len(retry_threads()), StubbornLock(), []
    old = lock.acquire("a")
    thread_lock.release_soon(lock, "a", old, lambda: released.append(1))
    while lock.tries < 6:
        threading.Event().wait(0.01)
    assert len(retry_threads()) == before + 1 and released == []  # many tries, one thread, no claim
    assert lock.acquire("a") is None
    lock.repaired.set()
    while not released:
        threading.Event().wait(0.01)
    new = lock.acquire("a")
    thread_lock.release_soon(lock, "a", old, lambda: released.append(2))  # a stale one
    assert lock.holds("a", new) and released == [1, 2]


@pytest.mark.parametrize("case", ["done", "fails", "busy", "cannot start", "acquire fails"])
def test_holding_reports_the_end_of_the_lock_once(monkeypatch, case):
    lock, released = thread_lock.InProcessThreadLock(), []
    if case == "busy":
        lock.acquire("a")
    if case == "cannot start":
        monkeypatch.setattr(lock, "begin", lambda execution: False)
    if case == "acquire fails":
        monkeypatch.setattr(lock, "acquire", lambda sid: 1 / 0)
    errors = {"fails": KeyError, "busy": thread_lock.ThreadBusy, "cannot start": thread_lock.LockLost,
              "acquire fails": ZeroDivisionError}

    def hold():
        with thread_lock.holding(lock, "a", lambda: released.append(lock.is_busy("a"))):
            assert released == []
            if case == "fails":
                raise KeyError

    if case in errors:
        with pytest.raises(errors[case]):
            hold()
    else:
        hold()
    assert released == [case == "busy"]


# ── The signal hook ──────────────────────────────────────────────────────────

@pytest.fixture
def signals():
    """Recording handlers in place of uvicorn's; pytest's own come back after."""
    before = {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGINT)}
    got = []

    def handler(number, frame):
        got.append(number)

    for number in before:
        signal.signal(number, handler)
    yield SimpleNamespace(got=got, handler=handler)
    for number, previous in before.items():
        signal.signal(number, previous)


def test_a_signal_begins_the_shutdown_on_the_loop_and_still_reaches_uvicorn(signals):
    begun = []

    async def main():
        loop = asyncio.get_running_loop()
        hook = SignalHook(loop, lambda: begun.append(asyncio.get_running_loop() is loop))
        hook.install()
        signal.raise_signal(signal.SIGTERM)
        assert signals.got == [signal.SIGTERM] and begun == []  # passed on at once; only scheduled here
        await asyncio.sleep(0)
        assert begun == [True]
        signal.raise_signal(signal.SIGINT)
        assert signals.got == [signal.SIGTERM, signal.SIGINT]
        hook.restore()

    asyncio.run(main())
    assert signal.getsignal(signal.SIGTERM) is signal.getsignal(signal.SIGINT) is signals.handler


def test_a_second_startup_adds_no_second_hook(signals):
    begun = []

    async def main():
        loop = asyncio.get_running_loop()
        first, second = (SignalHook(loop, lambda: begun.append(1)) for _ in range(2))
        first.install()
        first.install()
        second.install()
        signal.raise_signal(signal.SIGTERM)
        await asyncio.sleep(0)
        second.restore()
        assert signal.getsignal(signal.SIGTERM) == first._handle  # not its own to take away
        first.restore()

    asyncio.run(main())
    assert (begun, signals.got) == ([1], [signal.SIGTERM])
    assert signal.getsignal(signal.SIGTERM) is signals.handler


def test_a_handler_installed_later_is_left_in_place(signals):
    async def main():
        hook = SignalHook(asyncio.get_running_loop(), lambda: None)
        hook.install()
        later = lambda number, frame: hook._handle(number, frame)  # noqa: E731 (one that passes on, too)
        signal.signal(signal.SIGTERM, later)
        hook.restore()
        assert signal.getsignal(signal.SIGTERM) is later
        assert signal.getsignal(signal.SIGINT) is signals.handler
        return later

    later = asyncio.run(main())
    later(signal.SIGTERM, None)  # the loop is closed by now: the signal still arrives
    assert signals.got == [signal.SIGTERM]


@pytest.mark.parametrize("why", ["not the main thread", "no handler to pass it on to"])
def test_without_a_hook_the_signal_is_left_alone(signals, caplog, why):
    caplog.set_level(logging.INFO)
    hook = SignalHook(None, lambda: pytest.fail("began"))
    if why == "not the main thread":
        thread = threading.Thread(target=hook.install)
        thread.start()
        thread.join()
        expected = signals.handler
    else:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        hook.install()
        expected = signal.SIG_DFL
    assert signal.getsignal(signal.SIGTERM) is expected
    assert "not at SIGTERM" in caplog.text
    hook.restore()
    assert signal.getsignal(signal.SIGTERM) is expected
