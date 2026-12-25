"""One answer's budget (backend/deadlines.py), on a fake clock, and the
tokenizer file. No network: the clients are in test_provider_transport.py."""

import contextvars
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import tiktoken

from backend import api, deadlines
from backend.deadlines import Stopped, Work, active, allowed, limit, submit
from tests.fake_provider import FakeProvider, reply, stall


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(deadlines, "_now", lambda: now[0])
    return now


def left(until=float("inf")):
    return allowed(until, httpx.ReadTimeout)


# ── Budgets ──────────────────────────────────────────────────────────────────

def test_defaults():
    assert (deadlines.CONNECT_TIMEOUT_S, deadlines.IDLE_TIMEOUT_S, deadlines.CALL_DEADLINE_S,
            deadlines.RETRIES, deadlines.RETRY_AFTER_MAX_S, deadlines.POLL_S) == (5, 45, 90, 1, 5, 0.25)
    assert (api.CHAT_TURN_DEADLINE_S, api.CHAT_BTW_DEADLINE_S, api.CHAT_TITLE_DEADLINE_S) == (180, 90, 5)
    assert (deadlines.WEB_SEARCH_DEADLINE_S, deadlines.EMBEDDING_DEADLINE_S, deadlines.VECTOR_SEARCH_DEADLINE_S,
            deadlines.QDRANT_CALL_DEADLINE_S) == (20, 30, 20, 30)
    example = dict(line.split("=", 1) for line in (Path(__file__).parents[2] / ".env.example").read_text().splitlines()
                   if line.startswith(("PROVIDER_", "CHAT_")) and "=" in line)
    documented = {name: float(value) for name, value in example.items() if name != "CHAT_TTL_DAYS"}
    assert documented == {
        "PROVIDER_CONNECT_TIMEOUT_S": 5, "PROVIDER_IDLE_TIMEOUT_S": 45, "PROVIDER_CALL_DEADLINE_S": 90,
        "PROVIDER_RETRIES": 1, "CHAT_TURN_DEADLINE_S": 180, "CHAT_BTW_DEADLINE_S": 90, "CHAT_TITLE_DEADLINE_S": 5}


@pytest.mark.parametrize("name", ["PROVIDER_CONNECT_TIMEOUT_S", "PROVIDER_IDLE_TIMEOUT_S", "PROVIDER_CALL_DEADLINE_S",
                                  "PROVIDER_RETRIES"])
@pytest.mark.parametrize("value", ["-1", "nan", "inf", "soon", "100000"])
def test_a_bad_setting_stops_startup(name, value):
    run = subprocess.run([sys.executable, "-c", "import backend.deadlines"], capture_output=True, text=True,
                         env={**os.environ, name: value})
    assert run.returncode != 0 and name in run.stderr


@pytest.mark.parametrize("call_s", [0, -1, float("nan"), float("inf"), 601])
def test_a_client_needs_a_sensible_deadline(call_s):
    with pytest.raises(RuntimeError, match="above 0"):
        deadlines.bounded(httpx.Client(), call_s)


def test_an_inner_limit_shortens_and_never_extends(clock):
    with active(Work(100)):
        assert left() == 100
        with limit(30):
            assert left() == 30
            with limit(500):  # longer than what is left around it
                assert left() == 30
            clock[0] += 20
            with limit(10):  # equal is fine
                assert left() == 10
        assert left() == 80
        with limit(500):
            assert left() == 80


def test_what_is_over(clock):
    work = Work(10)
    with active(work):
        with limit(5):
            clock[0] += 5
            with pytest.raises(httpx.ReadTimeout):  # only this call: the answer may go on
                left()
        assert left() == 5
        clock[0] += 5
        with pytest.raises(Stopped, match="timed out"):
            left()
    assert allowed(clock[0] + 1, httpx.ReadTimeout) == 1  # nothing outlives the answer


def test_no_general_error_handler_swallows_the_end_of_an_answer():
    assert not issubclass(Stopped, Exception)


def test_a_complete_answer_cannot_time_out_and_a_timed_out_one_cannot_complete(clock):
    done, late = Work(10), Work(10)
    assert done.complete_answer()
    clock[0] += 11
    assert not done.timed_out() and done.complete_answer()
    done.cancel()
    done.check_write()  # its client left: the answer is still stored
    with pytest.raises(Stopped):
        done.check()  # but nothing new is asked of a provider
    assert late.timed_out() and not late.complete_answer()
    with pytest.raises(Stopped):
        late.check_write()


def test_a_deadline_reaches_worker_threads_only_through_submit():
    work = Work(30)
    with ThreadPoolExecutor(1) as pool, active(work):
        assert submit(pool, deadlines._scope.get).result().work is work
        assert pool.submit(deadlines._scope.get).result() is None  # and the thread kept nothing

        def answer():
            with active(Work(30)), limit(10):
                pass

        pool.submit(answer).result()
        assert pool.submit(deadlines._scope.get).result() is None


def test_every_step_of_a_stream_works_for_its_answer_and_leaves_nothing_behind():
    seen = []

    def events():
        try:
            for i in range(2):
                seen.append(deadlines._scope.get().work)
                yield i
        finally:
            seen.append("closed")

    answer = api._Answer(type("Slot", (), {"release": lambda self: None})(), 30)
    answer.response(events())
    for _ in range(2):  # each step in another thread, as the response runs them
        thread = threading.Thread(target=contextvars.Context().run, args=(answer._step,))
        thread.start()
        thread.join()
    assert deadlines._scope.get() is None
    answer.give_up()
    assert seen == [answer.work, answer.work, "closed"]


# ── The tokenizer file ───────────────────────────────────────────────────────

@pytest.fixture
def tokenizer(monkeypatch):
    """tiktoken's loader, replaced; returns the list of loads."""
    monkeypatch.setattr(deadlines, "_tokenizers", set())
    monkeypatch.setattr(deadlines, "_tokenizer_retry_at", float("-inf"))
    loads = []

    def install(load):
        def encoding_for_model(model):
            loads.append(threading.current_thread())
            return load()
        monkeypatch.setattr(tiktoken, "encoding_for_model", encoding_for_model)
        return loads

    return install


def together(n, call):
    """`call` in n threads at once; what each returned or raised."""
    results, gate = [], threading.Barrier(n)

    def run():
        gate.wait()
        try:
            results.append(call())
        except Exception as e:
            results.append(e)

    threads = [threading.Thread(target=run) for _ in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    return results


def test_the_tokenizer_is_loaded_once_however_many_need_it(tokenizer):
    loads = tokenizer(lambda: time.sleep(0.2))
    assert together(20, lambda: deadlines.load_tokenizer("m")) == [None] * 20
    assert len(loads) == 1


def test_a_failing_tokenizer_load_is_not_repeated_at_once_and_starts_no_thread(tokenizer, clock):
    def fail():
        time.sleep(0.1)
        raise OSError("no network")

    loads, before = tokenizer(fail), threading.active_count()
    results = together(20, lambda: deadlines.load_tokenizer("m"))
    assert len(loads) == 1 and threading.active_count() == before
    assert sorted(type(r).__name__ for r in results) == ["OSError"] + ["TokenizerUnavailable"] * 19
    assert all(deadlines.is_timeout(r) for r in results if not isinstance(r, OSError) or isinstance(r, TimeoutError))
    clock[0] += deadlines.TOKENIZER_RETRY_S
    with pytest.raises(OSError, match="no network"):
        deadlines.load_tokenizer("m")
    assert len(loads) == 2 and loads[1] is threading.current_thread()


def test_waiting_for_someone_elses_load_ends_with_the_own_answer(tokenizer):
    release, loading = threading.Event(), threading.Event()
    tokenizer(lambda: loading.set() or release.wait(10))
    thread = threading.Thread(target=deadlines.load_tokenizer, args=("m",))
    thread.start()
    assert loading.wait(5)
    try:
        started = time.monotonic()
        with active(Work(0.3)), pytest.raises(Stopped):
            deadlines.load_tokenizer("m")
        assert time.monotonic() - started < 2
    finally:
        release.set()
        thread.join(10)


def test_the_download_itself_has_a_deadline_and_the_file_is_checked(monkeypatch, tmp_path):
    """Through tiktoken's own loader, from a loopback server."""
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    silent, good, wrong = FakeProvider(stall), FakeProvider(reply(200, b"ranks")), FakeProvider(reply(200, b"other"))
    digest = __import__("hashlib").sha256(b"ranks").hexdigest()
    try:
        started = time.monotonic()
        with limit(0.4), pytest.raises(Exception) as error:
            tiktoken.load.read_file_cached(silent.url + "/a", digest)
        assert deadlines.is_timeout(error.value) and time.monotonic() - started < 2
        with pytest.raises(ValueError, match="Hash mismatch"):
            tiktoken.load.read_file_cached(wrong.url + "/a", digest)
        for _ in range(2):
            assert tiktoken.load.read_file_cached(good.url + "/a", digest) == b"ranks"
        assert len(good.requests) == 1  # then from the cache folder
    finally:
        for server in (silent, good, wrong):
            server.close()


def test_an_error_with_an_odd_source_is_no_timeout():
    error = RuntimeError("x")
    error.source = "a text"
    assert not deadlines.is_timeout(error)


def test_embedding_loads_the_tokenizer_first(monkeypatch):
    from backend import vector_store

    def unavailable(model):
        raise deadlines.TokenizerUnavailable(model)

    monkeypatch.setattr(vector_store, "load_tokenizer", unavailable)
    for call in (lambda: vector_store.base_embeddings.embed_query("q"),
                 lambda: vector_store.base_embeddings.embed_documents(["d"])):
        with pytest.raises(deadlines.TokenizerUnavailable, match="text-embedding-3-small"):
            call()
