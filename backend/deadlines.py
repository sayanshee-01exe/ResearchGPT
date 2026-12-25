"""Deadlines, cancellation and retries for every call to a provider.

A read timeout only bounds silence: a server that keeps sending a byte now and
then holds a call open for ever. So the clients stay as they are and the
network connection under them gets a clock (bounded()): every wait on a socket
ends at the earliest of the silence limit, the call's own deadline and the
deadline of the answer it belongs to, and notices a cancelled answer within
POLL_S. The blocked call itself ends, in its own thread.

- Work: one chat or /btw answer, with one absolute deadline and one cancel flag.
- active(work): this thread works for it. limit(seconds): a shorter deadline
  inside; it can never outlast the one around it.
- Both live in a context variable. LangGraph copies the context into its worker
  threads; a plain executor does not, so use submit(). It also makes the answer
  own the helper: its slot is kept until the helper has really returned.

Not covered, because Python cannot interrupt them: DNS lookups, SQLite and file
calls, CPU-bound work. Nor cancelled at once: opening a connection (per address
tried) and then its TLS handshake, each at most PROVIDER_CONNECT_TIMEOUT_S and
never past the deadline. Ending a call here does not stop the provider: it may
finish, and bill, the request.
"""

import contextvars
import functools
import io
import math
import os
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpcore
import httpx
import openai
import requests
import tiktoken
import tiktoken.load
from httpcore._backends.sync import SyncStream, TLSinTLSStream
from requests.adapters import BaseAdapter, HTTPAdapter
from requests.utils import prepend_scheme_if_needed, select_proxy
from urllib3.response import HTTPResponse

from backend.checkpointer import env_number

CONNECT_TIMEOUT_S = env_number("PROVIDER_CONNECT_TIMEOUT_S", "5", minimum=0, maximum=60, above=True)
IDLE_TIMEOUT_S = env_number("PROVIDER_IDLE_TIMEOUT_S", "45", minimum=0, maximum=600, above=True)
CALL_DEADLINE_S = env_number("PROVIDER_CALL_DEADLINE_S", "90", minimum=0, maximum=600, above=True)
RETRIES = int(env_number("PROVIDER_RETRIES", "1", minimum=0, maximum=1, integer=True))

WEB_SEARCH_DEADLINE_S = 20
EMBEDDING_DEADLINE_S = 30
VECTOR_SEARCH_DEADLINE_S = 20
QDRANT_CALL_DEADLINE_S = 30
TOKENIZER_DEADLINE_S = 10
TOKENIZER_RETRY_S = 10

POLL_S = 0.25
RETRY_AFTER_MAX_S = 5.0
RETRY_BACKOFF_S = 0.5
WRITE_BYTES = 16384  # at most one TLS record

_now = time.monotonic  # patched in tests


# ── One answer's budget ──────────────────────────────────────────────────────

class Stopped(BaseException):
    """The answer this work belongs to is over. Not an Exception, so that no
    fallback ("the search failed, carry on without it") can swallow it."""


class TokenizerUnavailable(TimeoutError):
    """A timeout to everyone else: the search it belongs to never happened."""


class Work:
    def __init__(self, seconds: float):
        self._end = _now() + seconds
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._timed_out = False
        self._complete = False
        self._unbroken = self._interrupted = False
        self.reason: Any = None  # why it was interrupted; the first reason stays
        self._helpers: set[Future] = set()
        self._helpers_sealed = False
        self._helper_ended = threading.Condition(self._lock)

    def cancel(self) -> None:
        self._cancelled.set()

    def interrupt(self, reason: Any = None) -> bool:
        """cancel(), unless the answer is complete: False then. One decision
        with complete_answer() and unbroken(), so an answer is either complete
        or interrupted, and a protected step runs whole or not at all (the
        cancel then takes effect at its end). The reason is there before
        anyone can see the cancel, and never replaces an earlier end."""
        with self._lock:
            if self._complete:
                return False
            if self.reason is None and not self._timed_out:
                self.reason = reason
            self._interrupted = True
            if not self._unbroken:
                self._cancelled.set()
            return True

    @contextmanager
    def unbroken(self) -> Iterator[None]:
        with self._lock:
            if self.cancelled:
                raise Stopped("cancelled")
            self._unbroken = True
        try:
            yield
        finally:
            with self._lock:
                self._unbroken = False
                if self._interrupted:
                    self._cancelled.set()

    # ── helper threads ──

    def start_helper(self, executor: Executor, call: Callable[[], Any]) -> Future:
        """Owned from before the executor hears of it until it has returned or
        can never start; refused once the answer is cancelled or its clean-up
        has begun. The future is our own: an executor that fails to start a
        thread raises, and yet has queued the call and may still run it."""
        helper: Future = Future()

        def run() -> None:
            if not helper.set_running_or_notify_cancel():
                return  # dropped while it waited in the queue
            try:
                result = call()
            except BaseException as e:
                helper.set_exception(e)
            else:
                helper.set_result(result)

        with self._lock:
            if self._helpers_sealed or self.cancelled:
                raise Stopped("cancelled")
            self._helpers.add(helper)
        helper.add_done_callback(self._forget_helper)
        try:
            executor.submit(run)
        except BaseException:
            helper.cancel()  # does nothing if it runs all the same: then it stays owned
            raise
        return helper

    def _forget_helper(self, future: Future) -> None:
        with self._lock:
            self._helpers.discard(future)
            self._helper_ended.notify_all()

    def seal_helpers(self) -> None:
        """No new ones, and none that has not started yet."""
        with self._lock:
            self._helpers_sealed = True
            waiting = list(self._helpers)
        for future in waiting:
            future.cancel()

    def wait_helpers(self, timeout: float) -> bool:
        with self._lock:
            return self._helper_ended.wait_for(lambda: not self._helpers, timeout)

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def complete(self) -> bool:
        return self._complete

    def left(self) -> float:
        return math.inf if self._complete else self._end - _now()

    def timed_out(self) -> bool:
        """Latched: once anyone was told so, the answer can no longer complete."""
        with self._lock:
            if not self._complete and _now() >= self._end:
                self._timed_out = True
            return self._timed_out

    def complete_answer(self) -> bool:
        """The answer is written; only optional work is left, so the deadline
        no longer applies. False: it had already timed out or been cancelled."""
        with self._lock:
            self._complete = not (self._timed_out or self.cancelled)
            return self._complete

    def check(self) -> None:
        if self.cancelled:
            raise Stopped("cancelled")
        if self.timed_out():
            raise Stopped("timed out")

    def check_write(self) -> None:
        """Before a state-changing step: none for an answer that is over. A
        complete answer may still be stored after its client has left."""
        if not self._complete:
            self.check()


class _Scope:
    def __init__(self, work: Work | None, end: float, outer: "_Scope | None"):
        self.work, self.end, self.outer = work, end, outer

    def left(self) -> float:
        left = self.end - _now()
        if self.outer is not None:
            left = min(left, self.outer.left())
        return left if self.work is None else min(left, self.work.left())


_scope: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar("provider_deadline", default=None)


@contextmanager
def _entered(scope: _Scope | None) -> Iterator[None]:
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def active(work: Work):
    return _entered(_Scope(work, math.inf, None))


def _inner(seconds: float) -> _Scope:
    outer = _scope.get()
    return _Scope(outer.work if outer else None, _now() + seconds, outer)


def limit(seconds: float):
    return _entered(_inner(seconds))


def submit(executor: Executor, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
    """executor.submit, with the caller's deadline and cancel flag, as a helper
    its answer owns."""
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    work = _current_work()
    return executor.submit(call) if work is None else work.start_helper(executor, call)


def _current_work() -> Work | None:
    scope = _scope.get()
    return scope.work if scope is not None else None


def check() -> None:
    """Between the phases of a job: Stopped if it was cancelled."""
    work = _current_work()
    if work is not None:
        work.check()


def unbroken():
    """Work.unbroken() of the work this thread does, if it does any."""
    work = _current_work()
    return nullcontext() if work is None else work.unbroken()


def allowed(until: float, error: Callable[[str], BaseException]) -> float:
    """Seconds this thread may wait now: until `until` or any deadline around
    it. Raises Stopped when the whole answer is over, else `error`."""
    scope = _scope.get()
    if scope is not None and scope.work is not None:
        scope.work.check()
    left = until - _now()
    if scope is not None:
        left = min(left, scope.left())
    if left <= 0:
        raise error("the deadline has passed")
    return left


def pause(seconds: float) -> None:
    """A sleep that ends as soon as the answer does."""
    scope = _scope.get()
    until = _now() + seconds
    while (left := until - _now()) > 0:
        if scope is not None and scope.work is not None:
            scope.work.check()
        time.sleep(min(POLL_S, left))


def is_timeout(error: BaseException | None) -> bool:
    """Whether a client library's error comes from a timeout."""
    while error is not None:
        if isinstance(error, (TimeoutError, httpx.TimeoutException)):
            return True
        # qdrant-client keeps the original in .source; Tavily raises its own
        # TimeoutError, unrelated to Python's, while handling it.
        source = getattr(error, "source", None)
        error = source if isinstance(source, BaseException) else error.__cause__ or error.__context__
    return False


# ── The network connection ───────────────────────────────────────────────────

class _TunnelSocket:
    """The TLS connection to an HTTPS proxy, under a second TLS connection.
    httpcore waits there once per piece received, so a trickle has no end; here
    all waits after one settimeout() share it, and each is polled."""

    def __init__(self, inner: ssl.SSLSocket):
        self._inner, self._until, self._unsent = inner, math.inf, b""

    def settimeout(self, seconds: float) -> None:
        self._until = _now() + seconds

    def _polled(self, step: Callable[[Any], Any], argument: Any) -> Any:
        while True:
            self._inner.settimeout(min(POLL_S, allowed(self._until, TimeoutError)))
            try:
                return step(argument)
            except TimeoutError:
                pass

    def recv(self, max_bytes: int) -> bytes:
        return self._polled(self._inner.recv, max_bytes)

    def sendall(self, data: bytes) -> None:
        self._unsent += data  # kept when time runs out: a half-sent record would end the connection
        while self._unsent:
            self._unsent = self._unsent[self._polled(self._inner.send, self._unsent[:WRITE_BYTES]):]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _Stream(httpcore.NetworkStream):
    """A connection that outlives calls, so it stores no deadline: each wait
    asks for the one of the thread using it."""

    def __init__(self, inner: httpcore.NetworkStream):
        self._inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        quiet_until = _now() + (IDLE_TIMEOUT_S if timeout is None else timeout)
        while True:
            # Nothing is lost when a short wait ends empty: the data stays in
            # the socket, or in the TLS layer, for the next one.
            wait = min(POLL_S, allowed(quiet_until, httpcore.ReadTimeout))
            try:
                return self._inner.read(max_bytes, wait)
            except httpcore.ReadTimeout:
                pass

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        """httpcore's own write repeats its whole wait for every part, and an
        interrupted one leaves unknown how much went out. So this sends part
        by part itself. A send that times out has sent nothing; under TLS it
        may have begun a record, which repeating the same bytes completes."""
        quiet_for = IDLE_TIMEOUT_S if timeout is None else timeout
        if not isinstance(self._inner, SyncStream):  # over a _TunnelSocket, which polls
            for start in range(0, len(buffer), WRITE_BYTES):
                self._inner.write(buffer[start:start + WRITE_BYTES], quiet_for)
            return
        connection = self._inner.get_extra_info("socket")
        rest, quiet_until = memoryview(buffer), _now() + quiet_for
        while rest:
            connection.settimeout(min(POLL_S, allowed(quiet_until, httpcore.WriteTimeout)))
            try:
                rest = rest[connection.send(rest[:WRITE_BYTES]):]
            except TimeoutError:
                continue
            except OSError as e:
                raise httpcore.WriteError(str(e)) from e
            quiet_until = _now() + quiet_for

    def start_tls(self, ssl_context, server_hostname=None, timeout=None) -> httpcore.NetworkStream:
        try:
            left = allowed(_connect_until(timeout), httpcore.ConnectTimeout)
            connection = self._inner.get_extra_info("socket")
            if not isinstance(connection, ssl.SSLSocket):
                return _Stream(self._inner.start_tls(ssl_context, server_hostname, left))
            return _Stream(TLSinTLSStream(_TunnelSocket(connection), ssl_context, server_hostname, left))
        except BaseException as e:
            self.close()
            if isinstance(e, OSError):
                raise (httpcore.ConnectTimeout if isinstance(e, TimeoutError) else httpcore.ConnectError)(str(e)) from e
            raise

    def close(self) -> None:
        self._inner.close()

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


def _connect_until(timeout: float | None) -> float:
    return _now() + min(CONNECT_TIMEOUT_S, math.inf if timeout is None else timeout)


class _Backend(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend):
        self._inner = inner

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        allowed(math.inf, httpcore.ConnectTimeout)  # nothing starts for work that is over
        try:
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as e:
            raise httpcore.ConnectError(str(e)) from e
        error: Exception = httpcore.ConnectError("no address found")
        for *_, address in found:  # one at a time, or several slow ones would outlast the deadline
            try:
                left = allowed(_connect_until(timeout), httpcore.ConnectTimeout)
                return _Stream(self._inner.connect_tcp(address[0], port, left, local_address, socket_options))
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                error = e
        raise error

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        left = allowed(_connect_until(timeout), httpcore.ConnectTimeout)
        return _Stream(self._inner.connect_unix_socket(path, left, socket_options))


# ── One call, retries included ───────────────────────────────────────────────

class _Body(httpx.SyncByteStream):
    """A response body still read under its own call's deadline, although the
    call has returned."""

    def __init__(self, inner: Any, call: _Scope):
        self._inner, self._call = inner, call

    def __iter__(self) -> Iterator[bytes]:
        chunks = iter(self._inner)
        while True:
            with _entered(self._call):
                try:
                    chunk = next(chunks)
                except StopIteration:
                    return
            yield chunk

    def close(self) -> None:
        self._inner.close()


class _Transport(httpx.BaseTransport):
    """The only place that retries (the SDKs' own retries are off), and only
    before a response is handed on: nothing already streamed can be repeated.
    retries > 0 is for calls that change nothing at the provider: a request
    whose connection dropped may have been processed, and billed, already."""

    def __init__(self, inner: httpx.BaseTransport, call_s: float, retries: int):
        self._inner, self._call_s, self._retries = inner, call_s, retries

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        call = _inner(self._call_s)  # one deadline for every attempt
        with _entered(call):
            for attempt in range(self._retries + 1):
                last = attempt == self._retries
                try:
                    response = self._send(request)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.WriteError,
                        httpx.RemoteProtocolError):  # not a silent provider: that wait is spent
                    wait = RETRY_BACKOFF_S
                    if last or wait >= call.left():
                        raise
                else:
                    wait = None if last else retry_wait(response)
                    if wait is None or wait >= call.left():
                        return httpx.Response(response.status_code, headers=response.headers,
                                              stream=_Body(response.stream, call), extensions=response.extensions)
                    response.close()
                pause(wait)
        raise AssertionError("unreachable")

    def _send(self, request: httpx.Request) -> httpx.Response:
        timeout = request.extensions.get("timeout") or {}
        pool = timeout.get("pool")
        pool_until = _now() + (IDLE_TIMEOUT_S if pool is None else pool)
        while True:
            left = allowed(pool_until, httpx.PoolTimeout)
            request.extensions = {**request.extensions, "timeout": {**timeout, "pool": min(POLL_S, left)}}
            try:
                response = self._inner.handle_request(request)
            except httpx.PoolTimeout:
                continue  # no connection was free, so nothing was sent
            if not isinstance(response.extensions.get("network_stream"), _Stream):
                response.close()
                raise RuntimeError("a provider call bypassed its deadline: unsupported httpx or httpcore version")
            return response

    def close(self) -> None:
        self._inner.close()


def retry_wait(response: httpx.Response) -> float | None:
    """Seconds before trying again, or None: not a throttled or failing
    provider, one that says not to, or one that asks for too long a wait."""
    if response.status_code != 429 and response.status_code < 500:
        return None
    if response.headers.get("x-should-retry") == "false":
        return None
    value = response.headers.get("retry-after", "").strip()
    if not value:
        return RETRY_BACKOFF_S
    try:
        wait = float(value)
    except ValueError:
        try:
            at = parsedate_to_datetime(value)
            wait = (at.replace(tzinfo=at.tzinfo or UTC) - datetime.now(UTC)).total_seconds()
        except (ValueError, OverflowError):
            return None
    return max(0.0, wait) if wait <= RETRY_AFTER_MAX_S else None  # NaN is refused too


# ── Clients ──────────────────────────────────────────────────────────────────

def _bounded_transport(transport: httpx.BaseTransport, call_s: float, retries: int) -> _Transport:
    """httpx offers no public way to give a transport another network backend
    (its `_pool`, httpcore's `_network_backend`). A version without them stops
    startup: an unbounded transport is never used instead."""
    pool = getattr(transport, "_pool", None)
    backend = getattr(pool, "_network_backend", None)
    if not isinstance(pool, httpcore.ConnectionPool) or not isinstance(backend, httpcore.NetworkBackend):
        raise RuntimeError("provider deadlines cannot be installed: unsupported httpx or httpcore version")
    pool._network_backend = _Backend(backend)
    pool.create_connection = _closed_on_failure(pool.create_connection)
    return _Transport(transport, call_s, retries)


def _closed_on_failure(create: Callable[..., Any]) -> Callable[..., Any]:
    """httpcore keeps a proxy tunnel whose TLS handshake failed in its pool for
    good, as busy: enough of them and no call gets a connection any more."""
    def create_connection(origin):
        connection = create(origin)
        handle = connection.handle_request

        def handle_request(request):
            try:
                return handle(request)
            except httpcore.ConnectionNotAvailable:  # another request has it
                raise
            except BaseException:
                connection.close()
                raise

        connection.handle_request = handle_request
        return connection

    return create_connection


def bounded(client: httpx.Client, call_s: float, retries: int = 0) -> httpx.Client:
    """Put deadlines under a client its library has built, which keeps its TLS
    checks, redirects, pool and proxies (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY,
    NO_PROXY) exactly as they were."""
    if not 0 < call_s <= 600:  # NaN too
        raise RuntimeError(f"a provider call deadline must be above 0 and at most 600 s, not {call_s}")
    client._transport = _bounded_transport(client._transport, call_s, retries)
    client._mounts = {pattern: None if t is None else _bounded_transport(t, call_s, retries)
                      for pattern, t in client._mounts.items()}
    return client


def openai_options(call_s: float = CALL_DEADLINE_S, retries: int = RETRIES) -> dict[str, Any]:
    """Arguments for ChatOpenAI and OpenAIEmbeddings."""
    timeout = min(IDLE_TIMEOUT_S, call_s)  # of silence; connecting is limited by _connect_until
    # OPENAI_PROXY is langchain-openai's own setting; it refuses it next to a client.
    client = openai.DefaultHttpxClient(timeout=timeout, proxy=os.environ.get("OPENAI_PROXY") or None)
    return {"http_client": bounded(client, call_s, retries), "timeout": timeout, "max_retries": 0,
            "openai_proxy": None}


def bounded_qdrant(client: Any) -> Any:
    """No retries here: this one client also writes. qdrant-client builds its
    http client itself, and given a transport it would ignore the proxies."""
    api = getattr(getattr(getattr(client, "_client", None), "openapi_client", None), "client", None)
    if not isinstance(getattr(api, "_client", None), httpx.Client):
        raise RuntimeError("provider deadlines cannot be installed: unsupported qdrant-client version")
    bounded(api._client, QDRANT_CALL_DEADLINE_S)
    return client


class _Adapter(BaseAdapter):
    """requests (Tavily's client) on the same connections. requests still
    chooses the proxy and follows the redirects. The body is read whole."""

    def __init__(self, call_s: float):
        super().__init__()
        self._call_s = call_s
        self._clients: dict[Any, httpx.Client] = {}
        self._lock = threading.Lock()

    def _client(self, proxy: str | None, verify: Any) -> httpx.Client:
        if not verify:
            raise ValueError("TLS certificate checks cannot be turned off")
        with self._lock:
            if (proxy, verify) not in self._clients:
                if verify is True:
                    context = httpx.create_ssl_context(trust_env=False)
                else:  # REQUESTS_CA_BUNDLE
                    context = ssl.create_default_context(
                        **{"capath" if os.path.isdir(verify) else "cafile": verify})
                self._clients[proxy, verify] = bounded(
                    httpx.Client(proxy=proxy, verify=context, trust_env=False), self._call_s)
            return self._clients[proxy, verify]

    def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        if cert:
            raise ValueError("client certificates are not supported")
        if isinstance(timeout, tuple):
            timeout = httpx.Timeout(timeout[1], connect=timeout[0])
        proxy = select_proxy(request.url, proxies)
        client = self._client(prepend_scheme_if_needed(proxy, "http") if proxy else None, verify)
        try:
            sent = client.build_request(request.method, request.url, content=request.body, timeout=timeout)
            sent.headers = httpx.Headers({"Host": sent.headers["Host"], **request.headers})
            answer = client.send(sent, stream=True)
            try:
                body = b"".join(answer.iter_raw())
            finally:
                answer.close()
        except httpx.TimeoutException as e:
            raise requests.exceptions.ReadTimeout(e, request=request) from e
        except httpx.TransportError as e:
            raise requests.exceptions.ConnectionError(e, request=request) from e
        raw = HTTPResponse(io.BytesIO(body), headers=answer.headers.multi_items(), status=answer.status_code,
                           preload_content=False)
        return HTTPAdapter().build_response(request, raw)

    def close(self) -> None:
        """Closing one session must not close the connections others share."""


_web_search = _Adapter(WEB_SEARCH_DEADLINE_S)
_downloads = _Adapter(TOKENIZER_DEADLINE_S)


def _session(adapter: _Adapter) -> requests.Session:
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def web_search_session() -> requests.Session:
    """For TavilyClient; the connections are shared, the session is not."""
    return _session(_web_search)


# ── The tokenizer file ───────────────────────────────────────────────────────
# tiktoken reads it from its cache folder (TIKTOKEN_CACHE_DIR) or, when it is
# not there, downloads it, with no timeout. Here the download runs under a
# deadline in the thread that needs it, one at a time: no worker thread, so
# none to leak or to stop at shutdown. Parsing the file is CPU work (about a
# second) that no deadline interrupts.

_tokenizer_lock = threading.Lock()
_tokenizers: set[str] = set()
_tokenizer_retry_at = -math.inf


def _read_file(path: str) -> bytes:
    if not path.startswith(("http://", "https://")):
        raise ValueError("the tokenizer file must come over http(s)")
    response = _session(_downloads).get(path)
    response.raise_for_status()
    return response.content  # tiktoken checks its hash


if getattr(getattr(tiktoken.load, "read_file_cached", None), "__globals__", {}).get("read_file") is None:
    raise RuntimeError("the tokenizer download cannot be given a deadline: unsupported tiktoken version")
tiktoken.load.read_file = _read_file


def load_tokenizer(model: str) -> None:
    """Have tiktoken's encoding for `model` in memory. Callers wait for a load
    under way within their own deadline; after a failure everyone fails at
    once for TOKENIZER_RETRY_S instead of queueing for one more try each."""
    global _tokenizer_retry_at
    if model in _tokenizers:
        return
    until = _now() + TOKENIZER_DEADLINE_S
    while not _tokenizer_lock.acquire(timeout=min(POLL_S, allowed(until, httpx.ReadTimeout))):
        pass
    try:
        if model in _tokenizers:
            return
        if _now() < _tokenizer_retry_at:
            raise TokenizerUnavailable("the tokenizer file could not be loaded a moment ago")
        try:
            with limit(TOKENIZER_DEADLINE_S):
                try:
                    tiktoken.encoding_for_model(model)
                except KeyError:
                    tiktoken.get_encoding("cl100k_base")  # what langchain-openai falls back to
        except Exception:
            _tokenizer_retry_at = _now() + TOKENIZER_RETRY_S
            raise
        _tokenizers.add(model)
    finally:
        _tokenizer_lock.release()
