"""Deadlines, cancellation, retries, TLS and proxies of the provider clients,
over real loopback sockets (tests/fake_provider.py). A limit is short here; the
upper bounds leave room for a slow machine and are not promises."""

import json
import shutil
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpcore
import httpx
import openai
import pytest
import requests
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from tavily import TavilyClient

from backend import deadlines
from backend.deadlines import Stopped, Work, active, bounded, bounded_qdrant, is_timeout, limit, openai_options
from tests.fake_provider import ANSWER, BROKEN, SSE, FakeProvider, TunnelProxy, drip, drop, reply, slowly, stall, token

SOON = 1.5  # seconds: "ended by the 0.4 s limit", not by luck or a longer one
PROXY_VARIABLES = [n for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY") for n in (name, name.lower())]


@pytest.fixture(autouse=True)
def no_proxy_from_the_shell(monkeypatch):
    for name in [*PROXY_VARIABLES, "OPENAI_PROXY", "TAVILY_HTTP_PROXY", "TAVILY_HTTPS_PROXY",
                 "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("urllib.request.getproxies", lambda: __import__("urllib.request").request.getproxies_environment())


@pytest.fixture
def provider():
    made = []

    def make(*replies, **options):
        made.append(FakeProvider(*replies, **options))
        return made[-1]

    yield make
    for one in made:
        one.close()


@pytest.fixture(scope="module", autouse=True)
def warm():
    """The first call of each kind imports a lot, which is no provider's time."""
    with pytest.MonkeyPatch.context() as patch:
        for name in PROXY_VARIABLES:
            patch.delenv(name, raising=False)
        server = FakeProvider(reply(500))
        for call in CALLS.values():
            with pytest.raises(Exception):
                call(server)
        server.close()


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    """A throwaway certificate for 127.0.0.1 only."""
    if shutil.which("openssl") is None:
        pytest.skip("needs the openssl command to make a test certificate")
    folder = tmp_path_factory.mktemp("tls")
    cert, key = str(folder / "c.pem"), str(folder / "k.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                    "-days", "2", "-subj", "/CN=test", "-addext", "subjectAltName=IP:127.0.0.1"],
                   check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return cert, context


def chat_model(server, call_s=30, retries=0):
    return ChatOpenAI(model="m", base_url=server.url + "/v1", api_key="sk-test", **openai_options(call_s, retries))


def web_search(server):
    return TavilyClient(api_key="tvly-test", api_base_url=server.url, session=deadlines.web_search_session())


def qdrant(server):
    return bounded_qdrant(QdrantClient(url=server.url, api_key="q", timeout=30, check_compatibility=False))


def read_stream(model):
    return [chunk.content for chunk in model.stream("hi")]


CALLS = {
    "model": lambda server: chat_model(server).invoke("hi"),
    "model stream": lambda server: read_stream(chat_model(server)),
    "web search": lambda server: web_search(server).search("q"),
    "qdrant": lambda server: qdrant(server).collection_exists("c"),
}


@contextmanager
def ends_within(seconds, at_least=0.0):
    started = time.monotonic()
    yield
    took = time.monotonic() - started
    assert at_least <= took < seconds, f"took {took:.2f} s"


@contextmanager
def cancelled_during_the_call(work, server):
    """Cancels once the call has reached the server; it must end soon after."""
    at = []

    def cancel():
        while not server.requests and not (server.connections and not server.read_requests):
            time.sleep(0.005)
        time.sleep(0.2)
        at.append(time.monotonic())
        work.cancel()

    thread = threading.Thread(target=cancel)
    thread.start()
    yield
    ended = time.monotonic()
    thread.join(10)
    assert 0 <= ended - at[0] < 1, f"ended {ended - at[0]:.2f} s after the cancel"


# ── A provider that never finishes ───────────────────────────────────────────

@pytest.mark.parametrize("how", BROKEN)
@pytest.mark.parametrize("call", CALLS)
def test_a_limit_ends_a_call_whatever_the_provider_sends(provider, call, how):
    server = provider(BROKEN[how])
    with ends_within(SOON, at_least=0.35), limit(0.4), pytest.raises(Exception) as error:
        CALLS[call](server)
    assert is_timeout(error.value), repr(error.value)
    assert server.connections == 1


@pytest.mark.parametrize("how", BROKEN)
@pytest.mark.parametrize("call", CALLS)
def test_cancelling_the_answer_ends_a_call_whatever_the_provider_sends(provider, call, how):
    server, work = provider(BROKEN[how]), Work(30)
    with cancelled_during_the_call(work, server), active(work), pytest.raises(Stopped, match="cancelled"):
        CALLS[call](server)


@pytest.mark.parametrize("make", [
    lambda server: chat_model(server, call_s=0.4).invoke("hi"),
    lambda server: read_stream(chat_model(server, call_s=0.4)),
], ids=["whole", "stream"])
def test_a_call_outside_any_answer_still_has_its_own_deadline(provider, make):
    """Background memory: nobody waits for it, so nothing else would end it."""
    with ends_within(SOON, at_least=0.35), pytest.raises(Exception) as error:
        make(provider(BROKEN["endless tokens"]))
    assert is_timeout(error.value)


def test_silence_ends_a_call_before_its_deadline(provider, monkeypatch):
    monkeypatch.setattr(deadlines, "IDLE_TIMEOUT_S", 0.4)
    server = provider(stall)
    with ends_within(SOON, at_least=0.35), pytest.raises(openai.APITimeoutError):
        chat_model(server, retries=1).invoke("hi")
    assert len(server.requests) == 1  # that wait is spent: not asked again


@pytest.mark.parametrize("tls", [False, True], ids=["http", "https"])
def test_an_answer_slower_than_the_poll_arrives_whole(provider, certificate, monkeypatch, tls):
    """Short waits that end empty lose nothing, also inside a TLS record."""
    cert, context = certificate
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    monkeypatch.setattr(deadlines, "POLL_S", 0.03)
    server = provider(slowly(ANSWER, 0.15), tls=context if tls else None)
    assert chat_model(server).invoke("hi").content == "hello"
    [request] = server.requests
    assert b"Authorization: Bearer sk-test" in request
    assert json.loads(request.partition(b"\r\n\r\n")[2])["messages"] == [{"role": "user", "content": "hi"}]


# ── Sending, connecting, waiting for a connection ────────────────────────────

BIG = "x" * 20_000_000  # more than the socket buffers of both ends


@pytest.mark.parametrize("tls", [False, True], ids=["http", "https"])
@pytest.mark.parametrize("ended_by", ["limit", "cancel"])
def test_a_provider_that_stops_reading_the_request(provider, certificate, monkeypatch, tls, ended_by):
    cert, context = certificate
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    server = provider(ANSWER, read_requests=False, tls=context if tls else None)
    model = chat_model(server)
    work = Work(30)
    if ended_by == "limit":
        with ends_within(3), limit(0.6), pytest.raises(openai.APITimeoutError):
            model.invoke(BIG)
    else:
        with cancelled_during_the_call(work, server), active(work), pytest.raises(Stopped):
            model.invoke(BIG)


@pytest.mark.parametrize("tls", [False, True], ids=["http", "https"])
def test_a_slowly_read_request_arrives_unchanged(provider, certificate, monkeypatch, tls):
    """Many sends time out half way; none may be repeated or skipped."""
    cert, context = certificate
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    monkeypatch.setattr(deadlines, "POLL_S", 0.002)
    real = FakeProvider.read_one

    class Slow:
        def __init__(self, connection):
            self.connection, self.reads = connection, 0

        def recv(self, size):
            self.reads += 1
            if self.reads % 40 == 0:
                time.sleep(0.01)
            return self.connection.recv(size)

    monkeypatch.setattr(FakeProvider, "read_one", staticmethod(lambda connection: real(Slow(connection))))
    server = provider(ANSWER, tls=context if tls else None)
    text = "".join(f"{i:07d}" for i in range(1_000_000))
    assert chat_model(server, call_s=20).invoke(text).content == "hello"
    assert json.loads(server.requests[0].partition(b"\r\n\r\n")[2])["messages"][0]["content"] == text


def test_a_tls_handshake_that_never_finishes_ends_by_the_connect_timeout(provider, monkeypatch):
    monkeypatch.setattr(deadlines, "CONNECT_TIMEOUT_S", 0.4)
    server = provider(ANSWER, read_requests=False)  # accepts, then says nothing
    server.url = server.url.replace("http:", "https:")
    with ends_within(SOON, at_least=0.35), pytest.raises(openai.APITimeoutError):
        chat_model(server).invoke("hi")


def test_every_address_of_a_host_shares_the_deadline(monkeypatch):
    tried = []

    class Unreachable(httpcore.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            tried.append((host, round(timeout, 3)))
            clock[0] += timeout
            raise httpcore.ConnectTimeout("no answer")

    clock = [0.0]
    monkeypatch.setattr(deadlines, "_now", lambda: clock[0])
    monkeypatch.setattr(deadlines.socket, "getaddrinfo",
                        lambda *a, **k: [(0, 0, 0, "", (f"192.0.2.{i}", 443)) for i in range(9)])
    with limit(12), pytest.raises(httpcore.ConnectTimeout):
        deadlines._Backend(Unreachable()).connect_tcp("provider.test", 443, timeout=60)
    assert tried == [("192.0.2.0", 5), ("192.0.2.1", 5), ("192.0.2.2", 2)]


@pytest.mark.parametrize("ended_by", ["limit", "cancel"])
def test_waiting_for_a_free_connection_is_part_of_the_deadline(provider, ended_by):
    server = provider(BROKEN["endless tokens"])
    client = deadlines.bounded(httpx.Client(limits=httpx.Limits(max_connections=1), timeout=30), 30)
    work = Work(30)
    with client.stream("GET", server.url):  # the only connection
        if ended_by == "limit":
            with ends_within(SOON, at_least=0.35), limit(0.4), pytest.raises(httpx.PoolTimeout):
                client.get(server.url)
        else:
            with cancelled_during_the_call(work, server), active(work), pytest.raises(Stopped):
                client.get(server.url)
    assert server.connections == 1


# ── Who a deadline belongs to ────────────────────────────────────────────────

def test_a_reused_connection_does_not_keep_the_last_requests_deadline(provider):
    server = provider(ANSWER)
    model = chat_model(server)
    for work in (Work(0.3), Work(30)):
        with active(work):
            assert model.invoke("hi").content == "hello"
        time.sleep(0.35)  # past the first answer's deadline, on its connection
    assert model.invoke("hi").content == "hello"
    assert server.connections == 1 and len(server.requests) == 3


def test_a_connection_with_an_unfinished_answer_is_never_used_again(provider):
    server = provider(drip(SSE, token("OLD")), ANSWER)
    with bounded(httpx.Client(timeout=30), 30) as client:
        work = Work(30)
        with cancelled_during_the_call(work, server), active(work), pytest.raises(Stopped):
            client.get(server.url)
        answer = client.get(server.url)
        assert answer.json()["choices"][0]["message"]["content"] == "hello" and server.connections == 2


@pytest.mark.parametrize("over", ["expired", "cancelled"])
@pytest.mark.parametrize("call", CALLS)
def test_nothing_new_is_sent_for_an_answer_that_is_over(provider, call, over):
    server, work = provider(ANSWER), Work(0 if over == "expired" else 30)
    if over == "cancelled":
        work.cancel()
    with active(work), pytest.raises(Stopped):
        CALLS[call](server)
    assert server.connections == 0


def test_one_answer_ending_leaves_another_on_the_same_client_alone(provider):
    server = provider(slowly(ANSWER, 0.3))
    model, first, second, seen = chat_model(server), Work(30), Work(30), {}

    def ask(name, work):
        try:
            with active(work):
                seen[name] = model.invoke("hi").content
        except Stopped as e:
            seen[name] = str(e)

    threads = [threading.Thread(target=ask, args=a) for a in (("first", first), ("second", second))]
    for thread in threads:
        thread.start()
    time.sleep(0.2)
    first.cancel()
    for thread in threads:
        thread.join(10)
    assert seen == {"first": "cancelled", "second": "hello"}


def test_a_stream_read_in_another_thread_keeps_its_calls_deadline(provider):
    stream = chat_model(provider(BROKEN["endless tokens"]), call_s=0.6).stream("hi")
    assert next(stream).content == "a"
    seen = []

    def read():
        try:
            list(stream)
        except Exception as e:
            seen.append(e)

    with ends_within(SOON):
        thread = threading.Thread(target=read)
        thread.start()
        thread.join(10)
    assert is_timeout(seen[0])


# ── Retries ──────────────────────────────────────────────────────────────────

@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr(deadlines, "RETRY_BACKOFF_S", 0.01)


@pytest.mark.parametrize("first", [
    reply(429, b"{}", "Retry-After: 0"), reply(500), reply(503), drop(), drop(b"HTTP/1.1 200 OK\r\nX-A")],
    ids=["throttled", "500", "503", "dropped", "dropped in the headers"])
def test_a_failed_attempt_is_repeated_once(provider, no_backoff, first):
    server = provider(first, ANSWER)
    assert chat_model(server, retries=1).invoke("hi").content == "hello"
    assert len(server.requests) == 2 and server.requests[0] == server.requests[1]


@pytest.mark.parametrize("failure", [reply(429, b"{}", "Retry-After: 0"), reply(500), drop()],
                         ids=["throttled", "500", "dropped"])
def test_there_are_never_more_than_two_attempts(provider, no_backoff, failure):
    """The SDK's own retries (2 by default) would multiply these."""
    server = provider(failure)
    with pytest.raises(openai.APIError):
        chat_model(server, retries=1).invoke("hi")
    assert len(server.requests) == 2


@pytest.mark.parametrize("answer", [
    reply(400), reply(404), reply(503, b"{}", "x-should-retry: false"), reply(429, b"{}", "Retry-After: 6"),
    reply(429, b"{}", "Retry-After: soon"), reply(429, b"{}", "Retry-After: nan"), stall],
    ids=["400", "404", "told not to", "asks for too long", "nonsense", "nan", "silent"])
def test_not_repeated(provider, no_backoff, answer):
    server = provider(answer)
    with ends_within(SOON), pytest.raises(openai.OpenAIError):
        chat_model(server, call_s=0.4, retries=1).invoke("hi")
    assert len(server.requests) == 1


def test_a_stream_that_breaks_after_its_first_token_is_not_repeated(provider, no_backoff):
    server, seen = provider(drop(SSE + token("Hello"))), []
    with pytest.raises(Exception):
        for chunk in chat_model(server, retries=1).stream("hi"):
            seen.append(chunk.content)
    assert seen == ["Hello"] and len(server.requests) == 1


def test_both_attempts_share_one_deadline(provider, no_backoff):
    server = provider(slowly(reply(500), 0.2), stall)  # complete after 0.6 s
    with ends_within(SOON, at_least=0.95), pytest.raises(openai.APITimeoutError):
        chat_model(server, call_s=1, retries=1).invoke("hi")
    assert len(server.requests) == 2


def test_no_wait_that_would_outlast_the_deadline(provider):
    server = provider(reply(429, b"{}", "Retry-After: 4"))
    with ends_within(SOON), limit(3), pytest.raises(openai.RateLimitError):
        chat_model(server, retries=1).invoke("hi")
    assert len(server.requests) == 1


def test_cancelling_ends_the_wait_before_a_retry(provider):
    server, work = provider(reply(429, b"{}", "Retry-After: 4")), Work(30)
    with cancelled_during_the_call(work, server), active(work), pytest.raises(Stopped):
        chat_model(server, retries=1).invoke("hi")
    assert len(server.requests) == 1


@pytest.mark.parametrize("failure", [reply(500), drop()], ids=["500", "dropped"])
def test_a_qdrant_write_is_never_repeated_by_the_transport(provider, no_backoff, failure):
    """Whether the first one was applied is unknown."""
    server = provider(failure)
    with pytest.raises(Exception):
        qdrant(server).upsert("c", [PointStruct(id=1, vector=[0.1])])
    assert len(server.requests) == 1


def retry_after(value):
    return deadlines.retry_wait(httpx.Response(429, headers={} if value is None else {"Retry-After": value}))


def test_retry_after_formats():
    assert retry_after("5") == 5 and retry_after("0.5") == 0.5 and retry_after("-3") == 0
    assert retry_after("5.1") is None and retry_after("inf") is None and retry_after("nan") is None
    assert retry_after(None) == deadlines.RETRY_BACKOFF_S
    now = datetime.now(UTC)
    assert 1 < retry_after(format_datetime(now + timedelta(seconds=4), usegmt=True)) <= 4
    assert retry_after(format_datetime(now - timedelta(hours=1), usegmt=True)) == 0
    assert retry_after(format_datetime(now + timedelta(minutes=2), usegmt=True)) is None
    assert retry_after("Wed, 99 Foo 2026 00:00:00 GMT") is None


# ── TLS, proxies, versions ───────────────────────────────────────────────────

def https_calls(server):
    return {"httpx": lambda: chat_model(server).invoke("hi"), "requests": lambda: web_search(server).search("q")}


@pytest.mark.parametrize("client", ["httpx", "requests"])
def test_certificates_and_host_names_are_checked(provider, certificate, monkeypatch, client):
    cert, context = certificate
    server = provider(reply(200, b'{"results": []}') if client == "requests" else ANSWER, tls=context)
    with pytest.raises((openai.APIConnectionError, requests.exceptions.ConnectionError)) as unknown:
        https_calls(server)[client]()
    assert "CERTIFICATE_VERIFY_FAILED" in repr(unknown.value) + repr(unknown.value.__cause__)
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", cert)
    https_calls(server)[client]()
    server.url = server.url.replace("127.0.0.1", "localhost")  # the certificate names the address only
    with pytest.raises((openai.APIConnectionError, requests.exceptions.ConnectionError)) as other_name:
        https_calls(server)[client]()
    assert "mismatch" in repr(other_name.value) + repr(other_name.value.__cause__)
    assert len(server.requests) == 1


@pytest.mark.parametrize("client", ["model", "web search", "qdrant"])
@pytest.mark.parametrize("variable", ["HTTP_PROXY", "ALL_PROXY"])
def test_a_configured_proxy_is_used_and_has_deadlines(provider, monkeypatch, client, variable):
    proxy, direct = provider(stall), provider(ANSWER)
    # requests reads HTTP_PROXY in lower case only; both forms are common.
    monkeypatch.setenv(variable.lower(), proxy.url)
    with ends_within(SOON), limit(0.4), pytest.raises(Exception) as error:
        CALLS[client](direct)
    assert is_timeout(error.value)
    assert proxy.requests[0].split()[1].startswith(direct.url.encode()) and direct.connections == 0
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with limit(5):
        try:
            CALLS[client](direct)
        except Exception:
            pass  # the wrong kind of answer for some; only the route matters
    assert direct.connections == 1 and len(proxy.requests) == 1


def test_https_through_a_proxy_is_a_tunnel_with_deadlines(provider, monkeypatch):
    proxy = provider(stall)
    monkeypatch.setenv("https_proxy", proxy.url)
    with ends_within(SOON), limit(0.4), pytest.raises(openai.APITimeoutError):
        chat_model(type("Server", (), {"url": "https://provider.test"})).invoke("hi")
    assert proxy.requests[0].startswith(b"CONNECT provider.test:443 ")
    assert b"sk-test" not in proxy.requests[0]


@pytest.fixture(params=["http", "https"])
def through(request, certificate, provider):
    """through(proxy options, client options): (client, its proxy, the target), over a tunnel."""
    cert, context = certificate
    opened = []

    def make(*replies, limits=httpx.Limits(), **options):
        proxy = TunnelProxy(tls=context if request.param == "https" else None, **options)
        trusted = ssl.create_default_context(cafile=cert)
        client = bounded(httpx.Client(timeout=30, verify=trusted, limits=limits, trust_env=False, proxy=httpx.Proxy(
            proxy.url, ssl_context=trusted if request.param == "https" else None)), 30)
        opened.extend([proxy, client])
        return client, proxy, provider(*(replies or [ANSWER]), tls=context)

    yield make
    for one in opened:
        one.close()


def test_a_tunnel_delivers_everything_whole_when_records_are_split_across_polls(through, monkeypatch):
    monkeypatch.setattr(deadlines, "POLL_S", 0.02)
    body = bytes(range(256)) * 16
    client, proxy, target = through(reply(200, body), size=1500, pause=0.05)
    sent = bytes(range(255, -1, -1)) * 1024
    for _ in range(2):  # the second one on the same connection
        assert client.post(target.url, content=sent).content == body
    assert [request.partition(b"\r\n\r\n")[2] for request in target.requests] == [sent, sent]
    assert proxy.connections == target.connections == 1


@pytest.mark.parametrize("ended_by", ["limit", "cancel"])
def test_a_trickle_through_a_tunnel_ends_with_the_deadline(through, ended_by):
    """Never silent for long, and no TLS record ever complete."""
    client, proxy, target = through(size=1, pause=0.05)
    if ended_by == "limit":
        with ends_within(SOON, at_least=0.35), limit(0.4), pytest.raises(httpx.TimeoutException):
            client.get(target.url)
    else:
        work = Work(30)
        with ends_within(SOON), active(work), pytest.raises(BaseException) as error:
            threading.Timer(0.3, work.cancel).start()
            with limit(1):  # a plain TLS handshake ends by its own time, not at once
                client.get(target.url)
        assert isinstance(error.value, (Stopped, httpx.TimeoutException))
    assert proxy.connections == 1


def test_a_proxy_that_stops_reading_ends_with_the_deadline(through):
    client, _, target = through(reads=False)
    with ends_within(SOON, at_least=0.35), limit(0.5), pytest.raises(httpx.WriteTimeout):
        client.post(target.url, content=b"x" * 30_000_000)


def test_a_failed_tunnel_gives_its_place_in_the_pool_back(through):
    client, proxy, target = through(relays=False, limits=httpx.Limits(max_connections=1))
    with limit(0.4), pytest.raises(httpx.ConnectTimeout):
        client.get(target.url)
    proxy.relays = True
    with limit(5):
        assert client.get(target.url).status_code == 200


def test_certificates_are_checked_inside_a_tunnel(through, monkeypatch):
    client, _, target = through()
    monkeypatch.setattr(target, "url", target.url.replace("127.0.0.1", "localhost"))  # not in the certificate
    with pytest.raises(httpx.ConnectError, match="(?i)certificate|hostname"):
        client.get(target.url)
    assert target.requests == []


@pytest.mark.parametrize("variable, call", [("OPENAI_PROXY", "model"), ("TAVILY_HTTP_PROXY", "web search")])
def test_the_libraries_own_proxy_settings_still_work(provider, monkeypatch, variable, call):
    proxy, direct = provider(stall), provider(ANSWER)
    monkeypatch.setenv(variable, proxy.url)
    with limit(0.4), pytest.raises(Exception):
        CALLS[call](direct)
    assert len(proxy.requests) == 1 and direct.connections == 0


def test_turning_certificate_checks_off_is_refused(provider):
    with pytest.raises(ValueError, match="cannot be turned off"):
        deadlines.web_search_session().get(provider(ANSWER).url, verify=False)


def test_closing_one_search_session_leaves_the_others_working(provider):
    server = provider(ANSWER)
    with deadlines.web_search_session() as session:
        session.get(server.url)
    assert deadlines.web_search_session().get(server.url).status_code == 200


def test_redirects_are_followed_as_before(provider):
    target = provider(ANSWER)
    for call in (lambda s: chat_model(s).invoke("hi"), lambda s: web_search(s).search("q")):
        call(provider(reply(307, b"", f"Location: {target.url}/moved")))
    assert [r.split()[1] for r in target.requests] == [b"/moved"] * 2


@pytest.mark.parametrize("call", ["model", "web search"])
def test_a_redirect_to_another_host_does_not_get_the_key(provider, call):
    other = provider(ANSWER)
    server = provider(reply(307, b"", f"Location: {other.url.replace('127.0.0.1', 'localhost')}/x"))
    try:
        CALLS[call](server)
    except Exception:
        pass  # the wrong kind of answer for one; only the headers matter
    assert b"Authorization: Bearer" in server.requests[0] or b"authorization: Bearer" in server.requests[0]
    assert len(other.requests) == 1 and b"uthorization" not in other.requests[0]


def test_an_unknown_library_version_stops_startup():
    class Other(httpx.BaseTransport):
        pass

    with pytest.raises(RuntimeError, match="unsupported httpx"):
        deadlines.bounded(httpx.Client(transport=Other()), 5)
    with pytest.raises(RuntimeError, match="unsupported qdrant-client"):
        bounded_qdrant(QdrantClient(location=":memory:"))


def test_a_call_that_would_bypass_the_clock_fails(provider):
    client = deadlines.bounded(httpx.Client(), 5)
    client._transport._inner._pool._network_backend = httpcore.SyncBackend()
    with pytest.raises(RuntimeError, match="bypassed its deadline"):
        client.get(provider(ANSWER).url)


def test_every_client_of_the_app_is_bounded():
    from backend import api, btw_handler, context, rag_graph, vector_store
    from backend.guardrails import input_guard
    from backend.memory import consolidate, validate, vectors

    read_only = deadlines.RETRIES
    models = [(rag_graph.llm, 90, read_only), (btw_handler.llm, 90, read_only), (api._rename_llm, 90, read_only),
              (consolidate.memory_llm, 90, read_only), (validate.validator_llm, 60, read_only),
              (input_guard.guard_llm, 3, 0), (context.summary_llm, 6, 0)]
    embedders = [(vector_store.base_embeddings, 30, read_only),
                 (vectors.recall_embeddings.underlying_embeddings, 2, 0),
                 (vectors.consolidation_embeddings.underlying_embeddings, 30, read_only)]
    for client, call_s, retries in models + embedders:
        assert isinstance(client, (ChatOpenAI, OpenAIEmbeddings)) and client.max_retries == 0
        sdk = client.root_client if isinstance(client, ChatOpenAI) else client.client._client
        transport = sdk._client._transport
        assert (transport._call_s, transport._retries, sdk.max_retries) == (call_s, retries, 0)
        assert isinstance(transport._inner._pool._network_backend, deadlines._Backend)
    transport = vector_store.qdrant_client._client.openapi_client.client._client._transport
    assert (transport._call_s, transport._retries) == (30, 0)
    session = TavilyClient(api_key="t", session=deadlines.web_search_session()).session
    assert session.get_adapter("https://api.tavily.com")._call_s == 20


def test_messages_still_reach_the_model_through_langchain(provider):
    assert chat_model(provider(ANSWER)).invoke([HumanMessage("hi")]).usage_metadata["total_tokens"] == 2
