"""The admission middleware by itself: scripted ASGI messages in, a stub app
behind it, limits of a few bytes and a clock the test moves."""

import re
from pathlib import Path

import anyio
import pytest

from backend import api
from backend.auth import make_token
from backend.guardrails import admission, auth_throttle, ratelimit

LOGIN, BTW = "/api/auth/login", "/api/btw"
UPLOAD = "/api/sessions/s1/documents/files"
HANG, LEAVE = "hang", "leave"


class Connection:
    """One request. `script` is what receive() gives, in order: bytes, HANG,
    LEAVE (the client goes), an exception, or a function to call first. The
    last bytes end the body unless `ends` is False."""

    def __init__(self, path, *script, token=None, headers=(), method="POST", address="203.0.113.9",
                 ends=True, spec="2.3", http="1.1", announced=True, on_send=lambda message: None):
        self.script, self.ends, self.on_send = list(script), ends, on_send
        self.reads, self.starts, self.body, self.finished = 0, [], b"", 0
        headers = [(k.lower().encode(), v.encode("latin-1")) for k, v in headers]
        if token:
            headers.append((b"authorization", f"Bearer {token}".encode()))
        if script and announced and not any(k in (b"content-length", b"transfer-encoding") for k, _ in headers):
            headers.append((b"transfer-encoding", b"chunked"))
        self.scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": http,
                      "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
                      "query_string": b"", "root_path": "", "headers": headers,
                      "client": address and (address, 5000), "server": ("testserver", 80)}

    async def receive(self):
        while self.script and callable(self.script[0]) and not isinstance(self.script[0], type):
            self.script.pop(0)()
        item = self.script.pop(0) if self.script else HANG if self.reads or not self.ends else b""
        if isinstance(item, Exception):
            raise item
        if item is HANG:
            await anyio.sleep_forever()
        if item is LEAVE:
            return {"type": "http.disconnect"}
        self.reads += 1
        return {"type": "http.request", "body": item, "more_body": bool(self.script) or not self.ends}

    async def send(self, message):
        if message["type"] == "http.response.start":
            self.starts.append(message["status"])
            self.headers = {k.decode().lower(): v.decode() for k, v in message["headers"]}
        else:
            self.body += message.get("body", b"")
            self.finished += not message.get("more_body", False)
        self.on_send(message)

    def through(self, app):
        async def main():
            with anyio.fail_after(10):
                await app(self.scope, self.receive, self.send)

        anyio.run(main)
        assert len(self.starts) == self.finished <= 1, "more than one response"
        return self

    @property
    def status(self):
        return self.starts[0] if self.starts else None


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now

    def passes(self, seconds):
        def step():
            self.now += seconds
        return step


class Stub:
    """The app behind the middleware: reads the whole body, answers 200."""

    def __init__(self):
        self.bodies, self.clock, self.during = [], Clock(), lambda: None
        self.app = admission.Admission(self.inner, self.clock)

    async def inner(self, scope, receive, send):
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                raise admission.ClientDisconnect()
            body, more = body + message["body"], message["more_body"]
        self.bodies.append(body)
        self.during()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def __call__(self, *args, **kwargs):
        connection = Connection(*args, **kwargs)
        connection.scope["app"] = api.app
        connection.through(self.app)
        assert places() == 0, "a place was kept"
        return connection


def places():
    return admission.users_json.held() + admission.anonymous_json.held() + admission.uploads.held()


@pytest.fixture
def stub(monkeypatch):
    for name in ("AUTH_KB", "CHAT_KB", "JSON_KB"):
        monkeypatch.setattr(admission, name, 1)
    monkeypatch.setitem(admission.RULES, "/api/sessions/{session_id}/documents/files",
                        admission.Rule(lambda: 2048, upload=True))
    return Stub()


@pytest.fixture
def token():
    return make_token("u1")


def size(n):
    return [("content-length", str(n))]


# ── Settings and routes ──────────────────────────────────────────────────────

def test_the_defaults_are_the_documented_ones():
    documented = dict(re.findall(r"^(BODY_\w+)=(\d+)$", Path(".env.example").read_text(encoding="utf-8"), re.M))
    source = dict(re.findall(r'_setting\("(BODY_\w+)", "(\d+)"', Path(admission.__file__).read_text(encoding="utf-8")))
    assert documented == source == {
        "BODY_MAX_AUTH_KB": "16", "BODY_MAX_CHAT_KB": "256", "BODY_MAX_JSON_KB": "64",
        "BODY_REQUESTS_PER_MIN": "300", "BODY_JSON_PER_KEY": "5", "BODY_JSON_USERS": "20",
        "BODY_JSON_ANONYMOUS": "20", "BODY_UPLOADS_PER_USER": "2", "BODY_UPLOADS_TOTAL": "4",
        "BODY_IDLE_TIMEOUT_S": "15", "BODY_JSON_DEADLINE_S": "30", "BODY_UPLOAD_DEADLINE_S": "600"}
    assert admission.RULES["/api/sessions/{session_id}/documents/files"].limit() == 126 * 1024 * 1024


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", "inf", "many", "1000000"])
def test_a_setting_that_is_no_limit_stops_the_start(monkeypatch, value):
    monkeypatch.setenv("BODY_IDLE_TIMEOUT_S", value)
    with pytest.raises(RuntimeError, match="BODY_IDLE_TIMEOUT_S"):
        admission._setting("BODY_IDLE_TIMEOUT_S", "15", 600)


def test_every_route_that_takes_a_body_has_a_rule():
    takes_body = {path for path, methods in api.app.openapi()["paths"].items()
                  if any("requestBody" in operation for operation in methods.values())}
    assert takes_body == set(admission.RULES)


# ── Size ─────────────────────────────────────────────────────────────────────

ROUTES = [(LOGIN, 1024), (BTW, 1024), ("/api/sessions/s1/chat", 1024), ("/api/sessions/s1/documents/urls", 1024),
          (UPLOAD, 2048), ("/api/not-a-route", 1024)]


@pytest.mark.parametrize("path, limit", ROUTES)
@pytest.mark.parametrize("declared", [True, False])
def test_the_limit_is_exact(stub, token, path, limit, declared):
    body = b"x" * limit
    fits = stub(path, body[:600], body[600:], token=token, headers=size(limit) if declared else ())
    assert fits.status == 200 and stub.bodies == [body]
    over = stub(path, body, b"x", token=token, headers=size(limit + 1) if declared else ())
    assert over.status == 413 and stub.bodies == [body]
    assert over.reads == (0 if declared else 2)
    assert over.headers["connection"] == "close"


def test_an_endless_body_is_not_collected_past_the_limit(stub, token):
    for path in (LOGIN, UPLOAD):
        connection = stub(path, *[b"x" * 512] * 50, token=token)
        assert connection.status == 413 and connection.reads <= 5


@pytest.mark.parametrize("lengths", [["5", "5"], ["5", "6"], ["5, 5"], ["-1"], ["+5"], ["5.0"], ["0x5"], [""], ["²"]])
def test_an_invalid_or_repeated_length_is_refused_unread(stub, lengths):
    connection = stub(LOGIN, b"12345", headers=[("content-length", n) for n in lengths])
    assert (connection.status, connection.reads, stub.bodies) == (400, 0, [])


def test_a_length_next_to_chunked_or_of_absurd_size_is_refused_unread(stub):
    both = stub(LOGIN, b"12345", headers=[*size(5), ("transfer-encoding", "chunked")])
    assert (both.status, both.reads) == (400, 0)
    huge = stub(LOGIN, b"12345", headers=size("9" * 5000))
    assert (huge.status, huge.reads) == (413, 0)


@pytest.mark.parametrize("path", [LOGIN, UPLOAD])
@pytest.mark.parametrize("declared", [4, 6])
def test_a_length_that_is_not_the_bodys_is_refused(stub, token, path, declared):
    connection = stub(path, b"123", b"45", token=token, headers=size(declared))
    assert connection.status == 400 and stub.bodies == []


@pytest.mark.parametrize("encoding, status", [
    ("gzip", 415), ("br", 415), ("identity, gzip", 415), ("anything", 415), ("identity", 200), ("Identity", 200)])
def test_only_plain_bodies_are_accepted(stub, encoding, status):
    connection = stub(LOGIN, b"12345", headers=[("content-encoding", encoding)])
    assert connection.status == status and connection.reads == (status == 200)


@pytest.mark.parametrize("path", [LOGIN, UPLOAD, "/api/not-a-route"])
def test_a_body_no_header_announces_is_counted_too(stub, token, path):
    assert stub(path, b"x" * 512, b"x" * 512, token=token, announced=False).status == 200
    assert stub.bodies == [b"x" * 1024]
    assert stub(path, *[b"x" * 512] * 5, token=token, announced=False).status == 413


def test_a_missing_length_and_an_empty_body_are_fine(stub):
    assert stub(LOGIN, b"{", b"}").status == 200
    assert stub(LOGIN).status == 200
    assert stub.bodies == [b"{}", b""]


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
def test_other_methods_get_the_smallest_limit(stub, method):
    assert stub(LOGIN, b"x" * 1025, method=method).status == 413
    assert stub(LOGIN, method=method).status == 200


# ── Time ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [LOGIN, UPLOAD])
@pytest.mark.parametrize("setting", ["IDLE_S", "JSON_DEADLINE_S"])
def test_a_body_that_stops_coming_is_given_up(stub, token, monkeypatch, path, setting):
    monkeypatch.setattr(admission, setting, 0.05)
    if setting != "IDLE_S":
        monkeypatch.setattr(admission, "UPLOAD_DEADLINE_S", 0.05)
    connection = stub(path, b"123", HANG, token=token)
    assert connection.status == 408 and stub.bodies == []
    assert connection.headers["connection"] == "close"


@pytest.mark.parametrize("path, polls", [(LOGIN, 3), (UPLOAD, 60)])
def test_a_trickle_does_not_extend_the_deadline(stub, token, path, polls):
    trickle = [x for _ in range(polls * 2) for x in (stub.clock.passes(10), b"x")]
    connection = stub(path, *trickle, token=token)
    assert connection.status == 408 and connection.reads == polls


@pytest.mark.parametrize("path, limit", [(LOGIN, 30), (UPLOAD, 600)])
@pytest.mark.parametrize("last_wait, status", [(9.999, 200), (10, 408)])
def test_the_deadline_is_exact(stub, token, path, limit, last_wait, status):
    steady = [x for _ in range(limit // 10 - 1) for x in (stub.clock.passes(10), b"x")]
    connection = stub(path, *steady, stub.clock.passes(last_wait), b"x", b"end", token=token)
    assert connection.status == status and len(stub.bodies) == (status == 200)


@pytest.mark.parametrize("last_wait, status", [(4.999, 200), (5, 408)])
def test_the_silence_limit_is_exact(stub, last_wait, status):
    quiet = [stub.clock.passes(10), b"", stub.clock.passes(last_wait), b""]
    assert stub(LOGIN, b"1", *quiet, b"end").status == status


def test_empty_messages_are_not_activity(stub, token):
    for path in (LOGIN, UPLOAD):
        connection = stub(path, b"1", *[x for _ in range(9) for x in (stub.clock.passes(5), b"")], token=token)
        assert connection.status == 408 and connection.reads == 4


def test_a_slow_but_steady_body_arrives(stub):
    assert stub(LOGIN, stub.clock.passes(14), b"1", stub.clock.passes(14), b"2").status == 200


def test_the_clock_stops_with_the_body(stub, monkeypatch):
    monkeypatch.setattr(admission, "IDLE_S", 0.05)

    async def slow_answer(scope, receive, send):
        await receive()
        with anyio.move_on_after(0.2):  # what a stream does while it runs: wait for the client to leave
            await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body"})

    stub.app.app = slow_answer
    assert stub(LOGIN, b"1").status == 200


# ── Leaving ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [LOGIN, UPLOAD])
def test_a_client_that_leaves_gets_no_answer_and_keeps_no_place(stub, token, path):
    connection = stub(path, b"123", LEAVE, token=token)
    assert connection.starts == [] and stub.bodies == []


@pytest.mark.parametrize("path", [LOGIN, UPLOAD])
def test_a_failing_or_cancelled_receive_keeps_no_place(stub, token, path):
    connection = Connection(path, b"123", RuntimeError("broken"), token=token)
    connection.scope["app"] = api.app
    with pytest.raises(RuntimeError):
        connection.through(stub.app)
    assert places() == 0

    async def cancelled():
        waiting = Connection(path, b"123", HANG, token=token)
        waiting.scope["app"] = api.app
        with anyio.move_on_after(0.05):
            await stub.app(waiting.scope, waiting.receive, waiting.send)
        assert waiting.starts == [] and places() == 0

    anyio.run(cancelled)


# ── Who is counted, and how often ────────────────────────────────────────────

BAD_REQUESTS = [
    dict(path=LOGIN, script=[b"{bad"]),
    dict(path=LOGIN, script=[b"1"], headers=[("content-length", "x")]),
    dict(path=LOGIN, script=[b"1"], headers=[("content-encoding", "gzip")]),
    dict(path=LOGIN, script=[b"1"], headers=[("content-length", "9999")]),
    dict(path=BTW, script=[b"1"], token="not.a.token"),
    dict(path=UPLOAD, script=[b"1"]),
]


@pytest.mark.parametrize("request_", BAD_REQUESTS)
def test_requests_refused_for_any_reason_count(stub, monkeypatch, request_):
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 3)
    request_ = dict(request_)
    path, script = request_.pop("path"), request_.pop("script")
    answers = [stub(path, *script, **request_) for _ in range(5)]
    assert 429 not in [a.status for a in answers[:3]]
    assert [a.status for a in answers[3:]] == [429, 429]
    assert answers[4].reads == 0 and int(answers[4].headers["retry-after"]) > 0
    assert stub(path, *script, address="203.0.113.10", **request_).status != 429


def test_refused_requests_do_not_prolong_the_refusal(stub, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(ratelimit.address_requests, "clock", clock)
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 2)
    codes = []
    for _ in range(13):
        codes.append(stub(BTW, b"1", token="bad").status)
        clock.now += 5
    assert codes == [401, 401] + [429] * 10 + [401]  # a minute after the first


def test_a_forged_token_never_counts_against_the_user_it_names(stub, token, monkeypatch):
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 2)
    head, claims, signature = token.split(".")
    forged = f"{head}.{claims}.{signature[::-1]}"
    assert [stub(BTW, b"1", token=forged).status for _ in range(3)] == [401, 401, 429]
    assert [stub(BTW, b"1", token=token).status for _ in range(3)] == [200, 200, 429]


def test_the_address_comes_from_a_trusted_proxy_only(stub, monkeypatch):
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 1)
    claims = [[("x-real-ip", f"198.51.100.{i}")] for i in range(3)]
    assert [stub(LOGIN, b"1", headers=h).status for h in claims] == [200, 429, 429]
    ratelimit.reset_all()
    proxies, header = auth_throttle.proxy_settings("203.0.113.9", "X-Real-IP")
    monkeypatch.setattr(auth_throttle, "TRUSTED_PROXIES", proxies)
    monkeypatch.setattr(auth_throttle, "CLIENT_IP_HEADER", header)
    assert [stub(LOGIN, b"1", headers=h).status for h in [*claims, claims[0]]] == [200, 200, 200, 429]


def test_an_unknown_address_is_refused_never_unlimited(stub, token):
    for request_ in (dict(path=LOGIN), dict(path=BTW), dict(path=BTW, token="bad")):
        connection = stub(request_.pop("path"), b"1", address=None, **request_)
        assert (connection.status, connection.reads) == (503, 0)
    assert stub(BTW, b"1", address=None, token=token).status == 200  # held to the user instead


def test_a_full_table_refuses_new_addresses_and_forgets_no_active_one(stub, token, monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_KEYS", 2)
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 1)
    addresses = ["203.0.113.1", "203.0.113.2", *[f"198.51.100.{i}" for i in range(20)]]
    codes = [stub(LOGIN, b"1", address=a).status for a in addresses]
    assert codes == [200, 200] + [503] * 20
    assert stub(LOGIN, b"1", address=addresses[0]).status == 429
    assert len(ratelimit.address_requests._events) == 2
    assert stub(BTW, b"1", token=token).status == 200  # users have their own table


# ── Places ───────────────────────────────────────────────────────────────────

def test_anonymous_and_logged_in_requests_have_separate_places(stub, token, monkeypatch):
    monkeypatch.setattr(admission, "JSON_ANONYMOUS", 2)
    monkeypatch.setattr(admission, "JSON_USERS", 1)

    def fill(pool, count):
        return [pool.enter(f"other{i}", 1, 99) for i in range(count)]

    def ask(path, **kwargs):  # unlike stub(), with places held by others
        connection = Connection(path, b"1", **kwargs)
        connection.scope["app"] = api.app
        return connection.through(stub.app)

    anonymous = fill(admission.anonymous_json, 2)
    full = ask(LOGIN)
    assert (full.status, full.reads) == (503, 0) and full.headers["retry-after"] == "5"
    assert ask(BTW, token=token).status == 200
    [p.leave() for p in anonymous]
    users = fill(admission.users_json, 1)
    assert ask(BTW, token=token).status == 503 and ask(LOGIN).status == 200
    [p.leave() for p in users]


@pytest.mark.parametrize("path, pool, per_key", [
    (LOGIN, "anonymous_json", "JSON_PER_KEY"), (BTW, "users_json", "JSON_PER_KEY"),
    (UPLOAD, "uploads", "UPLOADS_PER_USER")])
def test_one_client_cannot_take_every_place(stub, token, monkeypatch, path, pool, per_key):
    monkeypatch.setattr(admission, per_key, 1)
    second = Connection(path, b"2", token=token)
    second.scope["app"] = api.app

    async def inner(scope, receive, send):
        assert getattr(admission, pool).held() == 1
        await stub.app(second.scope, second.receive, second.send)  # while the first is being handled
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body"})

    stub.app.app = inner
    assert stub(path, b"1", token=token).status == 200
    assert (second.status, second.reads) == (429, 0) and "retry-after" in second.headers


def test_a_place_is_given_back_once():
    pool = admission.Pool()
    first, second = pool.enter("a", 5, 5), pool.enter("a", 5, 5)
    first.leave(), first.leave()
    assert pool.held() == 1
    second.leave()
    assert pool.held() == 0 and not pool._held


# ── What a refusal says ──────────────────────────────────────────────────────

def test_connection_close_is_for_http_1_and_unread_bodies_only(stub):
    assert "connection" not in stub(LOGIN, b"1").headers
    assert stub(LOGIN, b"1", headers=size("x")).headers["connection"] == "close"
    assert "connection" not in stub(LOGIN, b"1", headers=size("x"), http="2").headers


def test_a_refusal_quotes_nothing_the_client_sent(stub, caplog):
    secret = "sk-FAKEfake0123"
    for headers in (size(secret), [("content-encoding", secret)], [("authorization", f"Bearer {secret}")]):
        for path in (LOGIN, BTW):
            connection = stub(path, *[secret.encode() * 40] * 3, headers=headers)
            shown = connection.body.decode() + str(connection.headers) + caplog.text
            assert connection.status >= 400 and secret.lower() not in shown.lower()
