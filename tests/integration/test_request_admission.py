"""Request bodies against the real app: what is refused before a byte is read,
what an upload leaves behind, when places come back, and that streams still
stream. The last part goes over real sockets, with both of uvicorn's parsers."""

import datetime
import json
import os
import socket
import threading
import time
from tempfile import SpooledTemporaryFile

import anyio
import pytest
import uvicorn
from langchain_core.documents import Document
from starlette import formparsers
from starlette.requests import Request
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

from backend import guardrails, lifecycle
from backend.auth import make_token
from backend.guardrails import admission, ratelimit, uploads
from tests.integration.test_stream_security import FakeGraph, env, own_secret, post  # noqa: F401
from tests.unit.test_admission import HANG, LEAVE, Connection, places, size

LOGIN = "/api/auth/login"
ADA = {"email": "ada@example.com", "password": "hunter2-password"}
MULTIPART = [("content-type", "multipart/form-data; boundary=B")]


def part(content=b"text", name="files", filename="a.txt"):
    file = f'; filename="{filename}"' if filename else ""
    return f'--B\r\nContent-Disposition: form-data; name="{name}"{file}\r\n\r\n'.encode() + content + b"\r\n"


END = b"--B--\r\n"


@pytest.fixture
def app(env, monkeypatch):  # noqa: F811
    """env, plus: what was ingested, every temporary file, and send()."""
    api, env.ingested, env.files = env.api, [], []

    class Recorded(SpooledTemporaryFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            env.files.append(self)

    def load(source):
        env.ingested.append((admission.uploads.held(), admission.users_json.held()))
        return [Document(page_content="x", metadata={"title": "t"})]

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", Recorded)
    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 1)  # so really on disk
    for name in ("load_document", "load_webpage", "load_arxiv"):
        monkeypatch.setattr(api, name, load)
    monkeypatch.setattr(api, "add_paper", lambda docs, session_id: env.ingested.append("embedded"))
    monkeypatch.setattr(api, "count_chunks", lambda session_id: 0)
    env.token = env.headers["Authorization"].split()[1]
    env.chat, env.upload = f"/api/sessions/{env.sid}/chat", f"/api/sessions/{env.sid}/documents/files"

    def send(path, *script, headers=(), **kwargs):
        kwargs.setdefault("token", env.token)
        kind = MULTIPART if path.endswith("/files") else [("content-type", "application/json")]
        connection = Connection(path, *script, headers=[*kind, *headers], **kwargs).through(api.app)
        assert places() == 0
        assert all(f.closed for f in env.files), "a temporary file was left open"
        return connection

    env.send = send
    return env


def forbid(monkeypatch, target, name):
    def reached(*args, **kwargs):
        raise AssertionError(f"{name} was reached")

    monkeypatch.setattr(target, name, reached)


# ── Refused before parsing ───────────────────────────────────────────────────

@pytest.mark.parametrize("path", [LOGIN, "/api/auth/signup"])
def test_an_oversized_anonymous_body_is_never_parsed(app, monkeypatch, path):
    forbid(monkeypatch, Request, "json")
    forbid(monkeypatch, app.api.users, "authenticate")
    big = json.dumps(ADA | {"name": "x" * 16384}).encode()
    assert app.send(path, big, token=None, headers=size(len(big))).status == 413
    chunked = app.send(path, *[big[i:i + 4096] for i in range(0, len(big), 4096)], token=None)
    assert (chunked.status, json.loads(chunked.body)) == (413, {"detail": "Request too large: at most 16 KB"})


@pytest.mark.parametrize("which", ["chat", "/api/btw"])
def test_an_oversized_question_takes_no_slot(app, monkeypatch, which):
    path = app.chat if which == "chat" else which
    forbid(monkeypatch, app.api, "chat_rate_limit")
    big = json.dumps({"message": "x" * 256 * 1024}).encode()
    assert app.send(path, big).status == 413
    for unusable in (b"{bad", b"{}", b'{"message": 5}'):  # nor does one that is no question
        assert app.send(path, unusable).status == 422


@pytest.mark.parametrize("which", ["chat", "/api/btw", "upload"])
def test_without_a_valid_login_nothing_is_read(app, which):
    path = {"chat": app.chat, "upload": app.upload}.get(which, which)
    expired = make_token(app.user_id, datetime.timedelta(seconds=-1))
    for token in (None, "bad", expired, app.token[:-3] + "abc"):
        connection = app.send(path, b"x" * 100, token=token)
        assert (connection.status, connection.reads) == (401, 0)
        assert connection.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("why, status", [
    ("deleted account", 401), ("someone else's chat", 404), ("hourly limit", 429), ("restarting", 503),
    ("damaged accounts", 503)])
def test_an_upload_that_is_not_allowed_is_not_read(app, monkeypatch, why, status):
    path, kwargs = app.upload, {}
    if why == "deleted account":
        kwargs["token"] = make_token("nobody")
    elif why == "someone else's chat":
        path = "/api/sessions/not-mine/documents/files"
    elif why == "hourly limit":
        monkeypatch.setattr(guardrails, "RATE_INGEST_PER_HOUR", 0)
    elif why == "restarting":
        lifecycle.running.drain()
    else:
        app.api.users.USERS_FILE.write_text("{broken", encoding="utf-8")
    connection = app.send(path, part(), END, **kwargs)
    assert (connection.status, connection.reads, app.files, app.ingested) == (status, 0, [], [])


@pytest.mark.parametrize("spelling", ["{}/", "/{}", "{}//", "{}/.", "{}%2F", "{};a=b"])
@pytest.mark.parametrize("built_frontend", [False, True])
def test_no_other_spelling_of_a_path_gets_round_the_rules(app, monkeypatch, tmp_path, spelling, built_frontend):
    if built_frontend:  # mounted at "/" in the Docker image, where it takes every path left over
        catch_all = Mount("/", StaticFiles(directory=tmp_path, html=True))
        monkeypatch.setattr(app.api.app.router, "routes", [*app.api.app.router.routes, catch_all])
    forbid(monkeypatch, app.api.users, "authenticate")
    forbid(monkeypatch, app.api, "chat_rate_limit")
    for path in (LOGIN, app.chat, "/api/btw", app.upload):
        connection = app.send(spelling.format(path), json.dumps(ADA).encode(), token=None)
        assert connection.status in (307, 401, 404, 405) and connection.reads == 0
    assert app.send(LOGIN, b"{}", method="PUT").status == 405


# ── Uploads ──────────────────────────────────────────────────────────────────

def test_an_upload_holds_its_place_until_its_files_are_closed(app, monkeypatch):
    open_files, leave = [], admission.Place.leave
    monkeypatch.setattr(admission.Place, "leave", lambda self: (
        open_files.append(sum(not f.closed for f in app.files)), leave(self)))
    connection = app.send(app.upload, part(), part(name="other"), part(b"v", "note", None), part(filename="b.txt"), END)
    assert connection.status == 200 and [r["status"] for r in json.loads(connection.body)] == ["ok", "ok"]
    assert app.ingested == [(1, 0), "embedded"] * 2 and len(app.files) == 3
    assert open_files == [0]


def limit_total(monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_MB", 0.001)
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_FILES", 1)


BROKEN = {  # case: (script, status)
    "too large in total": ([part(b"x" * 60_000)] * 19, 413),
    "too many files": ([part()] * 21 + [END], 400),
    "too many fields": ([part()] + [part(b"v", "n", None)] * 11 + [END], 400),
    "field too large": ([part(), part(b"v" * 1025, "n", None), END], 400),
    "endless part header": ([part(), b"--B\r\nX: " + b"a" * 9000], 400),
    "not multipart": ([part(), b"garbage" * 9, END], 400),
    "cut short": ([part(), part()[:-9]], 400),
    "no files": ([part(b"v", "n", None), END], 422),
    "stalls": ([part(), HANG], 408),
    "client leaves": ([part(), LEAVE], None),
}


@pytest.mark.parametrize("case", BROKEN)
def test_a_refused_upload_ingests_nothing_and_leaves_no_file(app, monkeypatch, case):
    script, status = BROKEN[case]
    if case == "too large in total":
        limit_total(monkeypatch)
    monkeypatch.setattr(admission, "IDLE_S", 0.1)
    connection = app.send(app.upload, *script)  # checks the files and the places
    assert connection.status == status and app.ingested == []
    assert bool(app.files) == (case != "no files")
    assert b"garbage" not in connection.body and b"a.txt" not in connection.body
    assert len(ratelimit.ingest_window._events[app.user_id]) == 1  # it counts all the same


def test_refused_uploads_do_not_pile_up(app, monkeypatch):
    monkeypatch.setattr(guardrails, "RATE_INGEST_PER_HOUR", 100)
    monkeypatch.setattr(admission, "IDLE_S", 0.01)
    refused = [script for case, (script, _) in BROKEN.items() if case != "too large in total"]
    counts = []
    for _ in range(5):
        for script in refused:
            app.send(app.upload, *script)
        counts.append(len(os.listdir("/dev/fd")))
    assert counts[-1] == counts[0] and app.ingested == []


@pytest.mark.parametrize("how", ["cancelled", "receive fails"])
def test_an_interrupted_upload_leaves_no_file(app, how):
    async def main():
        script = [part(), HANG if how == "cancelled" else OSError("connection lost")]
        connection = Connection(app.upload, *script, token=app.token, headers=MULTIPART)
        with anyio.move_on_after(0.5):
            await app.api.app(connection.scope, connection.receive, connection.send)

    try:
        anyio.run(main)
    except OSError:
        assert how == "receive fails"
    assert app.files and all(f.closed for f in app.files)
    assert app.ingested == [] and places() == 0


def test_the_file_limits_are_as_before(app, monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_MB", 0.001)
    results = json.loads(app.send(app.upload, part(b"x" * 1049), *[part()] * 5, END).body)
    assert [r.get("code") for r in results] == [413, None, None, None, None, 422]
    assert uploads.MAX_FILE_PARTS == 20


# ── Places: kept through parsing, given back before the slow part ────────────

@pytest.fixture
def parsing(monkeypatch):
    held, real = [], Request.json

    async def json_(self):
        held.append((admission.users_json.held(), admission.anonymous_json.held()))
        return await real(self)

    monkeypatch.setattr(Request, "json", json_)
    return held


@pytest.mark.parametrize("which", ["chat", "/api/btw", "urls", "arxiv"])
def test_a_place_is_held_while_parsing_and_not_while_answering(app, monkeypatch, parsing, which):
    answering, requests, real = [], [], admission.parsed

    def parsed(request):
        assert request._body and admission.users_json.held() == 1
        real(request)
        requests.append(request)

    def answer(*args, **kwargs):
        answering.append((admission.users_json.held(), requests[0]._body, requests[0]._json))
        yield "An answer."

    monkeypatch.setattr(admission, "parsed", parsed)
    monkeypatch.setattr(app.api, "handle_btw", answer)
    stream = FakeGraph.stream
    monkeypatch.setattr(app.graph, "stream", lambda *a, **k: (next(answer()), (yield from stream(app.graph, *a, **k))))
    path = {"chat": app.chat, "/api/btw": which}.get(which, f"/api/sessions/{app.sid}/documents/{which}")
    body = {"urls": {"urls": ["https://example.com"]}, "arxiv": {"query": "1706.03762"}}.get(which, {"message": "hi"})
    connection = app.send(path, json.dumps(body).encode())
    assert connection.status == 200 and parsing == [(1, 0)] and len(requests) == 1
    assert connection.reads == 1  # dropping the raw body causes no second read
    assert answering == [(0, b"", None)] if which in ("chat", "/api/btw") else app.ingested[0] == (0, 0)


def test_a_login_holds_its_place_through_the_password_check(app, monkeypatch, parsing):
    held, real = [], app.api.users.authenticate
    monkeypatch.setattr(app.api.users, "authenticate", lambda *a: held.append(admission.anonymous_json.held()) or real(*a))
    assert app.send(LOGIN, json.dumps(ADA).encode(), token=None).status == 200
    assert parsing == [(0, 1)] and held == [1]


# ── Streams and CORS ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("which", ["chat", "/api/btw"])
def test_an_answer_is_sent_piece_by_piece(app, monkeypatch, which, spec):
    order = []

    def pieces(*args, **kwargs):
        for word in ("one ", "two ", "three "):
            order.append(f"made {word}")
            yield word

    def graph_stream(*args, **kwargs):
        for word in pieces():
            yield from FakeGraph.stream(type("G", (), {"pieces": [word]})(), None, None)

    def sent(message):
        text = message.get("body", b"").decode()
        order.extend(f"sent {word}" for word in ("one ", "two ", "three ") if f'"content": "{word}' in text)

    monkeypatch.setattr(app.api, "handle_btw", pieces)
    monkeypatch.setattr(app.graph, "stream", graph_stream)
    connection = app.send(app.chat if which == "chat" else which, b'{"message": "hi"}', spec=spec, on_send=sent)
    assert connection.body.count(b'"type": "done"') == 1 and b'"error"' not in connection.body
    # Redaction may hold a piece back by one; collecting the answer would hold all.
    assert order.index("sent one ") < order.index("made three "), order


def test_cors_covers_refusals_and_preflights_are_never_limited(app, monkeypatch):
    origin = {"Origin": "http://localhost:5173"}
    refused = app.client.post(LOGIN, content=b"x" * 20_000, headers=origin)
    assert refused.status_code == 413 and refused.headers["access-control-allow-origin"] == origin["Origin"]
    monkeypatch.setattr(admission, "REQUESTS_PER_MIN", 1)
    ask = origin | {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"}
    assert [app.client.options(app.upload, headers=ask).status_code for _ in range(4)] == [200] * 4


# ── Real sockets ─────────────────────────────────────────────────────────────

@pytest.fixture(params=["h11", "httptools"])
def talk(app, request, monkeypatch):
    monkeypatch.setattr(admission, "IDLE_S", 0.4)
    monkeypatch.setattr(admission, "JSON_DEADLINE_S", 0.8)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app.api.app, http=request.param, lifespan="off", log_level="error",
                                           proxy_headers=False))
    thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    def talk(path, *pieces, headers=(), every=0.0, leave=False):
        lines = [f"POST {path} HTTP/1.1", "Host: test", *headers]
        with socket.create_connection(listener.getsockname(), timeout=5) as s:
            s.sendall("\r\n".join([*lines, "", ""]).encode())
            try:
                for piece in pieces:
                    s.sendall(piece)
                    time.sleep(every)
            except OSError:
                pass  # refused and closed while we were still sending
            if leave:
                return None
            answer = b""
            try:
                while data := s.recv(65536):
                    answer += data
            except ConnectionResetError:
                pass
        assert answer.count(b"HTTP/1.1 ") == 1, answer  # and the connection was closed
        return int(answer.split()[1])

    yield talk
    server.should_exit = True
    thread.join(10)
    assert not thread.is_alive()


CHUNKED = ["Transfer-Encoding: chunked"]


def chunk(data):
    return b"%x\r\n%s\r\n" % (len(data), data)


def test_over_real_sockets(app, talk):
    auth = [f"Authorization: Bearer {app.token}"]
    body = json.dumps(ADA).encode()
    close = ["Connection: close", "Content-Type: application/json"]
    assert talk(LOGIN, body, headers=[f"Content-Length: {len(body)}", *close]) == 200
    assert talk(LOGIN, chunk(body[:9]), chunk(body[9:]), b"0\r\n\r\n", headers=[*CHUNKED, *close]) == 200
    assert talk(LOGIN, headers=["Content-Length: 99999"]) == 413
    assert talk(LOGIN, *[chunk(b"x" * 1024)] * 17, headers=CHUNKED) == 413
    assert talk("/api/btw", *[chunk(b"x" * 65536)] * 5, headers=[*CHUNKED, *auth]) == 413
    for lengths in (["Content-Length: x"], ["Content-Length: 5", "Content-Length: 6"]):
        assert talk(LOGIN, b"12345", headers=[*lengths, "Connection: close"]) == 400
    assert talk(LOGIN, b"{", headers=["Content-Length: 50"]) == 408
    assert talk(LOGIN, *[b"x"] * 12, headers=["Content-Length: 50"], every=0.1) == 408
    upload = [*CHUNKED, *auth, "Content-Type: multipart/form-data; boundary=B"]
    assert talk(app.upload, chunk(part()), headers=upload) == 408
    talk(app.upload, chunk(part()), headers=upload, every=0.2, leave=True)
    deadline = time.monotonic() + 5
    while places() or not all(f.closed for f in app.files):
        assert time.monotonic() < deadline, "an abandoned upload kept its place or its file"
        time.sleep(0.02)
    assert len(app.files) == 2 and app.ingested == []
    assert talk(app.upload, chunk(part() + END), b"0\r\n\r\n", headers=[*upload, "Connection: close"]) == 200
