"""Request admission: what a request body may cost before anything parses it.

FastAPI reads and parses a body before it runs any dependency, so login and
the limits in the endpoints come too late for it. This ASGI middleware comes
first. For a route in RULES, in this order: who is asking (a verified login
token, else the client address), the per-minute limit, the login where the
route needs one, the length and encoding headers, a place among the bodies
being handled, and only then the body, counted byte by byte against its size
limit and the clock.

- JSON: collected here, up to the limit, and handed on once. The place is
  kept through FastAPI's parsing; parsed() gives it back.
- Uploads: never collected here. The endpoint's own dependencies check the
  account, the hourly limit and the chat before they read the first byte, and
  the place is kept until the request is over and its files are closed.
- Any other route: nothing reads its body. If something ever does, the
  smallest limits apply (UNLISTED).

Everything is per process, like the limits in ratelimit.py. Slow headers and
idle connections never get here: they are for the proxy in front.
"""

import logging
import math
import threading
import time
from collections import Counter
from collections.abc import Callable
from typing import NamedTuple

import anyio
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend import guardrails
from backend.auth import bearer_token, decode_token
from backend.checkpointer import env_number
from backend.guardrails import auth_throttle, ratelimit
from backend.guardrails.uploads import max_request_bytes

logger = logging.getLogger(__name__)

KB = 1024


def _setting(name: str, default: str, maximum: float) -> int:
    return int(env_number(name, default, minimum=1, maximum=maximum, integer=True))


# First estimates from what the app needs, not tuned on real traffic.
AUTH_KB = _setting("BODY_MAX_AUTH_KB", "16", 1024)
CHAT_KB = _setting("BODY_MAX_CHAT_KB", "256", 10_240)
JSON_KB = _setting("BODY_MAX_JSON_KB", "64", 10_240)
REQUESTS_PER_MIN = _setting("BODY_REQUESTS_PER_MIN", "300", 100_000)  # per user, or per address
JSON_PER_KEY = _setting("BODY_JSON_PER_KEY", "5", 1000)
JSON_USERS = _setting("BODY_JSON_USERS", "20", 10_000)  # at once, all logged-in users together
JSON_ANONYMOUS = _setting("BODY_JSON_ANONYMOUS", "20", 10_000)  # the same for login and signup
UPLOADS_PER_USER = _setting("BODY_UPLOADS_PER_USER", "2", 100)
UPLOADS_TOTAL = _setting("BODY_UPLOADS_TOTAL", "4", 1000)
IDLE_S = _setting("BODY_IDLE_TIMEOUT_S", "15", 600)  # without a byte
JSON_DEADLINE_S = _setting("BODY_JSON_DEADLINE_S", "30", 3600)  # for the whole body
UPLOAD_DEADLINE_S = _setting("BODY_UPLOAD_DEADLINE_S", "600", 86_400)

if not (0 < guardrails.UPLOAD_MAX_MB <= 10_240 and math.isfinite(guardrails.UPLOAD_MAX_MB)
        and 1 <= guardrails.UPLOAD_MAX_FILES <= 1000):  # the upload limit is made from them
    raise RuntimeError("UPLOAD_MAX_MB must be above 0 and at most 10240, UPLOAD_MAX_FILES from 1 to 1000")


class BodyRefused(Exception):
    """This request's body is not read, or not to its end. `detail` is fixed
    text: never anything the client sent."""

    def __init__(self, status: int, detail: str, headers: dict[str, str] | None = None):
        super().__init__(detail)
        self.status, self.detail, self.headers = status, detail, headers or {}


# What the middleware itself answers; api.py's exception handlers say how.
REFUSALS = (BodyRefused, auth_throttle.AddressUnknown, ratelimit.Limited)


class Pool:
    """Places for bodies being handled at once, per key and in total. A place
    has no expiry: its request gives it back however it ends."""

    def __init__(self):
        self._lock = threading.Lock()  # endpoints give places back from their threads
        self._held: Counter = Counter()

    def enter(self, key: str, per_key: int, total: int) -> "Place":
        with self._lock:
            if self._held[key] >= per_key:
                raise BodyRefused(429, "Too many requests at once. Try again in a moment.", {"Retry-After": "1"})
            if self._held.total() >= total:
                if ratelimit.diagnostics.hit("admission: full", 1, auth_throttle.DIAGNOSTIC_EVERY_S) is None:
                    logger.warning("request admission: all places are taken; new requests get 503")
                raise BodyRefused(503, "The server is busy. Try again in a moment.", {"Retry-After": "5"})
            self._held[key] += 1
        return Place(self, key)

    def held(self) -> int:
        with self._lock:
            return self._held.total()


class Place:
    def __init__(self, pool: Pool, key: str):
        self._pool, self._key = pool, key

    def leave(self) -> None:
        """Give it back; only the first call counts."""
        with self._pool._lock:
            key, self._key = self._key, None
            if key is not None:
                self._pool._held[key] -= 1
                if not self._pool._held[key]:
                    del self._pool._held[key]


# Separate, so that no amount of anonymous requests takes a user's place.
users_json, anonymous_json, uploads = Pool(), Pool(), Pool()


class Rule(NamedTuple):
    limit: Callable[[], int]  # bytes
    login: bool = True
    upload: bool = False


UNLISTED = Rule(lambda: JSON_KB * KB)
_AUTH = Rule(lambda: AUTH_KB * KB, login=False)
_CHAT = Rule(lambda: CHAT_KB * KB)
_JSON = Rule(lambda: JSON_KB * KB)
# By the route's own path. Every route that takes a body needs a line here.
RULES = {
    "/api/auth/signup": _AUTH,
    "/api/auth/login": _AUTH,
    "/api/sessions/{session_id}/chat": _CHAT,
    "/api/btw": _CHAT,
    "/api/sessions/{session_id}/documents/urls": _JSON,
    "/api/sessions/{session_id}/documents/arxiv": _JSON,
    "/api/sessions/{session_id}/documents/files": Rule(max_request_bytes, upload=True),
}


def _rule(scope: Scope) -> Rule:
    """The rule of the route that will answer, found by the router's own
    matching: no other spelling of a path reaches an endpoint without it."""
    for route in scope["app"].routes:
        if route.matches(scope)[0] is Match.FULL:
            return RULES.get(getattr(route, "path", ""), UNLISTED)
    return UNLISTED


class Incoming:
    """receive() for one request: bytes counted, clock running, until the
    body is complete. After that it only passes messages on."""

    def __init__(self, request: Request, receive: Receive, rule: Rule, clock: Callable[[], float]):
        self._headers, self._receive, self._rule, self._clock = request.headers, receive, rule, clock
        self._deadline_s = UPLOAD_DEADLINE_S if rule.upload else JSON_DEADLINE_S
        self._limit = rule.limit()
        self._declared: int | None = None
        self._got = 0
        self._quiet_s = 0.0  # spent waiting since the last byte came
        self._ends: float | None = None
        self.complete = False  # or the client has left
        self.gone = False  # it left before the body was complete

    def check_headers(self) -> None:
        """What the headers alone rule out. The HTTP server has already dealt
        with the framing itself; this is about what it lets through."""
        encodings = ",".join(self._headers.getlist("content-encoding")).lower()
        if any(e.strip() not in ("", "identity") for e in encodings.split(",")):
            raise BodyRefused(415, "Compressed requests are not supported.")
        lengths = self._headers.getlist("content-length")
        if not lengths:
            return
        length = lengths[0]
        if len(lengths) > 1 or "transfer-encoding" in self._headers or not (length.isascii() and length.isdigit()):
            raise self._bad_length()
        if len(length) > 18:  # also more digits than int() takes
            raise self._too_large()
        self._declared = int(length)
        if self._declared > self._limit:
            raise self._too_large()

    async def __call__(self) -> Message:
        if self.complete:
            return await self._receive()
        start = self._clock()
        if self._ends is None:
            self._ends = start + self._deadline_s
        try:
            with anyio.fail_after(max(0.0, min(IDLE_S - self._quiet_s, self._ends - start))):
                message = await self._receive()
        except TimeoutError:
            raise self._too_slow() from None
        if message["type"] != "http.request":
            self.complete = self.gone = True
            return message
        size, more, now = len(message.get("body", b"")), message.get("more_body", False), self._clock()
        self._got += size
        self._quiet_s = 0.0 if size else self._quiet_s + now - start
        if self._got > self._limit:
            raise self._too_large()
        if self._declared is not None and (self._got > self._declared or (not more and self._got < self._declared)):
            raise self._bad_length()
        if more and (now >= self._ends or self._quiet_s >= IDLE_S):
            raise self._too_slow()
        self.complete = not more
        return message

    async def whole(self) -> Message:
        """The complete body as one message; never more than the limit."""
        body = bytearray()
        while not self.complete:
            message = await self()
            if self.gone:
                raise ClientDisconnect()
            body += message.get("body", b"")
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    def unread(self) -> bool:
        """Whether the client announced a body that has not all come."""
        announced = "transfer-encoding" in self._headers or self._headers.get("content-length", "0") != "0"
        return announced and not self.complete

    def _too_large(self) -> BodyRefused:
        if self._rule.upload:
            return BodyRefused(413, f"Upload too large: at most {guardrails.UPLOAD_MAX_FILES} files "
                                    f"of {guardrails.UPLOAD_MAX_MB:g} MB each")
        return BodyRefused(413, f"Request too large: at most {self._limit // KB} KB")

    @staticmethod
    def _bad_length() -> BodyRefused:
        return BodyRefused(400, "The request's length is not valid.")

    @staticmethod
    def _too_slow() -> BodyRefused:
        return BodyRefused(408, "The request took too long to arrive. Please try again.")


def _once(message: Message, receive: Receive) -> Receive:
    """receive() for the app: the collected body, then the connection's own."""
    waiting = [message]

    async def collected() -> Message:
        return waiting.pop() if waiting else await receive()

    return collected


def _admit(request: Request, rule: Rule) -> str:
    """Whom this request counts against, after counting it. A token that is
    not valid proves nothing, so that request counts against its address."""
    token = bearer_token(request.headers.get("authorization")) if rule.login else None
    user_id = decode_token(token) if token is not None else None
    if user_id is not None:
        ratelimit.reserve((ratelimit.user_requests, user_id, REQUESTS_PER_MIN, 60))
        return user_id
    address = auth_throttle.client_address(request)
    ratelimit.reserve((ratelimit.address_requests, address, REQUESTS_PER_MIN, 60))
    if rule.login:
        raise BodyRefused(401, "Not authenticated" if token is None else "Invalid or expired token",
                          {"WWW-Authenticate": "Bearer"})
    return address


PLACE = "researchgpt.place"  # in the scope: this request's Place


def parsed(request: Request) -> None:
    """The first thing a JSON endpoint does. FastAPI has parsed and checked
    the body by now, so the place goes back before any slow work, and the raw
    and parsed copies the request would keep until the last byte of the answer
    are dropped."""
    request._body, request._json = b"", None
    request.scope[PLACE].leave()


class Admission:
    def __init__(self, app: ASGIApp, clock: Callable[[], float] = time.monotonic):
        self.app, self.clock = app, clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request, rule = Request(scope), _rule(scope)
        incoming = Incoming(request, receive, rule, self.clock)
        place: Place | None = None

        async def reply(message: Message) -> None:
            if message["type"] == "http.response.start":
                if place is not None and not rule.upload:
                    place.leave()  # answered: with an error, or by login and signup
                if incoming.unread() and scope["http_version"].startswith("1"):
                    # Or the server would go on reading the rest, however long.
                    message = {**message, "headers": [*message.get("headers", []), (b"connection", b"close")]}
            await send(message)

        try:
            if rule is UNLISTED:
                incoming.check_headers()
                return await self.app(scope, incoming, reply)
            key = _admit(request, rule)
            incoming.check_headers()
            if rule.upload:
                place = uploads.enter(key, UPLOADS_PER_USER, UPLOADS_TOTAL)
                return await self.app(scope, incoming, reply)
            pool, total = (users_json, JSON_USERS) if rule.login else (anonymous_json, JSON_ANONYMOUS)
            place = scope[PLACE] = pool.enter(key, JSON_PER_KEY, total)
            await self.app(scope, _once(await incoming.whole(), receive), reply)
        except REFUSALS as e:
            response: Response = await request.app.exception_handlers[type(e)](request, e)
            await response(scope, receive, reply)
        except ClientDisconnect:
            if not incoming.gone:
                raise  # it left later, during the answer: not ours
        finally:
            if place is not None:
                place.leave()
