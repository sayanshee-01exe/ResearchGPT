import asyncio
import functools
import json
import logging
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from itertools import takewhile
from pathlib import Path
from typing import Any

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticCustomError
from starlette.requests import ClientDisconnect

from backend import guardrails, lifecycle, memory, sessions_store, users
from backend.auth import MAX_PASSWORD_BYTES, bearer_token, decode_token, make_token
from backend.btw_handler import handle_btw
from backend.checkpointer import (
    CLOSE_LOCK_WAIT_S,
    LEASE_KEY,
    DatabaseUnavailable,
    LockLost,
    as_unavailable,
    env_number,
    guard_writes,
    make_checkpointer,
)
from backend.deadlines import Stopped, Work, active, limit, openai_options
from backend.documents import ChatDocuments, identity
from backend.guardrails.input_guard import Decision, blocked_message, check_input
from backend.guardrails import admission, auth_throttle, ratelimit
from backend.guardrails.output import StreamRedactor, describe_error, describe_failure, redact
from backend.guardrails.untrusted import scan_chunks
from backend.guardrails.uploads import (
    UploadRejected,
    max_file_bytes,
    received_files,
    validate,
)
from backend.indexing import index_document
from backend.json_store import StoreError, StoreNotDurable
from backend.memory import store as memory_store
from backend.memory.consolidate import (
    forget_fact,
    forget_session,
    forget_user,
    log_turn,
    maybe_consolidate,
)
from backend.paper_loader import PaperNotFound, find_arxiv_id, load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph
from backend.recovery import recover_thread, repaired_view
from backend.thread_lock import (
    BUSY_BODY,
    DB_LOCK_RELEASE_WAIT_S,
    LockLease,
    ThreadBusy,
    holding,
    release_soon,
    thread_locks,
)
from backend.url_guard import UnsafeUrl
from backend.vector_store import delete_session_vectors, list_papers

logger = logging.getLogger(__name__)

# On shutdown, answers still streaming get SHUTDOWN_GRACE_S to finish; the
# rest are then asked to stop and get SHUTDOWN_CANCEL_WAIT_S to do so (they
# end with a "shutting_down" error event, and the next request repairs the
# thread). See shutdown() for the full order.
SHUTDOWN_GRACE_S = env_number("SHUTDOWN_GRACE_S", "10", minimum=0, maximum=3600)
SHUTDOWN_CANCEL_WAIT_S = env_number("SHUTDOWN_CANCEL_WAIT_S", "5", minimum=0, maximum=600)

# How long one answer may take, its message check included; see
# backend/deadlines.py. The title has its own limit, after a complete answer.
CHAT_TURN_DEADLINE_S = env_number("CHAT_TURN_DEADLINE_S", "180", minimum=0, maximum=3600, above=True)
CHAT_BTW_DEADLINE_S = env_number("CHAT_BTW_DEADLINE_S", "90", minimum=0, maximum=3600, above=True)
CHAT_TITLE_DEADLINE_S = env_number("CHAT_TITLE_DEADLINE_S", "5", minimum=0, maximum=60, above=True)

async def _wait_until(done: Callable[[], bool], until: float, clock: Callable[[], float] = time.monotonic) -> bool:
    """Poll done() until it is true or clock() reaches `until`."""
    while not done():
        if clock() >= until:
            return False
        await anyio.sleep(0.05)
    return True


class _Shutdown:
    """The one shutdown of this process. Its times are fixed when it begins; a
    second signal, or a second call, joins it and moves nothing."""

    def __init__(self, grace_s: float, cancel_wait_s: float, clock: Callable[[], float]):
        self.clock = clock
        self.grace_end = clock() + grace_s
        self.cancel_end = self.grace_end + cancel_wait_s
        self.deadline = self.cancel_end + CLOSE_LOCK_WAIT_S
        self.stopping: asyncio.Task = asyncio.create_task(self._stop_work())
        self.closing: asyncio.Task | None = None

    async def _stop_work(self) -> None:
        running, locks = lifecycle.running, _configured_locks()

        def quiet() -> bool:
            return not running.operations() and (locks is None or locks.acquisitions_in_progress() == 0)

        if not await _wait_until(quiet, self.grace_end, self.clock):
            logger.warning("shutting down with %d operation(s) still running; asking them to stop",
                           len(running.operations()))
            running.cancel_all()
            await _wait_until(quiet, self.cancel_end, self.clock)

    async def _close_stores(self) -> None:
        locks = _configured_locks()

        def unused() -> bool:
            return locks is None or not (locks.writes_in_flight() or locks.acquisitions_in_progress()
                                         or any(not e.done.is_set() for e in locks.executions()))

        if locks is not None:
            locks.close_writes()
        closed = await _wait_until(unused, self.deadline, self.clock) and await anyio.to_thread.run_sync(
            functools.partial(checkpoints.close, deadline=self.deadline))
        if locks is not None:
            closed = closed and await anyio.to_thread.run_sync(functools.partial(locks.close, deadline=self.deadline))
            if not closed:
                logger.error(
                    "shutdown: a turn or checkpoint write may still be running, or a lock connection did not "
                    "close in time; its chat locks stay held until the process exits"
                )
                await anyio.to_thread.run_sync(functools.partial(locks.stop_threads, deadline=self.deadline))
        for operation in lifecycle.running.operations():
            if closed and operation.session_id:
                continue  # its work has stopped and its lock is closed; its retry just has not looked again yet
            logger.error("shutdown: still running at the end, and left to the process exit: %s", operation)


_shutdown: _Shutdown | None = None


def _configured_locks() -> Any:
    return thread_locks.impl if thread_locks.configured else None


def begin_shutdown(grace_s: float | None = None, cancel_wait_s: float | None = None,
                   clock: Callable[[], float] = time.monotonic) -> _Shutdown:
    """Refuse new work and start the clock. On the event loop, at the first
    signal (lifecycle.SignalHook); at the lifespan's end if there was none."""
    global _shutdown
    if _shutdown is None:
        lifecycle.running.drain()
        if (locks := _configured_locks()) is not None:
            locks.drain()
        _shutdown = _Shutdown(SHUTDOWN_GRACE_S if grace_s is None else grace_s,
                              SHUTDOWN_CANCEL_WAIT_S if cancel_wait_s is None else cancel_wait_s, clock)
    return _shutdown


async def shutdown(grace_s: float | None = None, cancel_wait_s: float | None = None,
                   clock: Callable[[], float] = time.monotonic) -> None:
    """Bounded, and nothing is closed under work that still uses it.

    One deadline, fixed when the shutdown begins: start + grace + cancel wait +
    CLOSE_LOCK_WAIT_S. Every step waits only for the time left until its
    phase's end or that deadline. The deadline bounds these steps, not the
    process: a thread nothing can interrupt may outlive it.

    (a) At the signal: chat, /btw, delete, document loads and memory jobs are
        refused (503); no new lock acquisitions.
    (b) Until start + grace: wait for whatever still runs.
    (c) Ask the rest to stop (a delete only gets waited for; maintenance
        finishes one that is cut off); wait until the cancel phase ends. The
        clients are still connected and get "shutting_down": the Dockerfile
        gives uvicorn's own wait longer than (b) and (c).
    (d) Uvicorn has closed its requests: the write guard's closed flag, then,
        only once no turn, delete, load or checkpoint write is left, the
        checkpoint store and the lock connections. Otherwise both stay open
        (ERROR) for whoever still uses them, and the process exit closes them.
        /btw and memory jobs use neither, so they hold up nothing here.
    (e) What still runs is logged. HTTP clients are left to the process exit:
        a blocked worker may still be using one.
    """
    run = begin_shutdown(grace_s, cancel_wait_s, clock)
    await asyncio.shield(run.stopping)
    if run.closing is None:
        run.closing = asyncio.create_task(run._close_stores())
    await asyncio.shield(run.closing)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hook = lifecycle.SignalHook(asyncio.get_running_loop(), begin_shutdown)
    hook.install()
    try:
        yield
        await shutdown()
    finally:
        hook.restore()


app = FastAPI(title="ResearchGPT API", lifespan=lifespan)


@app.exception_handler(ThreadBusy)
async def thread_busy(request: Request, exc: ThreadBusy) -> JSONResponse:
    """Another request is answering (or deleting) this thread. Not queued."""
    return JSONResponse(status_code=409, content=BUSY_BODY)


UNAVAILABLE_BODY = {
    "code": "service_unavailable",
    "message": "The service is temporarily unavailable. Please try again in a moment.",
}


DRAINING_BODY = {
    "code": "service_unavailable",
    "message": "The server is restarting. Please try again in a moment.",
}


@app.exception_handler(DatabaseUnavailable)
async def database_unavailable(request: Request, exc: DatabaseUnavailable) -> JSONResponse:
    """The database is unreachable, has no free connection (pool or chat
    locks), or the server is shutting down."""
    logger.warning("service unavailable (%s) for %s", exc.reason, request.url.path)
    body = DRAINING_BODY if exc.reason == "draining" else UNAVAILABLE_BODY
    return JSONResponse(status_code=503, content=body, headers={"Retry-After": "5"})


UNCONFIRMED_BODY = {
    "code": "service_unavailable",
    "message": "Your change may have been saved, but the server could not confirm it. Check before trying again.",
}


@app.exception_handler(StoreError)
async def store_failed(request: Request, exc: StoreError) -> JSONResponse:
    """users.json or sessions.json is damaged or cannot be used. Never a 401,
    a 404 or an empty list: the server does not know, so it says so."""
    logger.error("data file failure during %s: %s", request.url.path, describe_error(exc))
    if isinstance(exc, StoreNotDurable):  # already changed: no Retry-After
        return JSONResponse(status_code=503, content=UNCONFIRMED_BODY)
    return JSONResponse(status_code=503, content=UNAVAILABLE_BODY, headers={"Retry-After": "5"})


@app.exception_handler(LockLost)
async def lock_lost(request: Request, exc: LockLost) -> JSONResponse:
    """The request lost its chat's lock midway (a delete is finished later)."""
    logger.warning("chat lock lost during %s", request.url.path)
    return JSONResponse(status_code=503, content=UNAVAILABLE_BODY, headers={"Retry-After": "5"})


@app.exception_handler(auth_throttle.AddressUnknown)
async def address_unknown(request: Request, exc: auth_throttle.AddressUnknown) -> JSONResponse:
    """Login or signup from an address no limit can be held to. Reported, at a
    bounded rate, where it was raised."""
    return JSONResponse(status_code=503, content=UNAVAILABLE_BODY, headers={"Retry-After": "60"})


@app.exception_handler(admission.BodyRefused)
async def body_refused(request: Request, exc: admission.BodyRefused) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.detail}, headers=exc.headers)


@app.exception_handler(ratelimit.Limited)
async def too_many_attempts(request: Request, exc: ratelimit.Limited) -> JSONResponse:
    retry = ratelimit.retry_after_header(exc.wait_s)
    if exc.full:  # the limiter has no room: not this client's doing
        return JSONResponse(status_code=503, content=UNAVAILABLE_BODY, headers={"Retry-After": retry})
    return JSONResponse(status_code=429, content={"detail": f"Too many attempts. Try again in {retry} s."},
                        headers={"Retry-After": retry})


# What is said about an invalid field, by pydantic error type. pydantic's own
# errors hold the input, and a validator's message or a location can quote it,
# so only what is listed here goes out; {limit} is the model's own.
INVALID_MESSAGES = {
    "missing": "This field is required",
    "json_invalid": "The request is not valid JSON",
    "string_type": "Must be text",
    "list_type": "Must be a list",
    "bool_type": "Must be true or false",
    "bool_parsing": "Must be true or false",
    "model_attributes_type": "Must be a JSON object",
    "string_pattern_mismatch": "Not in the expected format",
    "string_too_short": "Must be at least {limit} characters",
    "string_too_long": "Must be at most {limit} characters",
    "too_long": "Must have at most {limit} items",
    "password_too_long": f"Password must be at most {MAX_PASSWORD_BYTES} bytes "
                         "(non-ASCII characters count as more than one byte)",
}


def _describe_invalid(error: dict) -> dict:
    kind, context = error["type"], error.get("ctx") or {}
    if kind not in INVALID_MESSAGES:
        return {"type": "invalid", "loc": _safe_location(error["loc"]), "msg": "Invalid value"}
    limit = context.get("min_length", context.get("max_length"))
    return {"type": kind, "loc": _safe_location(error["loc"]), "msg": INVALID_MESSAGES[kind].format(limit=limit)}


def _safe_location(loc: tuple) -> list[str | int]:
    """The location up to the first name that is not one of our own fields:
    from there on it is a key the client chose."""
    return list(takewhile(lambda part: isinstance(part, int) or part in REQUEST_FIELDS, loc))


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": [_describe_invalid(e) for e in exc.errors()]})


def _log_failure(operation: str, e: Exception) -> None:
    logger.error("%s failed: %s", operation, describe_failure(e))


def _refuse_while_draining() -> None:
    if lifecycle.running.draining:
        raise DatabaseUnavailable("draining")


def _raise_if_database_down(error: Exception) -> None:
    unavailable = as_unavailable(error)
    if unavailable is not None:
        raise unavailable from error


app.add_middleware(admission.Admission)
app.add_middleware(  # last, so outermost: a refusal needs its headers too
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_rename_llm = ChatOpenAI(model="gpt-5.4-mini", **openai_options())
# SQLite unless DATABASE_URL is set (backend/checkpointer.py); an unusable
# DATABASE_URL stops startup here.
checkpoints = make_checkpointer(sqlite_path=os.environ.get("PAPEER_CHECKPOINTS_FILE", "checkpoints.db"))
# The chat lock: Postgres with DATABASE_URL, else in-process; chosen once,
# here, after the environment is loaded. An unusable one stops startup (and
# closes the checkpoint store first); it never falls back.
try:
    thread_locks.configure(query_connection=checkpoints.connection if checkpoints.kind == "postgres" else None)
except BaseException:
    checkpoints.close()
    raise
# Checkpoint writes only from a running chat turn that holds its lock.
guard_writes(checkpoints.saver, thread_locks)
graph = build_graph(checkpointer=checkpoints.saver)


# ── Session metadata persistence ────────────────────────────────────────────

# backend/sessions_store.py: the maintenance command writes this file too, so
# every read-modify-write takes its cross-process lock; saves are atomic, so a
# plain read needs none. A damaged file raises StoreError (503).
LEGACY_OWNER = sessions_store.LEGACY_OWNER


def load_sessions() -> dict:
    return sessions_store.load(sessions_store.FILE)


def update_sessions(fn):
    return sessions_store.update(sessions_store.FILE, fn)


def generate_session_name(first_message: str) -> str:
    try:
        with limit(CHAT_TITLE_DEADLINE_S):
            response = _rename_llm.invoke(
                [
                    {
                        "role": "system",
                        "content": (
                            "Generate a concise 3-5 word title for a research chat session "
                            "based on the user's first message. Return only the title, "
                            "no punctuation at the end, no quotes."
                        ),
                    },
                    {"role": "user", "content": first_message[:500]},
                ]
            )
        return redact(response.content.strip())
    except Exception as e:
        logger.warning("session naming failed, using 'New Session': %s", describe_failure(e))
        return "New Session"


# What the Graph state panel gets. A list of what is shown, so a new state field
# stays private until it is added here; ids the server uses for its own
# bookkeeping (user, chat, turn) are not.
GRAPH_STATE_FIELDS = (
    "messages", "query", "original_query", "route", "followup_ref", "deep", "corpus",
    "retrieved_docs", "retrieval_origins", "retrieval_attempts", "is_relevant", "rewrite_count",
    "claim_verdict", "claim_source", "superseding_papers", "answer", "conversation_summary",
    "memory_context", "memory_hint", "memory_debug", "guard_flagged", "guard_debug", "recovered_interrupted",
)
DOCUMENT_FIELDS = (
    "title", "url", "source", "page", "page_end", "section", "section_kind", "suspicious",
    "retrieval_kind", "retrieval_origin", "retrieval_score", "origin_scores",
)
SHOWN_CHARS = 300  # of a message or a document; always cut after redaction, never before


def _shown(value: object) -> object:
    """A copy that is safe to send: every string redacted, only plain JSON.
    An entry whose key holds a secret is left out (two redacted keys could
    collide), and of anything unexpected only the type is shown."""
    if isinstance(value, str):
        return redact(value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None  # NaN is not JSON: the browser would refuse the event
    if isinstance(value, dict):
        return {k: _shown(v) for k, v in value.items() if isinstance(k, str) and redact(k) == k}
    if isinstance(value, (list, tuple, set)):
        return [_shown(v) for v in value]
    return f"<{type(value).__name__}>"


def _shown_message(message) -> dict:
    content = _shown(message.content)
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return {"type": type(message).__name__, "content": text[:SHOWN_CHARS]}


def _shown_document(doc) -> dict:
    metadata = {k: v for k, v in doc.metadata.items() if k in DOCUMENT_FIELDS}
    if not str(metadata.get("source", "")).startswith(("http://", "https://")):
        metadata.pop("source", None)  # a path on the server
    return {"content": redact(doc.page_content)[:SHOWN_CHARS], "metadata": _shown(metadata)}


def _serialize_state(values: dict) -> dict:
    show = {
        "messages": lambda messages: [_shown_message(m) for m in messages or []],
        "retrieved_docs": lambda docs: [_shown_document(d) for d in docs or []],
    }
    return {k: show.get(k, _shown)(values[k]) for k in GRAPH_STATE_FIELDS if k in values}


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _guard(decision: Decision, user_id: str, endpoint: str) -> dict:
    """Debug info for a guarded message, and a log line that never contains
    the message itself."""
    debug = {"action": decision.action, "reasons": decision.reasons}
    if decision.action != "allow":
        logger.warning(
            "guard: %s %s message from user %s (%d chars): %s",
            decision.action, endpoint, user_id, len(decision.text),
            # The classifier's reason is model text and can quote the message.
            ", ".join("llm" if r.startswith("llm:") else r for r in decision.reasons),
        )
    return debug


def _blocked_stream(decision: Decision, guard_debug: dict, **done_fields):
    """A blocked message gets one "blocked" event and the usual "done"."""
    message = blocked_message(decision)
    yield _sse({"type": "blocked", "message": message})
    yield _sse({"type": "done", "answer": message, "graph_state": {"guard": guard_debug}, **done_fields})


# ── Schemas ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    # Composer controls. Defaults reproduce the pre-auth behaviour exactly.
    deep: bool = False
    corpus: list[str] = Field(default_factory=list, max_length=200)


class UrlRequest(BaseModel):
    urls: list[str] = Field(max_length=20)


class ArxivRequest(BaseModel):
    query: str


class BtwRequest(BaseModel):
    message: str


# Deliberately permissive: the RFC-legal set is far wider than any practical
# regex, so this only rejects obvious nonsense and real delivery is the check.
EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class SignupRequest(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=8)

    @field_validator("password")
    @classmethod
    def password_fits_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise PydanticCustomError("password_too_long", "password is too long")  # see INVALID_MESSAGES
        return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=254)
    password: str


# Names an error's location may show.
REQUEST_FIELDS = {"body", "path", "query", "header", "files"}.union(
    *(model.model_fields for model in (ChatRequest, UrlRequest, ArxivRequest, BtwRequest, SignupRequest, LoginRequest)))


@app.get("/api/health")
def health():
    """Liveness: the process answers. Never touches the database, so an
    outage never makes the platform restart a healthy process."""
    return {"status": "ok"}


@app.get("/api/ready")
def ready():
    """Readiness: 503 while draining, or while the checkpoint store cannot
    answer a real query (SQLite opened read-only; Postgres through the pool)."""
    _refuse_while_draining()
    checkpoints.check_ready()  # DatabaseUnavailable: 503 with Retry-After
    _refuse_while_draining()  # the query takes a moment: the shutdown may have begun meanwhile
    return {"status": "ready"}


# ── Auth ─────────────────────────────────────────────────────────────────────

INVALID_CREDENTIALS = "Incorrect email or password"


def _unauthorized(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def get_current_user(authorization: str | None = Header(default=None)) -> dict:
    """Resolve the bearer token to a user, or raise 401."""
    token = bearer_token(authorization)
    if token is None:
        raise _unauthorized()
    user_id = decode_token(token)
    if user_id is None:
        raise _unauthorized("Invalid or expired token")
    user = users.get_user_by_id(user_id)
    if user is None:
        # Validly signed token for a user that no longer exists.
        raise _unauthorized("Invalid or expired token")
    return users.public_view(user)


# ── Rate limits ──────────────────────────────────────────────────────────────
# Per process: see backend/guardrails/ratelimit.py before adding workers.

def _too_many(wait_s: float, detail: str) -> HTTPException:
    retry = ratelimit.retry_after_header(wait_s)
    return HTTPException(
        status_code=429,
        detail=f"{detail} Try again in {retry} s.",
        headers={"Retry-After": retry},
    )


CHAT_SLOT_RETRY_S = 5  # a guess: nobody knows when a running answer ends


class ChatSlot:
    """One of the user's concurrent chat streams; release() is idempotent."""

    def __init__(self, user_id: str, slot: str):
        self.user_id, self.slot, self.released = user_id, slot, False

    def release(self) -> None:
        if not self.released:
            self.released = True
            ratelimit.chat_slots.release(self.user_id, self.slot)


def chat_rate_limit(user: dict) -> ChatSlot:
    """Chat and /btw: a concurrent-stream slot, then the per-minute window.
    A refused request does not count against the window. Called by the
    endpoint, not a dependency: FastAPI runs those before it checks the body,
    and a slot taken for an invalid one would never be given back."""
    user_id = user["id"]
    slot = ratelimit.chat_slots.acquire(user_id, guardrails.RATE_CHAT_CONCURRENT)
    if slot is None:
        raise _too_many(
            CHAT_SLOT_RETRY_S, f"At most {guardrails.RATE_CHAT_CONCURRENT} answers can stream at once."
        )
    wait = ratelimit.chat_window.hit(user_id, guardrails.RATE_CHAT_PER_MIN, 60)
    if wait is not None:
        ratelimit.chat_slots.release(user_id, slot)
        raise _too_many(wait, f"At most {guardrails.RATE_CHAT_PER_MIN} messages per minute.")
    return ChatSlot(user_id, slot)


def ingest_rate_limit(user: dict = Depends(get_current_user)) -> None:
    """Files, URLs and arXiv share one hourly window."""
    wait = ratelimit.ingest_window.hit(user["id"], guardrails.RATE_INGEST_PER_HOUR, 3600)
    if wait is not None:
        raise _too_many(
            wait, f"At most {guardrails.RATE_INGEST_PER_HOUR} document loads per hour."
        )


INTERRUPT_POLL_S = 0.1
LOCK_LOST_EVENT = {"type": "error", "code": "lock_lost", "message": "This answer was interrupted. Please ask again."}
SHUTTING_DOWN_EVENT = {
    "type": "error", "code": "shutting_down", "message": "The server is restarting. Please ask again in a moment.",
}
TIMED_OUT_EVENT = {
    "type": "error", "code": "timed_out", "message": "This answer took too long and was stopped. Please ask again.",
}
# After one of these an answer has nothing more to say.
_LAST_EVENTS = ('data: {"type": "done"', 'data: {"type": "error"')
_END = object()

CREATED, RUNNING, CANCEL_REQUESTED, WORK_STOPPED, CLEANED = (
    "created", "running", "cancel requested", "work stopped", "cleaned")


class _Answer:
    """One /btw answer, and what a chat turn (_Turn) shares with it. It owns
    its slot and is in lifecycle.running from before anything is spent on it.

    CREATED → RUNNING → (CANCEL_REQUESTED) → WORK_STOPPED → CLEANED

    Its sync event generator runs one step at a time in a worker thread;
    meanwhile the response watches (every INTERRUPT_POLL_S) for a shutdown, a
    passed deadline or (a chat) a lost lock, and on any of them sends the error
    event at once, without waiting for the step.

    Clean-up runs exactly once, in a thread of its own, however the answer ends
    (done, failed, cancelled, client gone, or never started): cancel its work,
    wait for the running step, close the generator (and with it the provider's
    stream), wait for its helper threads, and only then give anything back. A
    step or helper nothing can interrupt keeps the slot until it returns."""

    kind = "/btw answer"
    session_id: str | None = None

    def __init__(self, slot: "ChatSlot", seconds: float):
        self.slot, self.work = slot, Work(seconds)
        self.state = CREATED
        self.finished = threading.Event()
        self._events: Iterator[str] | None = None
        self._changed = threading.Condition()
        self._stepping = self._claimed = False
        self._operation = lifecycle.running.add(self.kind, self.session_id, self.cancel)

    def __str__(self) -> str:
        return f"{self.kind} on {self.session_id}" if self.session_id else self.kind

    # ── what a chat turn adds ──

    def _begin(self) -> bool:
        return True

    def _ended_by(self, stepped: bool) -> dict | None:
        """The error event for an answer that must not go on."""
        return self.work.reason or (TIMED_OUT_EVENT if self.work.timed_out() else None)

    def _work_stopped(self) -> None:
        """Nothing runs for this answer any more."""

    def _slot_released(self) -> None:
        """Last: this may have to be retried for a long time. The answer stays
        in the registry until it is done."""
        self._forget()

    def _forget(self) -> None:
        lifecycle.running.remove(self._operation)
        self.state = CLEANED

    # ── the life of an answer ──

    def response(self, events: Iterator[str]) -> "_AnswerResponse":
        """The end of the endpoint. A cancel before this is told with a 503."""
        with self._changed:
            if self.work.cancelled:
                raise DatabaseUnavailable("draining")
            self._events = events
        return _AnswerResponse(self)

    def cancel(self) -> None:
        """At shutdown. Does nothing to an answer that is already complete."""
        with self._changed:
            if not self.work.interrupt(SHUTTING_DOWN_EVENT):
                return
            waiting = self.state == CREATED and self._events is not None
            if self.state in (CREATED, RUNNING):
                self.state = CANCEL_REQUESTED
        if waiting:  # its response may never run
            self._clean_up()

    def _step(self) -> object:
        # Checked at entry: a step abandoned before it started may still run
        # later, or never; once clean-up has begun, it never touches the generator.
        with self._changed:
            if self._claimed:
                return _END
            self._stepping = True
        try:
            with active(self.work):
                return next(self._events, _END)
        except Stopped as e:  # body() tells the client, if there still is one
            logger.warning("%s stopped: %s", self, e)
            return _END
        finally:
            with self._changed:
                self._stepping = False
                self._changed.notify_all()

    async def _next(self) -> dict:
        box: dict = {}
        async with anyio.create_task_group() as tg:
            async def step() -> None:
                try:
                    box["event"] = await anyio.to_thread.run_sync(self._step, abandon_on_cancel=True)
                except Exception as e:
                    box["error"] = e
                tg.cancel_scope.cancel()

            async def watch() -> None:
                while True:
                    await anyio.sleep(INTERRUPT_POLL_S)
                    event = self._ended_by(stepped=False)
                    if event is not None:
                        box["ended"] = event
                        tg.cancel_scope.cancel()
                        return

            tg.start_soon(step)
            tg.start_soon(watch)
        return box

    async def body(self) -> AsyncIterator[str]:
        try:
            with self._changed:
                starts = self.state == CREATED and not self._claimed
                if starts:
                    self.state = RUNNING
            if not (starts and self._begin()):
                yield _sse(self._ended_by(stepped=False) or LOCK_LOST_EVENT)
                return
            while True:
                box = await self._next()
                if "error" in box and "ended" not in box:
                    raise box["error"]
                ended = box.get("ended") or self._ended_by(stepped=True)
                if ended is not None:
                    yield _sse(ended)  # first; the step is left to the clean-up
                    return
                if box["event"] is _END:
                    return
                yield box["event"]
                if box["event"].startswith(_LAST_EVENTS):
                    return
        finally:
            with anyio.CancelScope(shield=True):
                await self.finish()

    def _claim(self) -> bool:
        with self._changed:
            if self._claimed:
                return False
            self._claimed = True
            if self.state in (CREATED, RUNNING) and not self.work.complete:
                self.state = CANCEL_REQUESTED
        self.work.cancel()  # its provider calls end within a poll; anything else runs to its own end
        return True

    def _clean_up(self) -> bool:
        if not self._claim():
            return False
        threading.Thread(target=self._finish, name="answer-finisher", daemon=True).start()
        return True

    def give_up(self) -> None:
        """The endpoint failed before there was a response: nothing ever ran."""
        if self._claim():
            self._finish()

    async def finish(self) -> None:
        # Bounded: normally everything is free once the response ends; past the
        # bound the clean-up keeps it until the work stops.
        if self._clean_up() and not await anyio.to_thread.run_sync(self.finished.wait, DB_LOCK_RELEASE_WAIT_S):
            logger.warning("%s is still running %.0f s after its stream ended; what it holds is kept until it stops",
                           self, DB_LOCK_RELEASE_WAIT_S)

    def _finish(self) -> None:
        # Every wait below is for work that may still use what comes after it:
        # should one fail, the rest is kept, never given back too early.
        try:
            with self._changed:
                while self._stepping:
                    if not self._changed.wait(DB_LOCK_RELEASE_WAIT_S):
                        logger.warning("%s: a step is still running; its slot is kept", self)
            try:
                if hasattr(self._events, "close"):
                    self._events.close()
            except (Exception, Stopped) as e:
                logger.error("closing the %s failed: %s", self, describe_failure(e))
            self.work.seal_helpers()
            while not self.work.wait_helpers(DB_LOCK_RELEASE_WAIT_S):
                logger.warning("%s: a helper thread is still running; its slot is kept", self)
            self._work_stopped()
            self.state = WORK_STOPPED
            try:
                self.slot.release()
            except Exception as e:
                logger.error("could not release the slot of the %s: %s", self, describe_failure(e))
            self._slot_released()
        finally:
            self.finished.set()


class _Turn(_Answer):
    """A chat turn: an answer that also holds its chat's lock. The lock is
    given back only after the turn's execution is done (its work has stopped,
    helpers included, and its guarded writes are through). If the lock's own
    clean-up fails, the slot does not wait for it: the lock keeps its holder
    and the turn its registry entry, so the chat stays busy, and the release is
    retried."""

    kind = "chat turn"

    def __init__(self, slot: "ChatSlot", session_id: str):
        self.session_id = session_id
        self.locks = self.token = self.execution = None
        super().__init__(slot, CHAT_TURN_DEADLINE_S)

    def take_lock(self) -> LockLease:
        token = thread_locks.acquire(self.session_id)
        if token is None:
            raise ThreadBusy(self.session_id)
        self.locks, self.token = thread_locks.impl, token
        self.execution = self.locks.execution(self.session_id, token)
        return LockLease(self.session_id, token, self.work)

    def _begin(self) -> bool:
        return self.locks.begin(self.execution)

    def _ended_by(self, stepped: bool) -> dict | None:
        # A finished step is activity, for the idle monitor. No query either
        # way: the heartbeat does the checking.
        alive = (self.locks.renew if stepped else self.locks.write_allowed)(self.session_id, self.token)
        return self.work.reason or (None if alive else LOCK_LOST_EVENT) or super()._ended_by(stepped)

    def _work_stopped(self) -> None:
        if self.execution is None:
            return
        if self.locks.abandon_if_unstarted(self.execution):
            return
        self.locks.end(self.execution)
        while not self.execution.done.wait(DB_LOCK_RELEASE_WAIT_S):
            logger.warning("%s: a checkpoint write is still in flight; its lock is kept", self)
        try:
            if self.locks.holds(self.session_id, self.token):  # never for a lock it no longer owns
                _touch_finished(self.session_id)
        except Exception as e:
            logger.error("could not record activity for session %s: %s", self.session_id, describe_failure(e))

    def _slot_released(self) -> None:
        if self.token is None:
            self._forget()
        else:
            release_soon(self.locks, self.session_id, self.token, self._forget)


def _open(slot: ChatSlot, make: Callable[[ChatSlot], _Answer]) -> _Answer:
    """The answer owns the slot from here on; 503 while the server shuts down."""
    try:
        return make(slot)
    except BaseException:
        slot.release()
        raise


class _AnswerResponse(StreamingResponse):
    """Cleans the answer up even when its body never starts (the client gone
    before the response began): Starlette then never iterates it."""

    def __init__(self, answer: _Answer):
        super().__init__(answer.body(), media_type="text/event-stream")
        self.answer = answer

    async def __call__(self, scope, receive, send) -> None:
        # Starlette listens for a disconnect only below ASGI 2.4; from there on
        # it waits for a failing send, which a silent provider never causes. So
        # it is always told 2.3: its listener is then the only one that reads
        # `receive`, whatever the server speaks.
        scope = {**scope, "asgi": {**scope.get("asgi", {}), "spec_version": "2.3"}}
        try:
            await super().__call__(scope, receive, send)
        except OSError:
            raise ClientDisconnect() from None
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()
                await self.answer.finish()


@app.post("/api/auth/signup", status_code=201)
def signup(req: SignupRequest, request: Request):
    auth_throttle.signup_attempt(request)
    try:
        user = users.create_user(req.email, req.name, req.password)
    except users.EmailAlreadyRegistered:
        # Tells anyone who asks that the email has an account. The limit above
        # only slows that down; closing it needs email verification.
        raise HTTPException(status_code=409, detail="Email is already registered")
    return {"token": make_token(user["id"]), "user": user}


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    refund = auth_throttle.login_attempt(request, users.normalize_email(req.email))
    try:
        user = users.authenticate(req.email, req.password)
    except BaseException:
        refund()  # the server failed, not the password
        raise
    if user is None:
        # One message for both unknown-email and wrong-password so the endpoint
        # cannot be used to enumerate registered accounts.
        raise _unauthorized(INVALID_CREDENTIALS)
    refund()
    return {"token": make_token(user["id"]), "user": user}


@app.get("/api/auth/me")
def me(user: dict = Depends(get_current_user)):
    return user


# ── Sessions ─────────────────────────────────────────────────────────────────

def _require_owned_session(session_id: str, user: dict) -> dict:
    """Return the session if `user` owns it, else raise 404/403."""
    session = load_sessions().get(session_id)
    # A chat being deleted or expired (sessions_store.delete_chat) is gone.
    if session is None or sessions_store.is_marked(session):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.get("user_id") != user["id"]:
        raise HTTPException(status_code=403, detail="Not your session")
    return session


@app.get("/api/sessions")
def get_sessions(user: dict = Depends(get_current_user)):
    owned = [
        s for s in load_sessions().values()
        if s.get("user_id") == user["id"] and not sessions_store.is_marked(s)
    ]
    owned.sort(key=lambda s: s["created_at"], reverse=True)
    # Titles are model text too; only this copy is redacted, the file keeps what it has.
    return [{**sessions_store.public(s), "name": redact(s.get("name", ""))} for s in owned]


@app.post("/api/sessions")
def create_session(user: dict = Depends(get_current_user)):
    sid = str(uuid.uuid4())
    session = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
        "user_id": user["id"],
    }
    update_sessions(lambda sessions: sessions.__setitem__(sid, session))
    return session


@contextmanager
def _exclusively(kind: str, session_id: str, user: dict, cancel: Callable[[], None] = lambda: None) -> Iterator[str]:
    """The chat's lock for a delete or a load, which stays registered until
    that lock is really released."""
    _require_owned_session(session_id, user)
    operation = lifecycle.running.add(kind, session_id, cancel)
    with holding(thread_locks, session_id, lambda: lifecycle.running.remove(operation)) as token:
        # Again under the lock: the chat may have gone or changed meanwhile.
        _require_owned_session(session_id, user)
        yield token


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user: dict = Depends(get_current_user)):
    """Remove a thread along with its embeddings and its conversation history.
    Not while it is answering: 409, like a second chat request."""
    with _exclusively("chat delete", session_id, user) as token:
        return _delete_session(session_id, user, token)


DELETE_INCOMPLETE = (
    "Could not finish deleting this chat. It is hidden now; cleanup will be retried by the next maintenance run."
)


def _delete_session(session_id: str, user: dict, token: str) -> dict:
    """The papers, the checkpoint (chat history, keyed by thread id) and the
    session's episode, turn log and facts. The record is marked "deleting"
    first (sessions_store.delete_chat), so the chat is gone to every other
    request; if any part cannot be deleted the mark stays and the record is
    kept, hidden, until the maintenance command finishes the delete."""
    try:
        result = sessions_store.delete_chat(
            session_id,
            path=sessions_store.FILE,
            mark=sessions_store.DELETING,
            delete_vectors=delete_session_vectors,
            delete_checkpoint=graph.checkpointer.delete_thread,
            forget_memory=lambda: forget_session(user["id"], session_id),
            still_held=lambda: thread_locks.write_allowed(session_id, token),
        )
    except (LockLost, StoreError):
        raise  # 503; a record already marked stays so and maintenance finishes it
    except Exception as e:
        logger.error("deleting session %s failed: %s", session_id, describe_error(e))
        raise HTTPException(status_code=502, detail="Could not delete this chat. Please try again.")
    if result["outcome"] == "failed":
        raise HTTPException(status_code=502, detail=DELETE_INCOMPLETE)
    if result["outcome"] != "deleted":
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "id": session_id,
        "vectors_deleted": result["vectors_deleted"],
        "checkpoints_deleted": result["checkpoints_deleted"],
        "memory_deleted": result["memory_deleted"],
    }


@app.get("/api/sessions/{session_id}/messages")
def get_session_messages(session_id: str, user: dict = Depends(get_current_user)):
    _require_owned_session(session_id, user)
    config = {"configurable": {"thread_id": session_id}}
    try:
        state = graph.get_state(config)
    except Exception as e:
        _raise_if_database_down(e)  # 503 with Retry-After
        _log_failure(f"reading the messages of session {session_id}", e)
        raise HTTPException(status_code=500, detail="Could not load this chat's messages. Please try again.")
    if not state or not state.values:
        return []  # no checkpoint yet: a chat with no messages
    messages = state.values.get("messages", [])
    if not thread_locks.is_busy(session_id):
        # A turn that never finished shows the note it will get on the next
        # request (backend/recovery.py); nothing is written here. A locked
        # thread is answering: its unanswered question is live, not lost.
        messages = repaired_view(messages, state.values.get("answer"))
    chats = []
    turn = 0
    for msg in messages:
        type_name = type(msg).__name__
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if type_name == "HumanMessage":
            chats.append({"role": "user", "content": content})
        elif type_name in ("AIMessage", "AIMessageChunk"):
            # Threads stored before pruning still hold the agent's empty
            # tool-call messages; they are not answers.
            if getattr(msg, "tool_calls", None):
                continue
            turn += 1
            # Answers stored before redaction existed, or by weaker rules. Only
            # this copy: the stored conversation keeps what it has.
            chats.append({"role": "assistant", "content": redact(content), "turn": turn, "graph_state": {}})
    return chats


# ── Chat (streaming) ─────────────────────────────────────────────────────────

# Shown to the user while each graph node runs.
STAGE_LABELS = {
    "router": "Understanding your question",
    "load_memory": "Recalling past sessions",
    "agent_node": "Choosing where to look",
    "retrieval": "Searching your papers",
    "relevancy_check": "Checking whether that answers it",
    "query_rewrite": "Refining the search",
    "verify_claim": "Verifying against recent research",
    "generate_answer": "Writing the answer",
    "recall_answer": "Looking back over our chat",
}

@app.post("/api/sessions/{session_id}/chat")
def chat(
    session_id: str,
    req: ChatRequest,
    request: Request,
    user: dict = Depends(get_current_user),
):
    admission.parsed(request)
    turn = _open(chat_rate_limit(user), lambda slot: _Turn(slot, session_id))
    try:
        _require_owned_session(session_id, user)
        # One request per thread: a second one gets 409 at once (backend/thread_lock.py).
        lease = turn.take_lock()
        # Again under the lock: the chat may have been deleted, expired or
        # marked for either since the check above.
        session = _require_owned_session(session_id, user)
        try:
            # Recorded before the graph runs: expiry skips a chat whose
            # last_active changed, and a chat already being deleted is gone, so
            # its checkpoint is never written again.
            # It also ends a load that lost this chat's lock.
            if not sessions_store.touch(sessions_store.FILE, session_id, new_owner=True):
                raise HTTPException(status_code=404, detail="Session not found")
        except (HTTPException, StoreError):
            raise
        except Exception as e:
            logger.error("could not record activity for session %s: %s", session_id, describe_failure(e))
        # Postgres: 503 now, rather than an error event once the stream has started.
        checkpoints.check_available()
        return turn.response(_chat_events(session_id, session, req, user, lease))
    except BaseException:
        turn.give_up()
        raise


def _touch_finished(session_id: str) -> None:
    """last_active when the turn ends, however it ends; never breaks it."""
    try:
        sessions_store.touch(sessions_store.FILE, session_id)
    except Exception as e:
        logger.error("could not record activity for session %s: %s", session_id, describe_failure(e))


TURN_FAILED_MESSAGE = "Something went wrong while answering. Please ask again."


def _chat_events(session_id: str, session: dict, req: ChatRequest, user: dict, lease: LockLease) -> Iterator[str]:
    """The turn's events (a sync generator). `lease` is the turn's claim to
    the chat's lock: it rides in the graph config to the checkpoint write
    guard, and memory logging and naming check it first."""
    is_first_message = not session.get("is_named")
    redactor = StreamRedactor()  # this answer's own

    def still_held() -> None:
        if not thread_locks.write_allowed(session_id, lease.token):
            raise LockLost(f"the turn on chat {session_id} no longer holds its lock")

    def turn_events():
        decision = check_input(req.message)
        guard_debug = _guard(decision, user["id"], "chat")
        if decision.blocked:
            # Never reaches the graph, the session-naming model or memory.
            yield from _blocked_stream(decision, guard_debug, session_name=None)
            return
        message = decision.text
        # When the user said it: the statement time of anything memory learns
        # from this message (logging happens only after the answer).
        message_at = memory_store.now_iso()
        config = {"configurable": {"thread_id": session_id, LEASE_KEY: lease}}
        # Holding the thread's lock, so a turn that looks unfinished really
        # was interrupted: repair it before this turn reads the history.
        recovered = recover_thread(graph, config)
        input_state = {
            "messages": [HumanMessage(content=message)],
            "session_id": session_id,
            "query": message,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
            "deep": req.deep,
            "corpus": req.corpus,
            # Reset every turn so no memory from a previous turn lingers in
            # the checkpoint; load_memory fills these in for this turn.
            "user_id": user["id"],
            "memory_context": "",
            "memory_debug": {},
            "memory_hint": "",
            # Reset every turn, like the memory fields.
            "guard_flagged": decision.flagged,
            "guard_debug": guard_debug if decision.flagged else {},
            "recovered_interrupted": recovered,
        }

        response_text = ""  # raw model text, for de-duplicating the stream
        # A retrieve-and-verify turn runs several nodes back to back, each its
        # own LLM call, so nothing streams for 10s or more. "debug" reports a
        # task *before* it runs, which is what lets the UI show live progress
        # instead of an indefinite spinner.
        for mode, payload in graph.stream(
            input_state, config, stream_mode=["debug", "messages"]
        ):
            if mode == "debug":
                if payload.get("type") != "task":
                    continue
                node = (payload.get("payload") or {}).get("name")
                label = STAGE_LABELS.get(node)
                if label:
                    yield _sse({"type": "stage", "node": node, "label": label})
                continue

            chunk, metadata = payload
            content = getattr(chunk, "content", "")
            if metadata.get("langgraph_node") != "generate_answer" or not content:
                continue

            # The stream carries the incremental AIMessageChunks *and* the
            # completed AIMessage for the same call. Appending both concatenated
            # the whole answer onto itself, so only emit what is genuinely new.
            if type(chunk).__name__ == "AIMessageChunk":
                new_text = content
            elif content.startswith(response_text):
                new_text = content[len(response_text):]
            else:
                new_text = "" if content in response_text else content

            if not new_text:
                continue
            response_text += new_text
            safe = redactor.feed(new_text)
            if safe:
                yield _sse({"type": "token", "content": safe})
        tail = redactor.finish()
        if tail:
            yield _sse({"type": "token", "content": tail})

        final_values = graph.get_state(config).values
        # The node's answer has been through the citation check and redaction;
        # the streamed text has not had the citation check. Prefer the former.
        response_text = redact(final_values.get("answer") or response_text or "No response generated.")

        state_snapshot = _serialize_state(final_values)
        if "answer" in state_snapshot:
            state_snapshot["answer"] = response_text  # the filtered answer, as sent

        # From here on the answer stands: neither the turn's deadline nor a
        # shutdown can take it back, and what is left (memory, the title)
        # cannot fail it.
        if not lease.work.complete_answer():
            raise Stopped("the answer was already over")

        # Feed the write path. Logging is a single insert; consolidation (and
        # even deciding whether it is due) happens on a background thread.
        # Flagged turns are kept out: they could plant instructions in memory.
        still_held()  # no memory and no naming for a turn that lost its lock
        if memory.MEMORY_ENABLED and user.get("id") and not decision.flagged:
            try:
                still_held()
                log_turn(
                    user["id"], session_id, message, response_text, final_values.get("route"), message_at
                )
                maybe_consolidate(user["id"])
            except LockLost:
                raise
            except Exception as e:
                _log_failure(f"logging the turn on session {session_id} for memory", e)

        session_name = None
        if is_first_message and not lease.work.cancelled and not lifecycle.running.draining:
            session_name = generate_session_name(message)
            still_held()

            def name_it(sessions: dict) -> None:
                record = sessions.get(session_id)
                if record is not None and not sessions_store.is_marked(record):
                    record["name"] = session_name
                    record["is_named"] = True

            try:
                update_sessions(name_it)
            except StoreError as e:  # the answer is complete: only its title is lost, until the next turn
                logger.error("could not name session %s: %s", session_id, describe_failure(e))
                session_name = None

        yield _sse({
            "type": "done",
            "answer": response_text,
            "graph_state": state_snapshot,
            "session_name": session_name,
        })

    def event_stream():
        """The turn's events; a failure inside it (OpenAI, Qdrant, the
        checkpoint) ends the stream with an error event, never its text.
        Nothing is logged to memory, and the next request repairs the thread.
        A closed stream (client gone) raises GeneratorExit and a cancelled turn
        Stopped; neither is caught here."""
        try:
            yield from turn_events()
        except LockLost as e:
            logger.warning("chat turn on %s stopped: %s", session_id, e)
            yield _sse(LOCK_LOST_EVENT)
        except Exception as e:
            _log_failure(f"chat turn on session {session_id}", e)
            yield _sse({"type": "error", "message": TURN_FAILED_MESSAGE})
        finally:
            redactor.abort()  # failed or cancelled: what it still held is never sent

    return event_stream()


# ── /btw side channel (streaming) ───────────────────────────────────────────

@app.post("/api/btw")
def btw(
    req: BtwRequest,
    request: Request,
    user: dict = Depends(get_current_user),
):
    admission.parsed(request)
    answer = _open(chat_rate_limit(user), lambda slot: _Answer(slot, CHAT_BTW_DEADLINE_S))
    try:
        return answer.response(_btw_events(req, user, answer.work))
    except BaseException:
        answer.give_up()
        raise


def _btw_events(req: BtwRequest, user: dict, work: Work) -> Iterator[str]:
    redactor = StreamRedactor()
    try:
        decision = check_input(req.message)
        guard_debug = _guard(decision, user["id"], "btw")
        if decision.blocked:
            yield from _blocked_stream(decision, guard_debug)
            return
        query = decision.text.strip()
        if not query:
            yield _sse({"type": "token", "content": "Please add a question after `/btw`."})
            yield _sse({"type": "done"})
            return
        for chunk in handle_btw(query):
            safe = redactor.feed(chunk)
            if safe:
                yield _sse({"type": "token", "content": safe})
        tail = redactor.finish()
    except Exception as e:
        _log_failure("/btw answer", e)
        yield _sse({"type": "error", "message": TURN_FAILED_MESSAGE})
        return
    finally:
        redactor.abort()  # failed or cancelled: what it still held is never sent
    if not work.complete_answer():
        raise Stopped("the answer was already over")
    if tail:
        yield _sse({"type": "token", "content": tail})
    yield _sse({"type": "done"})


# ── Documents ────────────────────────────────────────────────────────────────

@contextmanager
def _ingesting(session_id: str, user: dict) -> Iterator[tuple[ChatDocuments, Callable[[], None]]]:
    """Loading documents holds the chat's lock, like a chat turn or a delete:
    a busy chat answers 409 at once, and two loads on one chat never overlap,
    so the chunk budget is checked and used by one load at a time. Ownership
    is checked again under the lock, and the yielded guard() runs before
    every batch, every persistent write and the commit
    (indexing.index_document): a chat deleted or marked meanwhile is never
    recreated, and a lost lock stops the load; so does a shutdown that has
    waited long enough, never in the middle of a write. It takes
    no chat slot and no chat rate window (those are chat_rate_limit's); uploads
    count in the ingest window only. The sessions.json lock is never held here:
    records are read lock-free."""
    stop = threading.Event()
    with _exclusively("document load", session_id, user, stop.set) as token:
        def guard() -> None:
            if stop.is_set():
                raise DatabaseUnavailable("draining")
            if not thread_locks.write_allowed(session_id, token):
                raise LockLost(f"lost the lock on chat {session_id} while loading documents")
            _require_owned_session(session_id, user)

        chat = ChatDocuments(session_id, user["id"], token)
        guard()
        chat.take_over()
        yield chat, guard


def _ingest(docs: list, source: str, chat: ChatDocuments, guard: Callable[[], None]) -> list[str]:
    """Index a loaded document, within the session's chunk budget. Chunks
    that look like instructions to an AI are marked suspicious and reported,
    never dropped. Runs under the chat's lock (_ingesting). It has returned
    only when the document is committed."""
    guard()
    warnings = scan_chunks(docs, f"session {chat.session_id}")  # logged: a link or file name can hold a secret
    index_document(docs, chat, source, guard)
    return warnings


def _rejected(name: str, e: UploadRejected) -> dict:
    return {"name": name, "status": "error", "error": str(e), "code": e.code}


LIST_FAILED = "Could not load this chat's documents. Please try again."
LOAD_FAILED = "This document could not be loaded. Check the file or link, then try again."
URL_REFUSED = "This link cannot be loaded. Use a public http:// or https:// address."
PAPER_NOT_FOUND = "No arXiv paper matches that title or ID."


def _load_failure(e: Exception, session_id: str) -> str:
    """What the client is told. An expected refusal is known by its class; its
    text is not used, since it can quote a URL or a query."""
    if isinstance(e, UnsafeUrl):
        return URL_REFUSED
    if isinstance(e, PaperNotFound):
        return PAPER_NOT_FOUND
    if isinstance(e, DatabaseUnavailable):  # the shutdown; what was loaded before it stays reported as loaded
        return DRAINING_BODY["message"]
    _log_failure(f"loading a document into session {session_id}", e)
    return LOAD_FAILED


@app.get("/api/sessions/{session_id}/documents")
def get_documents(session_id: str, user: dict = Depends(get_current_user)):
    _require_owned_session(session_id, user)
    try:
        return list_papers(session_id, user["id"])
    except Exception as e:
        _log_failure(f"listing the documents of session {session_id}", e)
        raise HTTPException(status_code=500, detail=LIST_FAILED) from None


def _may_upload(
    session_id: str,
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
) -> None:
    """Everything that can refuse an upload without reading it."""
    _refuse_while_draining()
    _require_owned_session(session_id, user)


async def _uploaded(request: Request, _allowed: None = Depends(_may_upload)) -> AsyncIterator[list[UploadFile]]:
    """The files of an upload. A dependency, and not a File() parameter:
    FastAPI would read that one before any check above."""
    try:
        async with received_files(request) as files:
            if not files:
                raise RequestValidationError([{"type": "missing", "loc": ("body", "files"), "msg": "", "input": None}])
            yield files
    except UploadRejected as e:
        raise HTTPException(status_code=e.code, detail=str(e)) from None


UPLOAD_FORM = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["files"],
    "properties": {"files": {"type": "array", "items": {"type": "string", "format": "binary"}}}}}}}}


@app.post("/api/sessions/{session_id}/documents/files", openapi_extra=UPLOAD_FORM)
def upload_files(
    session_id: str,
    user: dict = Depends(get_current_user),
    files: list[UploadFile] = Depends(_uploaded),
):
    # A plain def, so FastAPI runs it in its threadpool: parsing, embedding
    # and Qdrant writes block, and on the event loop they froze every user.
    with _ingesting(session_id, user) as (chat, guard):
        return _upload_files(chat, files, guard)


def _upload_files(chat: ChatDocuments, files: list[UploadFile], guard: Callable[[], None]) -> list[dict]:
    results = []
    for index, f in enumerate(files):
        tmp_path = None
        try:
            if index >= guardrails.UPLOAD_MAX_FILES:
                raise UploadRejected(
                    422, f"Too many files in one upload (at most {guardrails.UPLOAD_MAX_FILES})"
                )
            guard()
            # One byte over the limit is enough to know it is too large.
            content = f.file.read(max_file_bytes() + 1)
            title, suffix = validate(f.filename, content)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            docs = load_document(tmp_path)
            for doc in docs:
                doc.metadata["title"] = title
            warnings = _ingest(docs, identity("file", title + suffix), chat, guard)
            results.append({"name": f.filename, "status": "ok", "warnings": warnings})
        except UploadRejected as e:
            results.append(_rejected(f.filename, e))
        except (LockLost, StoreError, HTTPException):
            raise  # the chat is gone, its lock lost or its record unreadable: nothing more is written
        except Exception as e:
            results.append({"name": f.filename, "status": "error", "error": _load_failure(e, chat.session_id)})
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)
    return results


@app.post("/api/sessions/{session_id}/documents/urls")
def load_urls(
    session_id: str,
    req: UrlRequest,
    request: Request,
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
):
    admission.parsed(request)
    with _ingesting(session_id, user) as (chat, guard):
        results = []
        for url in req.urls:
            try:
                guard()
                docs = load_webpage(url)
                warnings = _ingest(docs, identity("url", url), chat, guard)
                results.append({"name": url, "status": "ok", "warnings": warnings})
            except UploadRejected as e:
                results.append(_rejected(url, e))
            except (LockLost, StoreError, HTTPException):
                raise
            except Exception as e:
                results.append({"name": url, "status": "error", "error": _load_failure(e, session_id)})
        return results


@app.post("/api/sessions/{session_id}/documents/arxiv")
def load_arxiv_paper(
    session_id: str,
    req: ArxivRequest,
    request: Request,
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
):
    admission.parsed(request)
    with _ingesting(session_id, user) as (chat, guard):
        try:
            arxiv_id = find_arxiv_id(req.query.strip())
            docs = load_arxiv(arxiv_id)
            loaded_title = docs[0].metadata.get("title") if docs else req.query.strip()
            warnings = _ingest(docs, identity("arxiv", arxiv_id), chat, guard)
            return {"name": loaded_title, "status": "ok", "warnings": warnings}
        except UploadRejected as e:
            raise HTTPException(status_code=e.code, detail=str(e))
        except (LockLost, StoreError, HTTPException, DatabaseUnavailable):
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=_load_failure(e, session_id)) from None


# ── Long-term memory ────────────────────────────────────────────────────────

FACT_FIELDS = ("id", "fact", "category", "source_session_id", "created_at", "updated_at", "verification_status")
EPISODE_FIELDS = ("id", "session_id", "summary", "topics", "papers", "turn_count", "started_at", "updated_at")


@app.get("/api/memory")
def get_memory(user: dict = Depends(get_current_user)):
    """Everything the assistant currently remembers about the caller."""
    facts = memory_store.active_facts(user["id"])
    episodes = memory_store.list_episodes(user["id"])
    return {
        "facts": [{k: f[k] for k in FACT_FIELDS} for f in facts],
        "episodes": [{k: e[k] for k in EPISODE_FIELDS} for e in episodes],
    }


@app.delete("/api/memory/facts/{fact_id}")
def delete_memory_fact(fact_id: str, user: dict = Depends(get_current_user)):
    # Scoped by user id, so another user's fact is indistinguishable from a
    # missing one.
    if not forget_fact(user["id"], fact_id):
        raise HTTPException(status_code=404, detail="Fact not found")
    return {"id": fact_id, "deleted": True}


FORGET_INCOMPLETE = "Your memory could not be fully deleted. Please try again."


@app.delete("/api/memory")
def delete_memory(user: dict = Depends(get_current_user)):
    """Forget everything: facts, episodes and the turn log, plus their vectors."""
    try:
        forget_user(user["id"])
    except Exception as e:
        # Rows go first, so a retry only has vectors left to remove.
        _log_failure("clearing a user's memory index", e)
        raise HTTPException(status_code=502, detail=FORGET_INCOMPLETE) from None
    return {"deleted": True}


# ── Static frontend (production build, served if present) ──────────────────

_frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():

    class SPAStaticFiles(StaticFiles):
        """Serve index.html for unknown paths so client-side routes like
        /login survive a hard refresh or a pasted link."""

        async def get_response(self, path: str, scope):
            response = await super().get_response(path, scope)
            if response.status_code == 404:
                return await super().get_response("index.html", scope)
            return response

    app.mount("/", SPAStaticFiles(directory=_frontend_dist, html=True), name="frontend")
