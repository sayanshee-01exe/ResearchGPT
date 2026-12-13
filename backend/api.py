import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from backend import guardrails, memory, sessions_store, users
from backend.auth import MAX_PASSWORD_BYTES, decode_token, make_token
from backend.btw_handler import handle_btw
from backend.checkpointer import DatabaseUnavailable, as_unavailable, make_checkpointer
from backend.guardrails.input_guard import Decision, blocked_message, check_input
from backend.guardrails import ratelimit
from backend.guardrails.output import StreamRedactor, describe_error, redact
from backend.guardrails.untrusted import scan_chunks
from backend.guardrails.uploads import (
    UploadRejected,
    check_chunk_budget,
    max_file_bytes,
    max_request_bytes,
    validate,
)
from backend.memory import store as memory_store
from backend.memory.consolidate import (
    forget_fact,
    forget_session,
    forget_user,
    log_turn,
    maybe_consolidate,
)
from backend.paper_loader import load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph
from backend.recovery import recover_thread, repaired_view
from backend.thread_lock import BUSY_BODY, ThreadBusy, holding, thread_locks
from backend.vector_store import add_paper, count_chunks, delete_session_vectors, list_papers

logger = logging.getLogger(__name__)

# On shutdown, answers still streaming get this long to finish before the
# checkpoint database is closed under them (they then end with an error
# event, and the next request repairs the thread).
SHUTDOWN_GRACE_S = float(os.environ.get("SHUTDOWN_GRACE_S", "10"))

_streams_lock = threading.Lock()
_active_streams = 0


def active_streams() -> int:
    with _streams_lock:
        return _active_streams


def _stream_started() -> None:
    global _active_streams
    with _streams_lock:
        _active_streams += 1


def _stream_ended() -> None:
    global _active_streams
    with _streams_lock:
        _active_streams -= 1


async def shutdown(grace_s: float | None = None) -> None:
    """Wait (bounded) for streaming answers, then close the checkpoint store."""
    grace_s = SHUTDOWN_GRACE_S if grace_s is None else grace_s
    deadline = time.monotonic() + grace_s
    while active_streams() and time.monotonic() < deadline:
        await anyio.sleep(0.05)
    left = active_streams()
    if left:
        logger.warning("shutting down with %d answer(s) still streaming; they will be interrupted", left)
    await anyio.to_thread.run_sync(checkpoints.close)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await shutdown()


app = FastAPI(title="ResearchGPT API", lifespan=lifespan)


@app.exception_handler(ThreadBusy)
async def thread_busy(request: Request, exc: ThreadBusy) -> JSONResponse:
    """Another request is answering (or deleting) this thread. Not queued."""
    return JSONResponse(status_code=409, content=BUSY_BODY)


UNAVAILABLE_BODY = {
    "code": "service_unavailable",
    "message": "The service is temporarily unavailable. Please try again in a moment.",
}


@app.exception_handler(DatabaseUnavailable)
async def database_unavailable(request: Request, exc: DatabaseUnavailable) -> JSONResponse:
    """The checkpoint database is unreachable or has no free connection."""
    logger.warning("checkpoint database unavailable (%s) for %s", exc.reason, request.url.path)
    return JSONResponse(status_code=503, content=UNAVAILABLE_BODY, headers={"Retry-After": "5"})


def _raise_if_database_down(error: Exception) -> None:
    unavailable = as_unavailable(error)
    if unavailable is not None:
        raise unavailable from error


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Refuse an oversized upload before its body is parsed and spooled to
    disk. Only works when the client sends Content-Length; a reverse proxy
    limit is the real backstop."""
    if request.method == "POST" and request.url.path.endswith("/documents/files"):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > max_request_bytes():
            return JSONResponse(
                status_code=413,
                content={"detail": f"Upload too large: at most {guardrails.UPLOAD_MAX_FILES} files "
                                   f"of {guardrails.UPLOAD_MAX_MB:g} MB each"},
            )
    return await call_next(request)


SESSIONS_FILE = Path(os.environ.get("PAPEER_SESSIONS_FILE", "sessions.json"))
_rename_llm = ChatOpenAI(model="gpt-5.4-mini")
# SQLite unless DATABASE_URL is set (backend/checkpointer.py); an unusable
# DATABASE_URL stops startup here.
checkpoints = make_checkpointer(sqlite_path=os.environ.get("PAPEER_CHECKPOINTS_FILE", "checkpoints.db"))
graph = build_graph(checkpointer=checkpoints.saver)


# ── Session metadata persistence ────────────────────────────────────────────

# backend/sessions_store.py: the maintenance command writes this file too, so
# every read-modify-write takes its cross-process lock; saves are atomic, so a
# plain read needs none.
LEGACY_OWNER = sessions_store.LEGACY_OWNER


def load_sessions() -> dict:
    return sessions_store.load(SESSIONS_FILE)


def update_sessions(fn):
    return sessions_store.update(SESSIONS_FILE, fn)


def generate_session_name(first_message: str) -> str:
    try:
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
        return response.content.strip()
    except Exception as e:
        logger.warning("session naming failed, using 'New Session': %s", describe_error(e))
        return "New Session"


def _serialize_state(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if k == "messages":
            out[k] = [
                {
                    "type": type(m).__name__,
                    "content": (
                        m.content[:300]
                        if isinstance(m.content, str)
                        else repr(m.content)[:300]
                    ),
                }
                for m in (v or [])
            ]
        elif k == "retrieved_docs":
            out[k] = [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in (v or [])
            ]
        else:
            out[k] = v
    return out


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _guard(decision: Decision, user_id: str, endpoint: str) -> dict:
    """Debug info for a guarded message, and a log line that never contains
    the message itself."""
    debug = {"action": decision.action, "reasons": decision.reasons}
    if decision.action != "allow":
        logger.warning(
            "guard: %s %s message from user %s (%d chars): %s",
            decision.action, endpoint, user_id, len(decision.text), ", ".join(decision.reasons),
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
            raise ValueError(
                f"Password must be at most {MAX_PASSWORD_BYTES} bytes "
                f"(non-ASCII characters count as more than one byte)"
            )
        return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=254)
    password: str


@app.get("/api/health")
def health():
    return {"status": "ok"}


# ── Auth ─────────────────────────────────────────────────────────────────────

INVALID_CREDENTIALS = "Incorrect email or password"


def _unauthorized(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def get_current_user(authorization: str | None = Header(default=None)) -> dict:
    """Resolve the bearer token to a user, or raise 401."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise _unauthorized()
    user_id = decode_token(authorization[len("bearer "):].strip())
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


class ChatSlot:
    """One of the user's concurrent chat streams; release() is idempotent."""

    def __init__(self, user_id: str, lease: str):
        self.user_id, self.lease, self.released = user_id, lease, False

    def release(self) -> None:
        if not self.released:
            self.released = True
            ratelimit.chat_slots.release(self.user_id, self.lease)


def chat_rate_limit(user: dict = Depends(get_current_user)) -> ChatSlot:
    """Chat and /btw: a concurrent-stream slot, then the per-minute window.
    A refused request does not count against the window."""
    user_id = user["id"]
    lease, wait = ratelimit.chat_slots.acquire(
        user_id, guardrails.RATE_CHAT_CONCURRENT, guardrails.RATE_CHAT_LEASE_S
    )
    if lease is None:
        raise _too_many(
            wait, f"At most {guardrails.RATE_CHAT_CONCURRENT} answers can stream at once."
        )
    wait = ratelimit.chat_window.hit(user_id, guardrails.RATE_CHAT_PER_MIN, 60)
    if wait is not None:
        ratelimit.chat_slots.release(user_id, lease)
        raise _too_many(wait, f"At most {guardrails.RATE_CHAT_PER_MIN} messages per minute.")
    return ChatSlot(user_id, lease)


def ingest_rate_limit(user: dict = Depends(get_current_user)) -> None:
    """Files, URLs and arXiv share one hourly window."""
    wait = ratelimit.ingest_window.hit(user["id"], guardrails.RATE_INGEST_PER_HOUR, 3600)
    if wait is not None:
        raise _too_many(
            wait, f"At most {guardrails.RATE_INGEST_PER_HOUR} document loads per hour."
        )


class ClosingStreamingResponse(StreamingResponse):
    """Closes its body iterator however the stream ends. When the client goes
    away (ASGI 2.4: OSError on send) Starlette leaves the iterator suspended,
    so the clean-up in it would wait for garbage collection."""

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


async def _in_thread(events: Iterator[str]) -> AsyncIterator[str]:
    """A sync event generator, one step at a time in a worker thread, closed
    however iteration ends. A cancelled step is waited for (run_sync is not
    cancellable), so once this has closed, the graph has stopped writing.
    Starlette's iterate_in_threadpool never closes the generator."""
    done = object()
    try:
        while True:
            event = await anyio.to_thread.run_sync(next, events, done)
            if event is done:
                return
            yield event
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(events.close)


def _holding(
    make_response: Callable[[], StreamingResponse],
    releases: tuple[Callable[[], None], ...],
    renew: Callable[[], None] | None = None,
) -> StreamingResponse:
    """A streaming response that runs `releases` once its stream has stopped:
    done, failed, cancelled or the client gone; at once if building it fails.
    `renew` runs on every event, so a lock's expiry is an idle timeout. A
    stream that never starts is covered by the leases' expiry."""
    def release_all() -> None:
        for release in releases:
            release()

    try:
        response = make_response()
    except BaseException:
        release_all()
        raise
    body = response.body_iterator
    _stream_started()

    async def released_at_end():
        try:
            async for chunk in body:
                if renew is not None:
                    renew()
                yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await body.aclose()  # the graph has stopped before the lock goes
            try:
                release_all()
            finally:
                _stream_ended()

    response.body_iterator = released_at_end()
    return response


@app.post("/api/auth/signup", status_code=201)
def signup(req: SignupRequest):
    try:
        user = users.create_user(req.email, req.name, req.password)
    except users.EmailAlreadyRegistered:
        raise HTTPException(status_code=409, detail="Email is already registered")
    return {"token": make_token(user["id"]), "user": user}


@app.post("/api/auth/login")
def login(req: LoginRequest):
    user = users.authenticate(req.email, req.password)
    if user is None:
        # One message for both unknown-email and wrong-password so the endpoint
        # cannot be used to enumerate registered accounts.
        raise _unauthorized(INVALID_CREDENTIALS)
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
    return sorted(owned, key=lambda s: s["created_at"], reverse=True)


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


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user: dict = Depends(get_current_user)):
    """Remove a thread along with its embeddings and its conversation history.
    Not while it is answering: 409, like a second chat request."""
    _require_owned_session(session_id, user)
    with holding(thread_locks, session_id):
        return _delete_session(session_id, user)


def _delete_session(session_id: str, user: dict) -> dict:
    """The papers first: if Qdrant refuses, the session is kept so the user
    can retry (deleting the record first would orphan the collection). Then
    the checkpoint (chat history, keyed by thread id) and the session's
    episode, turn log and facts. The record is marked "deleting" meanwhile
    (sessions_store.delete_chat), so the chat is gone to every other request,
    and a crash midway is finished by the maintenance command."""
    try:
        result = sessions_store.delete_chat(
            session_id,
            path=SESSIONS_FILE,
            mark=sessions_store.DELETING,
            delete_vectors=delete_session_vectors,
            delete_checkpoint=graph.checkpointer.delete_thread,
            forget_memory=lambda: forget_session(user["id"], session_id),
        )
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Could not delete this thread's paper embeddings, so nothing was removed: {e}",
        )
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
        _raise_if_database_down(e)
        return []
    if not state or not state.values:
        return []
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
            chats.append({"role": "assistant", "content": content, "turn": turn, "graph_state": {}})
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
    user: dict = Depends(get_current_user),
    slot: ChatSlot = Depends(chat_rate_limit),
):
    # One request per thread: a second one gets 409 at once (backend/thread_lock.py).
    try:
        session = _require_owned_session(session_id, user)
        token = thread_locks.acquire(session_id)
        if token is None:
            raise ThreadBusy(session_id)
    except BaseException:
        slot.release()
        raise
    try:
        # Recorded before the graph runs: expiry skips a chat whose
        # last_active changed, and a chat already being deleted is gone, so
        # its checkpoint is never written again.
        if not sessions_store.touch(SESSIONS_FILE, session_id):
            raise HTTPException(status_code=404, detail="Session not found")
    except HTTPException:
        thread_locks.release(session_id, token)
        slot.release()
        raise
    except Exception as e:
        logger.error("could not record activity for session %s: %s", session_id, describe_error(e))
    try:
        # Postgres: 503 now, rather than an error event once the stream has started.
        checkpoints.check_available()
    except DatabaseUnavailable:
        thread_locks.release(session_id, token)
        slot.release()
        raise
    return _holding(
        lambda: _chat_response(session_id, session, req, user),
        releases=(
            lambda: _touch_finished(session_id),
            lambda: thread_locks.release(session_id, token),
            slot.release,
        ),
        renew=lambda: thread_locks.renew(session_id, token),
    )


def _touch_finished(session_id: str) -> None:
    """last_active when the turn ends, however it ends; never breaks it."""
    try:
        sessions_store.touch(SESSIONS_FILE, session_id)
    except Exception as e:
        logger.error("could not record activity for session %s: %s", session_id, describe_error(e))


TURN_FAILED_MESSAGE = "Something went wrong while answering. Please ask again."


def _chat_response(session_id: str, session: dict, req: ChatRequest, user: dict) -> StreamingResponse:
    is_first_message = not session.get("is_named")
    decision = check_input(req.message)
    guard_debug = _guard(decision, user["id"], "chat")
    if decision.blocked:
        # Never reaches the graph, the session-naming model or memory.
        return ClosingStreamingResponse(
            _blocked_stream(decision, guard_debug, session_name=None),
            media_type="text/event-stream",
        )
    message = decision.text

    def turn_events():
        config = {"configurable": {"thread_id": session_id}}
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
        redactor = StreamRedactor()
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
        tail = redactor.flush()
        if tail:
            yield _sse({"type": "token", "content": tail})

        final_values = graph.get_state(config).values
        # The node's answer has been through the citation check and redaction;
        # the streamed text has not had the citation check. Prefer the former.
        response_text = redact(final_values.get("answer") or response_text or "No response generated.")

        state_snapshot = _serialize_state(final_values)
        if "answer" in state_snapshot:
            state_snapshot["answer"] = response_text  # the filtered answer, as sent

        # Feed the write path. Logging is a single insert; consolidation (and
        # even deciding whether it is due) happens on a background thread.
        # Flagged turns are kept out: they could plant instructions in memory.
        if memory.MEMORY_ENABLED and user.get("id") and not decision.flagged:
            try:
                log_turn(user["id"], session_id, message, response_text, final_values.get("route"))
                maybe_consolidate(user["id"])
            except Exception:
                logger.exception("could not log turn for long-term memory")

        session_name = None
        if is_first_message:
            session_name = generate_session_name(message)

            def name_it(sessions: dict) -> None:
                record = sessions.get(session_id)
                if record is not None and not sessions_store.is_marked(record):
                    record["name"] = session_name
                    record["is_named"] = True

            update_sessions(name_it)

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
        A closed stream (client gone) raises GeneratorExit, not caught here."""
        try:
            yield from turn_events()
        except Exception as e:
            logger.error("chat turn failed for session %s: %s", session_id, describe_error(e))
            logger.debug("chat turn failure traceback", exc_info=True)
            yield _sse({"type": "error", "message": TURN_FAILED_MESSAGE})

    return ClosingStreamingResponse(_in_thread(event_stream()), media_type="text/event-stream")


# ── /btw side channel (streaming) ───────────────────────────────────────────

@app.post("/api/btw")
def btw(
    req: BtwRequest,
    user: dict = Depends(get_current_user),
    slot: ChatSlot = Depends(chat_rate_limit),
):
    return _holding(lambda: _btw_response(req, user), releases=(slot.release,))


def _btw_response(req: BtwRequest, user: dict) -> StreamingResponse:
    decision = check_input(req.message)
    guard_debug = _guard(decision, user["id"], "btw")
    if decision.blocked:
        return ClosingStreamingResponse(_blocked_stream(decision, guard_debug), media_type="text/event-stream")

    def event_stream():
        query = decision.text.strip()
        if not query:
            yield _sse({"type": "token", "content": "Please add a question after `/btw`."})
            yield _sse({"type": "done"})
            return
        for chunk in handle_btw(query):
            yield _sse({"type": "token", "content": chunk})
        yield _sse({"type": "done"})

    return ClosingStreamingResponse(event_stream(), media_type="text/event-stream")


# ── Documents ────────────────────────────────────────────────────────────────

def _ingest(docs: list, session_id: str, name: str) -> list[str]:
    """Index a loaded document, within the session's chunk budget. Chunks
    that look like instructions to an AI are marked suspicious and reported,
    never dropped."""
    check_chunk_budget(count_chunks(session_id), len(docs))
    warnings = scan_chunks(docs, name)
    add_paper(docs, session_id)
    return warnings


def _rejected(name: str, e: UploadRejected) -> dict:
    return {"name": name, "status": "error", "error": str(e), "code": e.code}


@app.get("/api/sessions/{session_id}/documents")
def get_documents(session_id: str, user: dict = Depends(get_current_user)):
    _require_owned_session(session_id, user)
    try:
        return list_papers(session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sessions/{session_id}/documents/files")
def upload_files(
    session_id: str,
    files: list[UploadFile] = File(...),
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
):
    # A plain def, so FastAPI runs it in its threadpool: parsing, embedding
    # and Qdrant writes block, and on the event loop they froze every user.
    _require_owned_session(session_id, user)
    results = []
    for index, f in enumerate(files):
        tmp_path = None
        try:
            if index >= guardrails.UPLOAD_MAX_FILES:
                raise UploadRejected(
                    422, f"Too many files in one upload (at most {guardrails.UPLOAD_MAX_FILES})"
                )
            # One byte over the limit is enough to know it is too large.
            content = f.file.read(max_file_bytes() + 1)
            title, suffix = validate(f.filename, content)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            docs = load_document(tmp_path)
            for doc in docs:
                doc.metadata["title"] = title
            warnings = _ingest(docs, session_id, f.filename)
            results.append({"name": f.filename, "status": "ok", "warnings": warnings})
        except UploadRejected as e:
            results.append(_rejected(f.filename, e))
        except Exception as e:
            results.append({"name": f.filename, "status": "error", "error": str(e)})
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)
    return results


@app.post("/api/sessions/{session_id}/documents/urls")
def load_urls(
    session_id: str,
    req: UrlRequest,
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
):
    _require_owned_session(session_id, user)
    results = []
    for url in req.urls:
        try:
            docs = load_webpage(url)
            warnings = _ingest(docs, session_id, url)
            results.append({"name": url, "status": "ok", "warnings": warnings})
        except UploadRejected as e:
            results.append(_rejected(url, e))
        except Exception as e:
            results.append({"name": url, "status": "error", "error": str(e)})
    return results


@app.post("/api/sessions/{session_id}/documents/arxiv")
def load_arxiv_paper(
    session_id: str,
    req: ArxivRequest,
    user: dict = Depends(get_current_user),
    _rate: None = Depends(ingest_rate_limit),
):
    _require_owned_session(session_id, user)
    try:
        docs = load_arxiv(req.query.strip())
        loaded_title = docs[0].metadata.get("title") if docs else req.query.strip()
        warnings = _ingest(docs, session_id, loaded_title)
        return {"name": loaded_title, "status": "ok", "warnings": warnings}
    except UploadRejected as e:
        raise HTTPException(status_code=e.code, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Long-term memory ────────────────────────────────────────────────────────

FACT_FIELDS = ("id", "fact", "category", "source_session_id", "created_at", "updated_at")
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


@app.delete("/api/memory")
def delete_memory(user: dict = Depends(get_current_user)):
    """Forget everything: facts, episodes and the turn log, plus their vectors."""
    try:
        forget_user(user["id"])
    except Exception as e:
        # Rows go first, so a retry only has vectors left to remove.
        raise HTTPException(
            status_code=502,
            detail=f"Memory was deleted but its search index could not be cleared; try again: {e}",
        )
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
