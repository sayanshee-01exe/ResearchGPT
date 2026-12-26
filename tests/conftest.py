"""Shared test setup.

Dummy credentials are forced *before* any backend module is imported: those
modules build OpenAI / Qdrant clients at import time and config.py validates
JWT_SECRET on import. load_dotenv() never overrides variables that are
already set, so these win over a real .env and no test can reach a real
service by accident.
"""

import functools
import ipaddress
import os
import socket
import tempfile
from pathlib import Path

# First of all: the app's data files, in a temp dir. backend.api opens its
# checkpoint store (and takes the SQLite maintenance lock next to it) at
# import, so without this the suite would open the developer's real
# checkpoints.db. Plain assignments, never setdefault: a value from the shell
# must not win either.
TEST_DATA_DIR = tempfile.mkdtemp(prefix="papeer-test-data-")
os.environ["PAPEER_CHECKPOINTS_FILE"] = os.path.join(TEST_DATA_DIR, "checkpoints.db")
os.environ["PAPEER_SESSIONS_FILE"] = os.path.join(TEST_DATA_DIR, "sessions.json")
os.environ["PAPEER_USERS_FILE"] = os.path.join(TEST_DATA_DIR, "users.json")

os.environ["JWT_SECRET"] = "test-secret-" + "x" * 40
os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"
# A closed loopback port (discard): even a developer's local Qdrant on 6333
# is out of reach. Memory tests use an in-memory client instead.
os.environ["QDRANT_URL"] = "http://127.0.0.1:9"
os.environ["QDRANT_API_KEY"] = "test-qdrant-key"
os.environ["TAVILY_API_KEY"] = "tvly-test-dummy"
# Default memory DB outside the repo. Each test still gets its own (see the
# memory_db fixture); this only catches a background thread that outlives it.
os.environ["PAPEER_MEMORY_DB"] = os.path.join(tempfile.mkdtemp(prefix="papeer-test-"), "memory.db")
# Memory, guardrail and history settings: drop whatever the shell provides, then pin
# the documented defaults. Being set, they also stop load_dotenv() in the
# backend from bringing back a developer's .env values, so every run sees one
# config.
_PINNED_PREFIXES = ("MEMORY_", "GUARD_", "UPLOAD_", "RATE_", "HISTORY_", "THREAD_LOCK_", "CHAT_", "DB_", "SHUTDOWN_", "BODY_")
for _name in [name for name in os.environ if name.startswith(_PINNED_PREFIXES)]:
    del os.environ[_name]
os.environ.update({
    "GUARD_MAX_MESSAGE_CHARS": "4000",
    "GUARD_LLM_CHECK": "false",
    "GUARD_LLM_MODEL": "gpt-5.4-mini",
    "GUARD_LLM_TIMEOUT_S": "3",
    "UPLOAD_MAX_MB": "25",
    "UPLOAD_MAX_FILES": "5",
    "UPLOAD_MAX_CHUNKS_PER_SESSION": "5000",
    "RATE_CHAT_PER_MIN": "20",
    "RATE_INGEST_PER_HOUR": "10",
    "RATE_CHAT_CONCURRENT": "2",
    "RATE_LOGIN_FAILURES": "10",
    "RATE_LOGIN_IP_FAILURES": "50",
    "RATE_SIGNUP_PER_HOUR": "20",
    "RATE_LIMITER_MAX_KEYS": "10000",
    "RATE_TRUSTED_PROXIES": "",
    "RATE_CLIENT_IP_HEADER": "",
    "BODY_MAX_AUTH_KB": "16",
    "BODY_MAX_CHAT_KB": "256",
    "BODY_MAX_JSON_KB": "64",
    "BODY_REQUESTS_PER_MIN": "300",
    "BODY_JSON_PER_KEY": "5",
    "BODY_JSON_USERS": "20",
    "BODY_JSON_ANONYMOUS": "20",
    "BODY_UPLOADS_PER_USER": "2",
    "BODY_UPLOADS_TOTAL": "4",
    "BODY_IDLE_TIMEOUT_S": "15",
    "BODY_JSON_DEADLINE_S": "30",
    "BODY_UPLOAD_DEADLINE_S": "600",
    "MEMORY_ENABLED": "true",
    "MEMORY_MODEL": "gpt-5.4-mini",
    "MEMORY_CONSOLIDATE_EVERY": "6",
    "MEMORY_CONSOLIDATE_AFTER_HOURS": "24",
    "MEMORY_TIMEOUT_S": "3",
    "MEMORY_MAX_CHARS": "3200",
    "MEMORY_TURN_LOG_DAYS": "7",
    "MEMORY_TURN_LOG_MAX_DAYS": "30",
    "MEMORY_QDRANT_TIMEOUT_S": "2",
    "MEMORY_EMBED_TIMEOUT_S": "2",
    "HISTORY_MAX_TOKENS": "6000",
    "HISTORY_ANSWER_MAX_TOKENS": "2000",
    "HISTORY_SUMMARY_MAX_WORDS": "150",
    "HISTORY_SUMMARY_TIMEOUT_S": "6",
    "HISTORY_SUMMARY_MODEL": "gpt-5.4-mini",
    "HISTORY_LAST_TURN_MAX_TOKENS": "1500",
    "THREAD_LOCK_TTL_S": "300",
    "CHAT_TTL_DAYS": "0",
    "CHAT_TURN_DEADLINE_S": "180",
    "CHAT_BTW_DEADLINE_S": "90",
    "CHAT_TITLE_DEADLINE_S": "5",
    "PROVIDER_CONNECT_TIMEOUT_S": "5",
    "PROVIDER_IDLE_TIMEOUT_S": "45",
    "PROVIDER_CALL_DEADLINE_S": "90",
    "PROVIDER_RETRIES": "1",
    "DB_POOL_MAX": "4",
    "DB_POOL_TIMEOUT_S": "5",
    "DB_CONNECT_TIMEOUT_S": "5",
    "SHUTDOWN_GRACE_S": "10",
    "SHUTDOWN_CANCEL_WAIT_S": "5",
    "DB_LOCK_CONNECTIONS_MAX": "16",
    "DB_LOCK_HEARTBEAT_S": "5",
    "DB_LOCK_RELEASE_WAIT_S": "10",
    "DB_ALLOW_POOLER": "0",
    # Set (empty), not removed: load_dotenv() never overrides a set variable,
    # so a developer's .env cannot switch the suite to Postgres.
    "DATABASE_URL": "",
})

# The default suite must never open a Postgres connection. pytest-socket
# cannot stop one (libpq opens its sockets in C), so psycopg's connect, which
# psycopg.connect and the pool both use, refuses unless the test is marked
# `postgres` (those need TEST_DATABASE_URL; see the pg_url fixture).
import psycopg  # noqa: E402

_real_connect = psycopg.Connection.connect.__func__
_postgres_allowed = False


class PostgresNotAllowed(RuntimeError):
    pass


def _guarded_connect(cls, *args, **kwargs):
    if not _postgres_allowed:
        raise PostgresNotAllowed("the default suite must not open a Postgres connection")
    return _real_connect(cls, *args, **kwargs)


psycopg.Connection.connect = classmethod(_guarded_connect)
psycopg.connect = psycopg.Connection.connect

import pytest  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from pytest_socket import socket_allow_hosts  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

EMBED_DIM = 64

# No test may reach the network; only loopback connections are allowed.
# Applied now for collection-time imports, and again before every test
# because pytest-socket lifts its restrictions at each teardown.
ALLOWED_HOSTS = ["127.0.0.1", "::1", "localhost"]
socket_allow_hosts(ALLOWED_HOSTS, allow_unix_socket=True)


# pytest-socket refuses the connection, but by then the name may have been
# looked up, which asks a DNS server outside. So names are refused too.
class LookupNotAllowed(RuntimeError):
    pass


_lookups_allowed = False  # only by real_llm


def _guarded_lookup(real):
    @functools.wraps(real)
    def lookup(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if not (_lookups_allowed or name in (None, "", *ALLOWED_HOSTS)):
            try:
                ipaddress.ip_address(name)
            except ValueError:
                raise LookupNotAllowed(f"the default suite must not look up {name!r}") from None
        return real(host, *args, **kwargs)
    return lookup


for _name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
    setattr(socket, _name, _guarded_lookup(getattr(socket, _name)))


@pytest.fixture(autouse=True)
def _fresh_rate_limits():
    """Rate-limit and chat-lock state is process-wide; no test may inherit
    another's, whatever the order: each test gets its own in-process lock
    (DATABASE_URL is pinned empty), and a shutdown a test ran is undone."""
    import sys

    from backend import lifecycle
    from backend.guardrails import ratelimit
    from backend.thread_lock import InProcessThreadLock, thread_locks

    def not_shutting_down():
        lifecycle.running = lifecycle.Registry()
        api = sys.modules.get("backend.api")
        if api is not None:
            api._shutdown = None

    ratelimit.reset_all()
    thread_locks.install(InProcessThreadLock())
    not_shutting_down()
    yield
    ratelimit.reset_all()
    lock = thread_locks.install(InProcessThreadLock())
    if lock is not None:
        lock.reset()
    not_shutting_down()


@pytest.fixture(autouse=True)
def _block_network():
    socket_allow_hosts(ALLOWED_HOSTS, allow_unix_socket=True)


@pytest.fixture(autouse=True)
def _postgres_guard(request):
    global _postgres_allowed
    _postgres_allowed = request.node.get_closest_marker("postgres") is not None
    yield
    _postgres_allowed = False


# ── Opt-in Postgres tests (pytest -m postgres) ───────────────────────────────

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def approved_test_database(url: str) -> str:
    """TEST_DATABASE_URL must point at a local database whose name ends in
    _test; anything else stops the run before a connection is made."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(url)
    except Exception:
        raise ValueError("TEST_DATABASE_URL is not a valid connection string") from None
    host = info.get("host", "localhost")
    hosts = host.split(",")
    if not all(h in LOCAL_HOSTS or h.startswith("/") for h in hosts):
        raise ValueError(f"TEST_DATABASE_URL host {host!r} is not local (localhost, 127.0.0.1, ::1 or a socket)")
    if not info.get("dbname", "").endswith("_test"):
        raise ValueError("TEST_DATABASE_URL database name must end in _test")
    return url


@pytest.fixture
def pg_url(request):
    """A connection string into a fresh schema of the approved test database,
    dropped afterwards: every table the test creates lives in that schema."""
    import uuid

    from psycopg.conninfo import make_conninfo

    assert request.node.get_closest_marker("postgres"), "pg_url is for @pytest.mark.postgres tests"
    raw = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not raw:
        pytest.skip("TEST_DATABASE_URL is not set")
    try:
        approved_test_database(raw)
    except ValueError as e:
        pytest.exit(f"refusing to run Postgres tests: {e}", returncode=4)
    schema = f"pgtest_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(raw, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        yield make_conninfo(raw, options=f"-c search_path={schema}")
    finally:
        with psycopg.connect(raw, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture(autouse=True)
def memory_db(tmp_path, monkeypatch):
    """Every test gets its own memory database, so nothing writes memory.db
    in the repo — including chat tests that now log turns."""
    from backend.memory import store

    path = tmp_path / "memory.db"
    monkeypatch.setattr(store, "DB_PATH", path)
    return path


@pytest.fixture
def qdrant():
    return QdrantClient(location=":memory:")


@pytest.fixture
def emb():
    return DeterministicFakeEmbedding(size=EMBED_DIM)


@pytest.fixture
def fake_backends(monkeypatch, qdrant, emb):
    """Point the memory modules' *default* Qdrant client and embeddings at
    fakes, for code paths (API, background trigger) that don't take them as
    parameters."""
    from backend import vector_store
    from backend.memory import vectors

    monkeypatch.setattr(vector_store, "qdrant_client", qdrant)
    monkeypatch.setattr(vector_store, "embeddings", emb)
    monkeypatch.setattr(vectors, "recall_embeddings", emb)
    monkeypatch.setattr(vectors, "consolidation_embeddings", emb)
    return qdrant, emb


@pytest.fixture
def indexed(monkeypatch, fake_backends):
    """Documents are really indexed, into in-memory Qdrant with fake
    embeddings. The list holds every chunk written so far, visible or not."""
    from backend import vector_store

    written, insert = [], vector_store.insert

    def recorded(session_id, ingestion, docs, vectors):
        insert(session_id, ingestion, docs, vectors)
        written.extend(docs)

    monkeypatch.setattr(vector_store, "EMBEDDING_DIM", EMBED_DIM)
    monkeypatch.setattr(vector_store, "_indexed_collections", set())
    monkeypatch.setattr(vector_store, "insert", recorded)
    return written


@pytest.fixture
def load_into():
    """Load documents as the app does, holding the chat's lock:
    load_into("s1", docs, name="a.pdf"). The chat is made if there is none."""
    from backend import sessions_store
    from backend.documents import ChatDocuments, identity
    from backend.indexing import index_document
    from backend.thread_lock import holding, thread_locks

    def load(session_id, docs, name="a.pdf", user_id="u1", check=None):
        sessions_store.update(sessions_store.FILE, lambda sessions: sessions.setdefault(
            session_id, {"id": session_id, "user_id": user_id}))
        with holding(thread_locks, session_id) as token:
            index_document(docs, ChatDocuments(session_id, user_id, token), identity("file", name), check)

    return load


class FakeLLM:
    """Stand-in for a chat model used via `.with_structured_output(Schema)`.

    `responses` maps a schema to a queue of canned results. Each call pops the
    next one and the last one repeats. An Exception instance is raised, and a
    callable is called with the messages and its return value used.
    """

    def __init__(self, responses: dict | None = None):
        self.responses = {k: list(v) for k, v in (responses or {}).items()}
        self.calls: list[tuple[type, list]] = []

    def with_structured_output(self, schema):
        llm = self

        class _Bound:
            def invoke(self, messages):
                llm.calls.append((schema, messages))
                queue = llm.responses.get(schema)
                if not queue:
                    raise AssertionError(f"no canned response for {schema.__name__}")
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                if callable(item):
                    return item(messages)
                return item

        return _Bound()

    def calls_for(self, schema) -> list[list]:
        return [messages for s, messages in self.calls if s is schema]


@pytest.fixture
def make_llm():
    return FakeLLM


class MappedEmbedding:
    """Fixed vectors for chosen texts, so a test can place two facts at an
    exact cosine similarity, which random fake vectors cannot do."""

    def __init__(self, mapping: dict[str, list[float]], dim: int = EMBED_DIM):
        self.mapping = mapping
        self.fallback = DeterministicFakeEmbedding(size=dim)

    def embed_query(self, text: str) -> list[float]:
        return self.mapping.get(text) or self.fallback.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def mapped_embedding():
    return MappedEmbedding


class Seeder:
    """Write memory rows + vectors directly, bypassing the summarizer."""

    def __init__(self, client, embeddings):
        self.client = client
        self.embeddings = embeddings

    def fact(
        self, user_id, text, category="research_interest", session_id="s-seed",
        verification_status="verified", **slots,
    ) -> str:
        import uuid

        from backend.memory import store, vectors

        fact_id = str(uuid.uuid4())
        with store.transaction() as conn:
            store.insert_fact(
                conn, fact_id=fact_id, user_id=user_id, fact=text, category=category,
                evidence_quote=text, source_session_id=session_id, confidence=0.9,
                verification_status=verification_status, **slots,
            )
        vectors.upsert_fact(fact_id, user_id, category, self.embeddings.embed_query(text), self.client)
        return fact_id

    def episode(self, user_id, session_id, summary, updated_at=None) -> str:
        import uuid

        from backend.memory import store, vectors

        episode_id, point_id = str(uuid.uuid4()), str(uuid.uuid4())
        with store.transaction() as conn:
            store.write_episode(
                conn, episode_id=episode_id, user_id=user_id, session_id=session_id,
                previous=None, summary=summary, topics=[], papers=[], added_turns=1,
                started_at=store.now_iso(), vector_id=point_id,
            )
            if updated_at:
                conn.execute("UPDATE episodes SET updated_at = ? WHERE id = ?", (updated_at, episode_id))
        vectors.upsert_episode(
            point_id, episode_id, user_id, session_id, self.embeddings.embed_query(summary), self.client
        )
        return episode_id

    def turns(self, user_id, session_id, messages, answer="Here is an answer.", message_at=None) -> list[int]:
        from backend.memory.consolidate import log_turn

        return [log_turn(user_id, session_id, m, answer, "retrieve", message_at) for m in messages]


@pytest.fixture
def seed(qdrant, emb):
    return Seeder(qdrant, emb)


@pytest.fixture
def real_llm(monkeypatch):
    """For tests marked live only: the real answer model, keyed from .env
    (the environment copy is a dummy, see the top of this file). Lifts the
    network block for this test."""
    import pytest_socket
    from dotenv import dotenv_values
    from langchain_openai import ChatOpenAI

    from backend import rag_graph

    key = dotenv_values(Path(__file__).resolve().parents[1] / ".env").get("OPENAI_API_KEY")
    if not key:
        pytest.skip("no OPENAI_API_KEY in .env")
    pytest_socket._remove_restrictions()  # what pytest-socket itself does at teardown
    monkeypatch.setitem(globals(), "_lookups_allowed", True)
    monkeypatch.setattr(rag_graph, "llm", ChatOpenAI(model=rag_graph.llm.model_name, api_key=key))
