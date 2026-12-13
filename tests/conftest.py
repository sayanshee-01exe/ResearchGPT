"""Shared test setup.

Dummy credentials are forced *before* any backend module is imported: those
modules build OpenAI / Qdrant clients at import time and config.py validates
JWT_SECRET on import. load_dotenv() never overrides variables that are
already set, so these win over a real .env and no test can reach a real
service by accident.
"""

import os
import tempfile
from pathlib import Path

os.environ["JWT_SECRET"] = "test-secret-" + "x" * 40
os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"
os.environ["QDRANT_URL"] = "http://127.0.0.1:6333"
os.environ["QDRANT_API_KEY"] = "test-qdrant-key"
os.environ["TAVILY_API_KEY"] = "tvly-test-dummy"
# Default memory DB outside the repo. Each test still gets its own (see the
# memory_db fixture); this only catches a background thread that outlives it.
os.environ["PAPEER_MEMORY_DB"] = os.path.join(tempfile.mkdtemp(prefix="papeer-test-"), "memory.db")
# Memory, guardrail and history settings: drop whatever the shell provides, then pin
# the documented defaults. Being set, they also stop load_dotenv() in the
# backend from bringing back a developer's .env values, so every run sees one
# config.
_PINNED_PREFIXES = ("MEMORY_", "GUARD_", "UPLOAD_", "RATE_", "HISTORY_", "THREAD_LOCK_", "CHAT_")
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
    "RATE_CHAT_LEASE_S": "120",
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
})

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


@pytest.fixture(autouse=True)
def _fresh_rate_limits():
    """Rate-limit state is process-wide; no test may inherit another's."""
    from backend.guardrails import ratelimit

    from backend.thread_lock import thread_locks

    ratelimit.reset_all()
    thread_locks.reset()
    yield
    ratelimit.reset_all()
    thread_locks.reset()


@pytest.fixture(autouse=True)
def _block_network():
    socket_allow_hosts(ALLOWED_HOSTS, allow_unix_socket=True)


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

    def fact(self, user_id, text, category="research_interest", session_id="s-seed") -> str:
        import uuid

        from backend.memory import store, vectors

        fact_id = str(uuid.uuid4())
        with store.transaction() as conn:
            store.insert_fact(
                conn, fact_id=fact_id, user_id=user_id, fact=text, category=category,
                evidence_quote=text, source_session_id=session_id, confidence=0.9,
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

    def turns(self, user_id, session_id, messages, answer="Here is an answer.") -> list[int]:
        from backend.memory.consolidate import log_turn

        return [log_turn(user_id, session_id, m, answer, "retrieve") for m in messages]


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
    monkeypatch.setattr(rag_graph, "llm", ChatOpenAI(model=rag_graph.llm.model_name, api_key=key))
