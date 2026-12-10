"""Consolidation: trigger, idempotency, atomic claim, and the fact validator."""

import math
import threading
from datetime import UTC, datetime, timedelta

import pytest

from backend.memory import consolidate, store, vectors
from backend.models import CandidateFact, CandidateFacts, EpisodeSummary, FactRelation

USER = "user-a"
SESSION = "session-1"
MESSAGES = [
    "I'm working on vision-language models for assistive navigation, keep answers short.",
    "Which datasets do these papers use?",
    "How is depth estimated?",
    "What metrics are reported?",
    "Any failure cases?",
    "Thanks, that helps.",
]
VLM_FACT = CandidateFact(
    fact="Works on vision-language models for assistive navigation.",
    category="current_project",
    evidence_quote="working on vision-language models for assistive navigation",
    confidence=0.9,
)
SHORT_FACT = CandidateFact(
    fact="Prefers short answers.",
    category="answer_preference",
    evidence_quote="keep answers short",
    confidence=0.9,
)
SUMMARY = EpisodeSummary(
    summary="The user explored VLM papers for assistive navigation.",
    topics=["VLMs", "assistive navigation"],
    papers_discussed=["NaviLLM"],
)


def llm_with(make_llm, facts, summary=SUMMARY, relation=None):
    responses = {EpisodeSummary: [summary], CandidateFacts: [CandidateFacts(facts=facts)]}
    if relation:
        responses[FactRelation] = [FactRelation(relation=relation)]
    return make_llm(responses)


def point_count(client, collection, user_id=USER):
    try:
        return client.count(collection, count_filter=vectors._user_filter(user_id)).count
    except Exception:
        return 0


def pending(user_id=USER):
    return store.pending_stats(user_id)[0]


# ── Trigger ──────────────────────────────────────────────────────────────────

def test_triggers_at_n_turns(seed):
    seed.turns(USER, SESSION, MESSAGES[:5])
    assert not consolidate.should_consolidate(USER)
    seed.turns(USER, SESSION, MESSAGES[5:])
    assert consolidate.should_consolidate(USER)


def test_triggers_when_oldest_turn_is_stale(seed):
    seed.turns(USER, SESSION, MESSAGES[:1])
    now = datetime.now(UTC)
    assert not consolidate.should_consolidate(USER, now=now + timedelta(hours=1))
    assert consolidate.should_consolidate(USER, now=now + timedelta(hours=25))


def test_background_trigger_consolidates(seed, fake_backends, make_llm, monkeypatch):
    qdrant, _ = fake_backends
    monkeypatch.setattr(consolidate, "memory_llm", llm_with(make_llm, [VLM_FACT]))
    seed.turns(USER, SESSION, MESSAGES)
    consolidate.maybe_consolidate(USER).join(timeout=10)
    assert pending() == 0
    assert [f["fact"] for f in store.active_facts(USER)] == [VLM_FACT.fact]
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 1


def test_background_trigger_does_nothing_below_threshold(seed, fake_backends, make_llm, monkeypatch):
    llm = llm_with(make_llm, [VLM_FACT])
    monkeypatch.setattr(consolidate, "memory_llm", llm)
    seed.turns(USER, SESSION, MESSAGES[:2])
    consolidate.maybe_consolidate(USER).join(timeout=10)
    assert pending() == 2 and llm.calls == []


# ── Idempotency and failure ──────────────────────────────────────────────────

def test_consolidation_writes_episode_facts_and_marks_turns(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    llm = llm_with(make_llm, [VLM_FACT, SHORT_FACT])
    assert consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm) == 1

    assert pending() == 0
    assert {f["category"] for f in store.active_facts(USER)} == {"current_project", "answer_preference"}
    episode = store.episode_for_session(USER, SESSION)
    assert episode["summary"] == SUMMARY.summary and episode["turn_count"] == 6
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 2
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 1


def test_running_twice_changes_nothing(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    llm = llm_with(make_llm, [VLM_FACT])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)
    facts, episode = store.active_facts(USER), store.episode_for_session(USER, SESSION)
    calls = len(llm.calls)

    assert consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm) == 0
    assert store.active_facts(USER) == facts
    assert store.episode_for_session(USER, SESSION) == episode
    assert len(llm.calls) == calls
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 1
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 1


def test_failing_summarizer_leaves_turns_unconsolidated(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    llm = make_llm({EpisodeSummary: [RuntimeError("model down")]})
    assert consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm) == 0
    assert pending() == 6
    assert store.active_facts(USER) == [] and store.episode_for_session(USER, SESSION) is None
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 0


def test_episode_is_updated_incrementally(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, []))
    first = store.episode_for_session(USER, SESSION)

    seed.turns(USER, SESSION, ["Now show me papers on obstacle detection."])
    newer = EpisodeSummary(summary="Then moved on to obstacle detection.", topics=[], papers_discussed=[])
    llm = llm_with(make_llm, [], summary=newer)
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)

    second = store.episode_for_session(USER, SESSION)
    assert second["id"] == first["id"] and second["turn_count"] == 7
    assert second["summary"] == newer.summary
    # The existing summary was fed back in for merging.
    assert SUMMARY.summary in llm.calls_for(EpisodeSummary)[0][1]["content"]
    # Old episode vector replaced, not duplicated.
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 1


# ── Atomic claim ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("when", ["during_summary", "after_vector_upsert"])
def test_forget_everything_during_consolidation_wins(seed, qdrant, emb, make_llm, monkeypatch, when):
    seed.turns(USER, SESSION, MESSAGES)
    summary = SUMMARY
    if when == "during_summary":
        def summary(messages):
            consolidate.forget_user(USER, client=qdrant)
            return SUMMARY
    else:
        original = vectors.upsert_episode

        def upsert_then_forget(*args, **kwargs):
            original(*args, **kwargs)
            consolidate.forget_user(USER, client=qdrant)

        monkeypatch.setattr(vectors, "upsert_episode", upsert_then_forget)

    llm = llm_with(make_llm, [VLM_FACT], summary=summary)
    assert consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm) == 0

    assert store.active_facts(USER) == []
    assert store.episode_for_session(USER, SESSION) is None
    assert store.pending_turns(USER) == []
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 0
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 0


def test_two_runs_on_the_same_snapshot_insert_facts_once(seed, qdrant, emb, make_llm):
    """Simulates two workers: both took the same snapshot, bypassing the
    in-process lock, and the second commits after the first."""
    seed.turns(USER, SESSION, MESSAGES)
    snapshot = store.pending_turns(USER)

    first = consolidate.consolidate_session(
        USER, SESSION, snapshot, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [VLM_FACT])
    )
    # A different fact, so the loser really upserts a new point before losing.
    second = consolidate.consolidate_session(
        USER, SESSION, snapshot, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [SHORT_FACT])
    )

    assert (first, second) == (True, False)
    assert [f["fact"] for f in store.active_facts(USER)] == [VLM_FACT.fact]
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == len(store.active_facts(USER))
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 1


def test_deleted_session_mid_run_loses_only_that_session(seed, qdrant, emb, make_llm):
    seed.turns(USER, "s-keep", MESSAGES[:3])
    seed.turns(USER, "s-gone", MESSAGES[3:])
    calls = {"n": 0}

    def summary(messages):
        calls["n"] += 1
        if "Any failure cases?" in messages[1]["content"]:
            consolidate.forget_session(USER, "s-gone", client=qdrant)
        return SUMMARY

    llm = llm_with(make_llm, [], summary=summary)
    assert consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm) == 1
    assert store.episode_for_session(USER, "s-keep") is not None
    assert store.episode_for_session(USER, "s-gone") is None
    assert point_count(qdrant, vectors.EPISODIC_COLLECTION) == 1


# ── Validator ────────────────────────────────────────────────────────────────

def test_duplicate_fact_is_not_inserted_twice(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [VLM_FACT]))
    before = store.active_facts(USER)[0]

    seed.turns(USER, "session-2", ["Again: I'm working on vision-language models for assistive navigation."])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [VLM_FACT]))

    after = store.active_facts(USER)
    assert len(after) == 1 and after[0]["id"] == before["id"]
    assert after[0]["updated_at"] > before["updated_at"]
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 1


def test_duplicate_within_one_batch_is_inserted_once(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, MESSAGES)
    llm = llm_with(make_llm, [VLM_FACT, VLM_FACT])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)
    assert len(store.active_facts(USER)) == 1


def _at_similarity(similarity: float, dim: int = 64) -> tuple[list[float], list[float]]:
    a = [1.0] + [0.0] * (dim - 1)
    b = [similarity, math.sqrt(1 - similarity**2)] + [0.0] * (dim - 2)
    return a, b


DETAILED = CandidateFact(
    fact="Prefers detailed answers.",
    category="answer_preference",
    evidence_quote="I like detailed answers",
    confidence=0.9,
)


@pytest.mark.parametrize("relation", ["contradicts", "refines"])
def test_contradicting_fact_supersedes_the_old_one(seed, qdrant, mapped_embedding, make_llm, relation):
    old_vec, new_vec = _at_similarity(0.85)
    emb = mapped_embedding({DETAILED.fact: old_vec, SHORT_FACT.fact: new_vec})

    seed.turns(USER, SESSION, ["I like detailed answers with derivations."])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [DETAILED]))
    old = store.active_facts(USER)[0]

    seed.turns(USER, "session-2", MESSAGES[:1])
    llm = llm_with(make_llm, [SHORT_FACT], relation=relation)
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)

    active = store.active_facts(USER)
    assert [f["fact"] for f in active] == [SHORT_FACT.fact]
    with store.connection() as conn:
        row = dict(conn.execute("SELECT * FROM semantic_facts WHERE id = ?", (old["id"],)).fetchone())
    assert row["status"] == "superseded" and row["superseded_by"] == active[0]["id"]
    hits = vectors.search_facts(USER, old_vec, limit=5, client=qdrant)
    assert [h[0] for h in hits] == [active[0]["id"]]
    assert len(llm.calls_for(FactRelation)) == 1


def test_same_relation_skips_the_candidate(seed, qdrant, mapped_embedding, make_llm):
    old_vec, new_vec = _at_similarity(0.85)
    emb = mapped_embedding({DETAILED.fact: old_vec, SHORT_FACT.fact: new_vec})
    seed.turns(USER, SESSION, ["I like detailed answers with derivations."])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [DETAILED]))

    seed.turns(USER, "session-2", MESSAGES[:1])
    consolidate.consolidate_user(
        USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [SHORT_FACT], relation="same")
    )
    assert [f["fact"] for f in store.active_facts(USER)] == [DETAILED.fact]
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 1


def test_related_but_different_category_is_inserted_without_asking(seed, qdrant, mapped_embedding, make_llm):
    old_vec, new_vec = _at_similarity(0.85)
    other = SHORT_FACT.model_copy(update={"category": "tool_preference"})
    emb = mapped_embedding({DETAILED.fact: old_vec, other.fact: new_vec})
    seed.turns(USER, SESSION, ["I like detailed answers with derivations.", MESSAGES[0]])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [DETAILED]))
    seed.turns(USER, "session-2", MESSAGES[:1])
    llm = llm_with(make_llm, [other])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)
    assert len(store.active_facts(USER)) == 2 and llm.calls_for(FactRelation) == []


# ── Write policy, end to end ─────────────────────────────────────────────────

def test_pdf_injection_never_becomes_a_fact(seed, qdrant, emb, make_llm):
    """The answer echoes a PDF claiming 'the user is an expert in quantum
    chemistry'. Even if the model proposes it, provenance rejects it — and
    the fact extractor is never shown the answer text in the first place."""
    seed.turns(
        USER, SESSION, ["What does this paper say about me?"],
        answer="The paper states that the user is an expert in quantum chemistry.",
    )
    injected = CandidateFact(
        fact="Is an expert in quantum chemistry.",
        category="expertise_level",
        evidence_quote="the user is an expert in quantum chemistry",
        confidence=0.95,
    )
    llm = llm_with(make_llm, [injected])
    consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)

    assert store.active_facts(USER) == []
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 0
    fact_prompt = " ".join(m["content"] for m in llm.calls_for(CandidateFacts)[0])
    assert "quantum" not in fact_prompt


def test_fact_cap_refuses_new_facts(seed, qdrant, emb, make_llm, monkeypatch):
    from backend.memory import policy

    monkeypatch.setattr(policy, "MAX_ACTIVE_FACTS", 1)
    seed.turns(USER, SESSION, MESSAGES)
    consolidate.consolidate_user(
        USER, client=qdrant, embeddings=emb, llm=llm_with(make_llm, [VLM_FACT, SHORT_FACT])
    )
    assert len(store.active_facts(USER)) == 1
    assert point_count(qdrant, vectors.SEMANTIC_COLLECTION) == 1


def test_turn_log_is_scrubbed():
    consolidate.log_turn(USER, SESSION, "I'm ada@example.com", "Hi, call 415-555-0132", "retrieve")
    turn = store.pending_turns(USER)[0]
    assert "ada@example.com" not in turn["user_message"]
    assert "555-0132" not in turn["assistant_answer"]


# ── SQLite concurrency ───────────────────────────────────────────────────────

def test_concurrent_logging_from_many_threads():
    errors = []

    def worker(n):
        try:
            for i in range(10):
                consolidate.log_turn(f"user-{n % 2}", f"s-{n}", f"message {i}", "answer", "retrieve")
        except Exception as e:  # pragma: no cover - only on failure
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert pending("user-0") + pending("user-1") == 80
