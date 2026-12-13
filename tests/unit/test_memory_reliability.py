"""Consolidation reliability: retry backoff, abandonment, poison batches,
exact vector cleanup and stable source ids. Fakes only."""

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.exceptions import OutputParserException

from backend import maintenance
from backend.memory import consolidate, store, vectors
from backend.models import EpisodeSummary, ExtractedFacts, FactVerdicts
from tests.memory_fakes import SUMMARY, approve_all, extracted

USER = "user-a"
SESSION = "s-1"
POISON = "POISON-TURN"


def turns(user_id=USER) -> list[dict]:
    with store.connection() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM turn_log WHERE user_id = ? ORDER BY id", (user_id,))]


def make_due():
    with store.transaction() as conn:
        conn.execute("UPDATE turn_log SET next_attempt_at = NULL")


def facts() -> list[str]:
    return sorted(f["fact"] for f in store.active_facts(USER))


def fact_for(message: str):
    """The fact a fake extractor finds in a message "I work on <topic>."."""
    topic = message.removeprefix("I work on ").rstrip(".")
    return extracted(f"Works on {topic}.", "research_interest", f"I work on {topic}", value=topic)


class PoisonLLM:
    """Summarizer, extractor and validator in one. The extractor's output is
    malformed whenever a POISON turn is in its batch; every model call is
    counted, so a test can see which turns were paid for."""

    def __init__(self, make_llm):
        self.extract_batches: list[str] = []

        def extract(messages):
            batch = messages[-1]["content"]
            self.extract_batches.append(batch)
            if POISON in batch:
                raise OutputParserException("malformed output")
            lines = [line.split(". ", 1)[1] for line in batch.split("\n")[1:]]
            return ExtractedFacts(facts=[
                fact_for(m).model_copy(update={"source_turn": i + 1}) for i, m in enumerate(lines)
            ])

        self.llm = make_llm({EpisodeSummary: [SUMMARY], ExtractedFacts: [extract], FactVerdicts: [approve_all]})


def consolidate_with(llm, qdrant, emb) -> int:
    return consolidate.consolidate_user(USER, client=qdrant, embeddings=emb, llm=llm)


# ── Transient failures: backoff, then abandon after about a day ─────────────

def test_the_retry_ladder_and_abandonment():
    expected = [1, 5, 30, 120, 360, 360, 360, 360]  # minutes after failures 1..8
    assert [consolidate._retry_delay(n) / timedelta(minutes=1) for n in range(1, 9)] == expected
    # The 9th failure is the first whose waits reach 24 h (26 h 36 min).
    assert consolidate._waited(8) < consolidate.RETRY_WINDOW <= consolidate._waited(9)


def test_transient_failures_back_off_and_abandon_after_the_window(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, ["I work on robotics."])
    llm = make_llm({EpisodeSummary: [RuntimeError("model down")]})
    for attempt in range(1, 10):
        before = datetime.now(UTC)
        assert consolidate_with(llm, qdrant, emb) == 0
        [turn] = turns()
        assert turn["attempts"] == attempt and turn["consolidated"] == 0
        if attempt < 9:
            assert turn["abandoned_at"] is None
            wait = datetime.fromisoformat(turn["next_attempt_at"]) - before
            assert consolidate._retry_delay(attempt) <= wait < consolidate._retry_delay(attempt) + timedelta(seconds=5)
            assert store.pending_turns(USER) == []  # waiting
            make_due()
    assert turn["abandoned_at"] is not None
    calls = len(llm.calls)
    assert consolidate_with(llm, qdrant, emb) == 0 and len(llm.calls) == calls  # never tried again


def test_waiting_and_abandoned_turns_do_not_trigger_consolidation(seed):
    seed.turns(USER, SESSION, ["I work on robotics."] * 6)
    assert consolidate.should_consolidate(USER)
    later = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    with store.transaction() as conn:
        conn.execute("UPDATE turn_log SET next_attempt_at = ? WHERE id IN (SELECT id FROM turn_log LIMIT 3)", (later,))
        conn.execute("UPDATE turn_log SET abandoned_at = ? WHERE id IN (SELECT id FROM turn_log LIMIT 3 OFFSET 3)",
                     (store.now_iso(),))
    assert not consolidate.should_consolidate(USER, now=datetime.now(UTC))
    assert store.pending_turns(USER) == []
    assert len(store.pending_turns(USER, now=(datetime.now(UTC) + timedelta(minutes=6)).isoformat())) == 3


# ── Permanent failures: split, find the poison, keep the rest ───────────────

def test_a_poison_turn_is_split_out_and_the_rest_of_the_batch_is_stored(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, ["I work on robotics.", f"I work on {POISON}.", "I work on SLAM."])
    fake = PoisonLLM(make_llm)
    assert consolidate_with(fake.llm, qdrant, emb) == 2  # each good turn on its own
    assert facts() == ["Works on SLAM.", "Works on robotics."]
    # The batch once, then each turn alone.
    assert len(fake.extract_batches) == 4 and POISON in fake.extract_batches[0]
    good, poison, good2 = turns()
    assert good["consolidated"] == good2["consolidated"] == 1
    assert poison["consolidated"] == 0 and poison["abandoned_at"] is None
    assert poison["attempts"] == 1 and poison["failure_hash"] == consolidate._failure_hash(poison)


def test_a_turn_that_fails_alone_twice_is_abandoned_and_never_paid_for_again(seed, qdrant, emb, make_llm):
    seed.turns(USER, SESSION, ["I work on robotics.", f"I work on {POISON}."])
    fake = PoisonLLM(make_llm)
    consolidate_with(fake.llm, qdrant, emb)
    make_due()
    # A new turn arrives: the suspect runs on its own, not in the new batch.
    seed.turns(USER, SESSION, ["I work on lidar."])
    fake.extract_batches.clear()
    assert consolidate_with(fake.llm, qdrant, emb) == 1
    assert [POISON in b for b in fake.extract_batches] == [False, True]
    assert facts() == ["Works on lidar.", "Works on robotics."]
    poison = turns()[1]
    assert poison["abandoned_at"] is not None and poison["attempts"] == 2

    make_due()
    fake.extract_batches.clear()
    assert consolidate_with(fake.llm, qdrant, emb) == 0
    assert fake.extract_batches == []


def test_new_prompt_versions_give_a_suspect_turn_a_fresh_chance(seed, qdrant, emb, make_llm, monkeypatch):
    seed.turns(USER, SESSION, [f"I work on {POISON}."])
    fake = PoisonLLM(make_llm)
    consolidate_with(fake.llm, qdrant, emb)
    make_due()
    monkeypatch.setattr(consolidate, "PROMPT_VERSIONS", {**consolidate.PROMPT_VERSIONS, "extract": "extract-v3"})
    consolidate_with(fake.llm, qdrant, emb)
    [turn] = turns()
    assert turn["abandoned_at"] is None and turn["attempts"] == 2
    assert turn["failure_hash"] == consolidate._failure_hash(turn)


# ── Resetting abandoned turns (maintenance flag) ────────────────────────────

def test_retry_abandoned_memory_is_a_dry_run_unless_applied(seed, capsys):
    seed.turns(USER, SESSION, ["I work on robotics.", "I work on SLAM."])
    first = turns()[0]
    store.abandon_turn(USER, first["id"], attempts=9, failure_hash="h")

    assert maintenance.main(["--retry-abandoned-memory"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("DRY RUN") and "1 abandoned memory turn(s)" in out
    assert turns()[0]["abandoned_at"] is not None

    assert maintenance.main(["--retry-abandoned-memory", "--apply"]) == 0
    assert "1 abandoned memory turn(s)" in capsys.readouterr().out
    reset = turns()[0]
    assert (reset["abandoned_at"], reset["attempts"], reset["next_attempt_at"], reset["failure_hash"]) == (
        None, 0, None, None)
    assert len(store.pending_turns(USER)) == 2


@pytest.mark.parametrize("other", ["--prune-checkpoints", "--expire-chats", "--vacuum"])
def test_retry_abandoned_memory_runs_on_its_own(other):
    with pytest.raises(SystemExit):
        maintenance.main(["--retry-abandoned-memory", other])


# ── Vector cleanup is exact ─────────────────────────────────────────────────

def point_ids(client, collection) -> set[str]:
    try:
        points, _ = client.scroll(collection, limit=100)
    except Exception:
        return set()
    return {str(p.id) for p in points}


def test_a_failed_unit_removes_only_the_points_it_wrote(seed, qdrant, emb, make_llm, monkeypatch):
    mine = seed.fact(USER, "Works on SLAM.")
    theirs = seed.fact("user-b", "Works on proteins.")
    seed.episode("user-b", "s-b", "Bob studied proteins.")
    before_facts = point_ids(qdrant, vectors.SEMANTIC_COLLECTION)
    before_episodes = point_ids(qdrant, vectors.EPISODIC_COLLECTION)

    def episode_upsert_fails(*args, **kwargs):
        raise RuntimeError("qdrant write failed")

    monkeypatch.setattr(vectors, "upsert_episode", episode_upsert_fails)
    seed.turns(USER, SESSION, ["I work on robotics."])
    llm = make_llm({
        EpisodeSummary: [SUMMARY],
        ExtractedFacts: [ExtractedFacts(facts=[fact_for("I work on robotics.")])],
        FactVerdicts: [approve_all],
    })
    assert consolidate_with(llm, qdrant, emb) == 0
    # The new fact's point was written, then removed; nothing else was touched.
    assert point_ids(qdrant, vectors.SEMANTIC_COLLECTION) == before_facts >= {mine, theirs}
    assert point_ids(qdrant, vectors.EPISODIC_COLLECTION) == before_episodes
    assert facts() == ["Works on SLAM."]


# ── Source ids are never reused ─────────────────────────────────────────────

def test_turn_ids_are_never_reused_after_pruning_or_forgetting(seed):
    old = seed.turns(USER, SESSION, ["one", "two", "three"])
    store.delete_old_turns(consolidated_before="9999", any_before="9999")  # prune everything
    after_prune = seed.turns(USER, SESSION, ["four"])
    store.delete_user_memory(USER)
    after_forget = seed.turns(USER, SESSION, ["five"])
    assert max(old) < after_prune[0] < after_forget[0]
