"""The conversation-recall route and the summary's sentence-boundary trim.

"What did you tell me at the start?" is about this chat, not the papers: it
is routed without an LLM call, answered from the conversation summary and the
earlier turns only, and never retrieves.
"""

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend import context, memory, rag_graph
from backend.guardrails.output import UNCITED_NOTE
from backend.memory import retrieve, store
from backend.models import RouterDecision

# ── Router ───────────────────────────────────────────────────────────────────

RECALL = [
    "what did you tell me about the limitations at the start?",
    "What did you say about GRPO earlier?",
    "what did you mention before about the dataset",
    "what did you tell me about quantum computing?",
    "What did you say about the datasets?",
    "What did you explain first?",
    "what did we discuss?",
    "What did we talk about so far?",
    "what have we covered",
    "What have we covered so far?",
    "you said earlier that the model overfits, why?",
    "You told me before that GRPO drops the critic",
    "Earlier in this chat you listed some datasets, which ones?",
    "what came up earlier in our conversation about baselines",
    "recap our chat",
    "Summarize our conversation so far",
    "can you summarise this discussion",
]

NOT_RECALL = [
    "what did the authors say about limitations",
    "what did you mean by GRPO",
    "summarize the paper",
    "what does the paper tell us about scaling laws",
    "summarize the discussion section of the paper",
    "What limitations does the paper mention?",
    "Explain the first experiment",
    "what did the paper say first about baselines",
]


@pytest.fixture
def llm_router(monkeypatch):
    """The LLM router, recording whether it was asked."""
    calls = []

    def invoke(q):
        calls.append(q)
        return RouterDecision(route="retrieve")

    monkeypatch.setattr(rag_graph, "router_chain", type("R", (), {"invoke": staticmethod(invoke)})())
    return calls


@pytest.mark.parametrize("query", RECALL)
def test_conversation_questions_route_to_recall_without_an_llm_call(query, llm_router):
    assert rag_graph._route({"corpus": []}, query) == "recall"
    # A Corpus selection does not turn it into a paper question.
    assert rag_graph._route({"corpus": ["Paper A"]}, query) == "recall"
    assert llm_router == []


@pytest.mark.parametrize("query", NOT_RECALL)
def test_paper_questions_and_follow_ups_do_not_route_to_recall(query, llm_router):
    assert rag_graph._route({"corpus": []}, query) != "recall"


# ── recall_answer ────────────────────────────────────────────────────────────

class Recorder:
    def __init__(self, reply="Earlier I said the method needs labelled data."):
        self.calls = []
        self.reply = reply

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply)


class NoSummaryCall:
    def invoke(self, request):
        raise AssertionError("the summary model must not be called")


@pytest.fixture
def model(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(rag_graph, "llm", recorder)
    monkeypatch.setattr(context, "summary_llm", NoSummaryCall())
    return recorder


QUESTION = "what did you tell me about the limitations at the start?"


def turn(question, answer):
    return [HumanMessage(content=question, id=uuid.uuid4().hex), AIMessage(content=answer, id=uuid.uuid4().hex)]


def state(old_turns, *, summary="", memory_context="", memory_debug=None):
    current = HumanMessage(content=QUESTION, id="current")
    return {
        "messages": [m for t in old_turns for m in t] + [current],
        "query": QUESTION, "original_query": QUESTION, "turn_start_id": "current",
        "conversation_summary": summary,
        # The summary step already ran this turn, so prepare_history only cuts.
        "summary_attempt_turn": "current" if summary else None,
        "memory_context": memory_context, "memory_debug": memory_debug or {},
    }


def long_answer(words=3000):
    return "The limitations were " + "detail " * words + "."


SUMMARY = "(Paper A) The assistant said the limitations were <b>small data</b> and cost."


def test_prompt_has_the_escaped_summary_and_the_recent_turns(model):
    values = rag_graph.recall_answer_node(
        state([turn("what are the limitations?", long_answer()), turn("thanks", "You're welcome.")],
              summary=SUMMARY))
    (messages,) = model.calls
    system = messages[0]["content"]
    assert rag_graph.RECALL_SYSTEM in system and rag_graph.CITATION_STYLE not in system
    summary_block = [m for m in messages if isinstance(m, SystemMessage)]
    assert len(summary_block) == 1
    assert "<conversation_summary>" in summary_block[0].content
    assert "&lt;b&gt;small data&lt;/b&gt;" in summary_block[0].content
    assert "<b>" not in summary_block[0].content
    assert summary_block[0].content.startswith(context.UNTRUSTED_CONTENT_RULE)
    assert any(isinstance(m, AIMessage) and m.content == "You're welcome." for m in messages)
    assert messages[-1] == {"role": "user", "content": QUESTION}
    debug = values["memory_debug"]
    assert debug["route"] == "recall" and debug["recall_source"] == "both"
    assert values["answer"] == model.reply and values["messages"][-1].content == model.reply


def test_no_cited_source_note_on_a_recall_answer(model):
    values = rag_graph.recall_answer_node(state([turn("q", "a")]))
    assert values["answer"] == model.reply
    assert UNCITED_NOTE not in values["answer"]


def test_empty_context_gives_the_static_message_with_no_model_call(model):
    values = rag_graph.recall_answer_node(state([]))
    assert values["answer"] == rag_graph.RECALL_EMPTY_ANSWER
    assert values["answer"].startswith("I don't see that earlier in our chat")
    assert model.calls == []
    assert values["memory_debug"]["recall_source"] == "none"
    assert values["messages"][-1].content == rag_graph.RECALL_EMPTY_ANSWER


@pytest.mark.parametrize("answer", ["Small data.", long_answer()], ids=["short", "huge"])
def test_recall_source_is_history_when_only_the_previous_turn_exists(model, answer):
    # Even far over budget the previous turn is sent (shortened), and with no
    # older turn left out the summary is not.
    values = rag_graph.recall_answer_node(
        state([turn("what are the limitations?", answer)], summary=SUMMARY))
    assert values["memory_debug"]["recall_source"] == "history"
    (messages,) = model.calls
    assert any(isinstance(m, HumanMessage) and m.content == "what are the limitations?" for m in messages)
    assert not any(isinstance(m, SystemMessage) for m in messages)


def test_stored_answer_preference_is_the_last_instruction(model):
    rag_graph.recall_answer_node(state(
        [turn("q", "a")],
        memory_context="<user_memory>\n- [answer_preference] Prefers short answers\n</user_memory>",
        memory_debug={"has_answer_preference": True, "answer_preference": "short"}))
    system = model.calls[0][0]["content"]
    assert "Prefers short answers" in system
    assert system.endswith(rag_graph.ANSWER_PREFERENCE_RULE)
    # The same length shapes as the other routes.
    assert rag_graph.SHORT_LIMITS in system and rag_graph.DETAILED_LIMITS in system


def test_length_fields_follow_the_stored_preference(model):
    values = rag_graph.recall_answer_node(state(
        [turn("q", "a")],
        memory_context="<user_memory>\n- [answer_preference] Prefers short answers\n</user_memory>",
        memory_debug={"has_answer_preference": True, "answer_preference": "short"}))
    assert values["memory_debug"]["length_mode"] == "short"


# ── Memory on the recall route: SQLite only ──────────────────────────────────

def seed_fact(user_id, text, category):
    with store.transaction() as conn:
        store.insert_fact(
            conn, fact_id=str(uuid.uuid4()), user_id=user_id, fact=text, category=category,
            evidence_quote=text, source_session_id="s-seed", confidence=0.9, verification_status="verified",
        )


class NoQdrant:
    def __getattr__(self, name):
        raise AssertionError(f"Qdrant was used: vectors.{name}")


def test_recall_route_loads_only_the_answer_preference_without_qdrant(monkeypatch):
    seed_fact("u", "Prefers short answers", "answer_preference")
    seed_fact("u", "Studies reinforcement learning", "research_interest")
    monkeypatch.setattr(memory, "MEMORY_ENABLED", True)
    monkeypatch.setattr(retrieve, "vectors", NoQdrant())

    def no_recall(*a, **k):
        raise AssertionError("recall() embeds the query and searches Qdrant")

    monkeypatch.setattr(rag_graph, "recall", no_recall)
    values = rag_graph.load_memory_node({"route": "recall", "user_id": "u", "session_id": "s", "query": QUESTION})
    assert "Prefers short answers" in values["memory_context"]
    assert "reinforcement learning" not in values["memory_context"]
    assert values["memory_debug"]["has_answer_preference"] is True
    assert values["memory_debug"]["answer_preference"] == "short"
    assert values["memory_hint"] == ""


# ── Summary text: whole sentences, paper tags ────────────────────────────────

def test_overlong_summary_is_cut_back_to_its_last_whole_sentence():
    cap = context.HISTORY_SUMMARY_MAX_WORDS
    sentence = "(Paper A) The assistant listed seven limitations of it."
    size = len(sentence.split())
    assert cap % size  # the cap falls inside a sentence
    cleaned = context.clean_summary(" ".join([sentence] * (cap // size + 3)))
    assert len(cleaned.split()) <= cap
    # Only whole sentences: as many copies as fit, nothing after the last one.
    assert cleaned == " ".join([sentence] * (cap // size))


def test_cut_does_not_stop_mid_sentence_when_the_cap_falls_inside_one():
    cap = context.HISTORY_SUMMARY_MAX_WORDS
    raw = "(Paper A) First point is short. (Paper B) Second point " + "goes on " * cap + "forever."
    assert context.clean_summary(raw) == "(Paper A) First point is short."


def test_summary_within_the_cap_is_unchanged():
    raw = "(Paper A) The user asked about limitations. (general) No decision yet."
    assert context.clean_summary(raw) == raw


def test_one_sentence_longer_than_the_cap_still_respects_the_cap():
    cleaned = context.clean_summary("The user " + "asked " * 500 + "a lot.")
    assert len(cleaned.split()) == context.HISTORY_SUMMARY_MAX_WORDS


def test_summary_prompt_aims_below_the_cap_and_tags_each_point_with_its_paper():
    target = int(context.HISTORY_SUMMARY_MAX_WORDS * 0.8)
    assert context.SUMMARY_TARGET_WORDS == target
    assert f"about {target} words" in context.SUMMARY_SYSTEM
    assert f"never more than {context.HISTORY_SUMMARY_MAX_WORDS}" in context.SUMMARY_SYSTEM
    assert "'(T<N> · <title>)'" in context.SUMMARY_SYSTEM
    assert "write 'paper' when neither gives one" in context.SUMMARY_SYSTEM
    assert "general" not in context.SUMMARY_SYSTEM
