"""Answer length obeys the user in both directions: the prompt text, the
length-mode decision (message > stored preference > default), the
deterministic check, and what memory_debug reports each turn."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend import rag_graph
from backend.guardrails.format_check import check_length_limits, decide_length_mode, detect_length
from backend.memory import retrieve

# The real "suggest papers I should read" answer given under a stored short
# preference: 3 sections x 3 bullets, a Takeaway, two papers listed twice.
SUGGEST_PAPERS = """Here are the papers worth reading next.

### Foundations
1. *Attention Is All You Need* - introduces the transformer architecture.
2. *BERT: Pre-training of Deep Bidirectional Transformers* - encoder-only pre-training.
3. *Language Models are Few-Shot Learners* - in-context learning at scale.

[Source: A Survey of Transformers]

### Retrieval and grounding
- *Dense Passage Retrieval* - a learned retriever that beats BM25.
- *Attention Is All You Need* - the backbone every retriever here builds on.
- *Retrieval-Augmented Generation* - combines a retriever with a generator.

[Source: A Survey of Transformers]

### Where to go next
- *BERT: Pre-training of Deep Bidirectional Transformers* - fine-tune it on your task.
- *T5* - frames every task as text to text.
- *RETRO* - retrieval at trillion-token scale.

**Takeaway:** start with the transformer paper, then move to retrieval.
[Source: A Survey of Transformers]"""

# The real "what is the methodology of the paper?" answer in the default shape.
METHODOLOGY = """The paper trains a dense retriever and a reader for open-domain QA.

### Data
- **Corpus**: 21M Wikipedia passages of 100 words each.
- **Questions**: Natural Questions, TriviaQA and three other benchmarks.
- **Negatives**: BM25 hard negatives plus in-batch negatives.

### Model
- **Retriever**: two BERT encoders, one for questions and one for passages.
- **Similarity**: dot product between the two embeddings.
- **Reader**: a BERT span extractor over the top 100 passages.

### Evaluation
- **Retrieval**: top-20 accuracy, 78.4 versus 59.1 for BM25.
- **End to end**: exact match of 41.5 on Natural Questions.

[Source: Dense Passage Retrieval]

**Takeaway:** a learned retriever beats sparse retrieval for open-domain QA."""

ONE_SENTENCE = "Attention lets each token weigh every other token when building its representation."

SHORT_OK = """Read the transformer paper first, then one retrieval paper.

### Start here
- *Attention Is All You Need* - the architecture everything else builds on.
- *BERT: Pre-training of Deep Bidirectional Transformers* - how pre-training works.

### Then
- *Dense Passage Retrieval* - the retriever behind modern RAG.

Want the rest of the list?"""

DETAILED_OK = "The method has five parts.\n\n" + "\n\n".join(
    f"### Part {i}\n" + "\n".join(f"- **Point {i}.{j}**: explained in depth." for j in range(1, 6))
    for i in range(1, 6)
) + "\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n**Takeaway:** all five parts matter."


# ── check_length_limits ──────────────────────────────────────────────────────

def test_suggest_papers_answer_fails_short_and_passes_default():
    short = check_length_limits(SUGGEST_PAPERS, "short")
    assert short["ok"] is False
    assert (short["sections"], short["bullets_per_section"], short["total_bullets"]) == (3, [3, 3, 3], 9)
    assert short["has_takeaway"] is True
    assert short["reasons"] == ["3 sections (max 2)", "9 bullets in total (max 6)", "Takeaway line not allowed"]
    assert short["duplicate_items"] == [
        "attention is all you need", "bert pre training of deep bidirectional transformers",
    ]
    # Duplicates are reported in every mode but only the limits decide ok.
    default = check_length_limits(SUGGEST_PAPERS, "default")
    assert default["ok"] is True and default["duplicate_items"] == short["duplicate_items"]


def test_methodology_answer_passes_default_and_fails_short():
    assert check_length_limits(METHODOLOGY, "default")["ok"] is True
    short = check_length_limits(METHODOLOGY, "short")
    assert short["ok"] is False
    assert short["bullets_per_section"] == [3, 3, 2] and short["duplicate_items"] == []


@pytest.mark.parametrize("mode", ["short", "default", "detailed"])
def test_one_sentence_answer_passes_everywhere(mode):
    result = check_length_limits(ONE_SENTENCE, mode)
    assert result["ok"] is True and result["sections"] == 0 and result["total_bullets"] == 0


def test_short_answer_within_limits_passes_short():
    result = check_length_limits(SHORT_OK, "short")
    assert result["ok"] is True, result["reasons"]
    assert result["bullets_per_section"] == [2, 1]


def test_detailed_answer_passes_detailed_only():
    detailed = check_length_limits(DETAILED_OK, "detailed")
    assert detailed["ok"] is True, detailed["reasons"]
    assert (detailed["sections"], detailed["total_bullets"]) == (5, 25)
    assert check_length_limits(DETAILED_OK, "default")["ok"] is False
    short = check_length_limits(DETAILED_OK, "short")
    assert "table not allowed" in short["reasons"] and "Takeaway line not allowed" in short["reasons"]


def test_detailed_limits_still_apply():
    six = "\n\n".join(f"### S{i}\n- **a**: b" for i in range(6))
    assert check_length_limits(six, "detailed")["reasons"] == ["6 sections (max 5)"]
    six_bullets = "### S\n" + "\n".join(f"- **p{i}**: q" for i in range(6))
    assert check_length_limits(six_bullets, "detailed")["reasons"] == ["6 bullets in one section (max 5)"]


def test_citations_code_and_sub_bullets_are_not_counted():
    answer = (
        "One line.\n\n### Only\n- **a**: b\n  - nested detail\n  - more\n"
        "[Source: X]\n\n```\n- not a bullet\n### not a heading\n```"
    )
    result = check_length_limits(answer, "short")
    assert (result["sections"], result["total_bullets"], result["ok"]) == (1, 1, True)


def test_bold_labels_count_as_sections_and_loose_bullets_as_a_group():
    answer = "Intro.\n\n- a\n- b\n- c\n- d\n\n**Method**\n- e"
    result = check_length_limits(answer, "short")
    assert (result["sections"], result["bullets_per_section"]) == (1, [1])
    assert result["reasons"] == ["4 bullets in one section (max 3)"]


def test_report_fields():
    assert set(check_length_limits(SUGGEST_PAPERS, "short")) >= {
        "sections", "bullets_per_section", "total_bullets", "has_takeaway", "duplicate_items", "ok", "reasons",
    }


# ── Length mode: message > stored > default ──────────────────────────────────

@pytest.mark.parametrize("message, mode", [
    ("give me a short answer", "short"),
    ("tl;dr", "short"),
    ("TL;DR of the paper please", "short"),
    ("briefly, what is attention?", "short"),
    ("Keep it short: what is RAG?", "short"),
    ("explain in detail how DPR trains", "detailed"),
    ("describe the method in depth", "detailed"),
    ("walk me through it step by step", "detailed"),
])
def test_message_override(message, mode):
    assert decide_length_mode(message, None)[:2] == (mode, "message")
    other = "detailed" if mode == "short" else "short"
    assert decide_length_mode(message, other)[:2] == (mode, "message")


@pytest.mark.parametrize("message", [
    "suggest papers I should read",
    "a brief history of GANs",          # topic, not a length request
    "how does short-term memory work in RNNs?",
    "what is the shortest path algorithm?",
])
def test_no_length_words_fall_back_to_stored_then_default(message):
    assert detect_length(message) is None
    assert decide_length_mode(message, "short") == ("short", "stored", None)
    assert decide_length_mode(message, "detailed") == ("detailed", "stored", None)
    assert decide_length_mode(message, None) == ("default", "default", None)


def test_stored_detailed_with_keep_it_short_is_short():
    assert decide_length_mode("keep it short", "detailed") == ("short", "message", "keep it short")


def test_last_mentioned_length_wins():
    assert detect_length("not too detailed, keep it short") == "short"
    assert detect_length("short answer is fine, but explain step by step") == "detailed"


def test_recall_reads_the_stored_preference():
    def fact(i, text, category="answer_preference"):
        return {"id": f"f{i}", "fact": text, "category": category}

    _, debug = retrieve.format_memory([fact(1, "Prefers short answers.")], [], [])
    assert debug["has_answer_preference"] is True and debug["answer_preference"] == "short"
    _, debug = retrieve.format_memory([fact(1, "Prefers detailed, thorough explanations.")], [], [])
    assert debug["answer_preference"] == "detailed"
    # A style preference with no length in it: the rule applies, the length is the default.
    _, debug = retrieve.format_memory([fact(1, "Prefers answers with code examples.")], [], [])
    assert debug["has_answer_preference"] is True and "answer_preference" not in debug
    _, debug = retrieve.format_memory([fact(1, "Works on robotics.", "field")], [], [])
    assert "answer_preference" not in debug and "has_answer_preference" not in debug


# ── Prompts, on both routes ──────────────────────────────────────────────────

class RecordingLLM:
    def __init__(self, reply="answer"):
        self.reply = reply

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.reply)


def run_answer(monkeypatch, route, *, message="q", query=None, stored=None, reply="answer"):
    llm = RecordingLLM(reply)
    monkeypatch.setattr(rag_graph, "llm", llm)
    debug = {"fact_ids": ["f1"]}
    if stored:
        debug.update(has_answer_preference=True, answer_preference=stored)
    result = rag_graph.generate_answer_node({
        "messages": [HumanMessage(content=message)], "query": query or message, "route": route,
        "retrieved_docs": [Document(page_content="chunk", metadata={"title": "T"})], "corpus": [],
        "memory_context": "<user_memory>\n- [answer_preference] Prefers short answers.\n</user_memory>",
        "memory_debug": debug,
    })
    return llm, result


def test_prompt_wording():
    priority = rag_graph.LENGTH_PRIORITY
    assert priority.index("current message") < priority.index("stored") < priority.index("use DEFAULT")
    assert "for this answer only; it does not change the stored preference" in priority
    for phrase in ("'short'", "'brief'", "'TL;DR'", "'in one line'", "'detailed'",
                   "'explain in depth'", "'step by step'"):
        assert phrase in priority
    assert rag_graph.SHORT_LIMITS == (
        "SHORT: 1 opening sentence, then ONE flat list of 3-5 bullets. NO headings, NO "
        "sections, no Takeaway line, no table. Under 120 words in total. If there are "
        "more points than fit, give the best ones and add one closing line offering the "
        "rest."
    )
    assert rag_graph.DETAILED_LIMITS == (
        "DETAILED: 1 opening sentence, then 4-6 headed sections of 3-5 bullets. Each "
        "bullet is 2-3 sentences covering what, how and why. Include numbers, formulas or "
        "an example from the context wherever it has them. Use a table for comparisons. "
        "End with a Takeaway line. About 400-700 words."
    )
    rule = rag_graph.ANSWER_PREFERENCE_RULE
    assert rule.startswith(priority)  # the priority paragraph opens the rule
    assert rag_graph.SHORT_LIMITS in rule and rag_graph.DETAILED_LIMITS in rule


@pytest.mark.parametrize("route", ["retrieve", "direct_answer"])
def test_every_route_has_priority_limits_and_no_duplicates_line(monkeypatch, route):
    llm, _ = run_answer(monkeypatch, route)  # no stored preference: rule not added
    system = llm.messages[0]["content"]
    assert rag_graph.ANSWER_PREFERENCE_RULE not in system
    assert rag_graph.LENGTH_PRIORITY in system
    assert rag_graph.SHORT_LIMITS in system and rag_graph.DETAILED_LIMITS in system
    assert "Never list the same item, paper or point twice in one answer." in system
    assert "Wherever SHORT conflicts with anything else in this message (DEFAULT, skills), SHORT wins." in system


@pytest.mark.parametrize("route", ["retrieve", "direct_answer"])
@pytest.mark.parametrize("stored", ["short", "detailed"])
def test_preference_rule_is_the_last_part_on_both_routes(monkeypatch, route, stored):
    llm, _ = run_answer(monkeypatch, route, stored=stored)
    system = llm.messages[0]["content"]
    assert system.endswith("\n\n" + rag_graph.ANSWER_PREFERENCE_RULE)
    assert system.count(rag_graph.ANSWER_PREFERENCE_RULE) == 1
    assert all(m["role"] != "system" for m in llm.messages[1:])


# ── memory_debug, every turn ─────────────────────────────────────────────────

@pytest.mark.parametrize("route", ["retrieve", "direct_answer", "verify_claim"])
def test_memory_debug_reports_length_every_turn(monkeypatch, route):
    _, result = run_answer(monkeypatch, route)
    debug = result["memory_debug"]
    assert debug["fact_ids"] == ["f1"]  # recall's own entries are kept
    assert {"length_mode", "length_source", "format_ok", "format_reasons", "sections",
            "bullets_per_section", "total_bullets", "has_takeaway", "duplicate_items"} <= set(debug)
    assert (debug["length_mode"], debug["length_source"]) == ("default", "default")


def test_stored_short_preference_flags_a_long_answer(monkeypatch):
    _, result = run_answer(monkeypatch, "retrieve", message="suggest papers I should read",
                           stored="short", reply=SUGGEST_PAPERS)
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["format_ok"]) == ("short", "stored", False)
    assert (debug["sections"], debug["total_bullets"], debug["has_takeaway"]) == (3, 9, True)
    assert len(debug["duplicate_items"]) == 2
    assert result["answer"].startswith(SUGGEST_PAPERS[:40])  # observed, not rewritten


def test_message_override_beats_stored_preference(monkeypatch):
    _, result = run_answer(monkeypatch, "retrieve", message="explain the methodology in detail",
                           stored="short", reply=METHODOLOGY)
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["format_ok"]) == ("detailed", "message", True)


def test_mode_comes_from_the_users_words_not_the_rewritten_query(monkeypatch):
    _, result = run_answer(monkeypatch, "retrieve", message="tl;dr of the method",
                           query="dense passage retrieval training method details")
    assert (result["memory_debug"]["length_mode"], result["memory_debug"]["length_source"]) == ("short", "message")
