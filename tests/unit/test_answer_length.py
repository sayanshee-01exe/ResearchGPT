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

# The real "explain the research methodology in short" answer: the default
# shape (3 sections x 3 bullets + Takeaway) despite the short request.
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
- **Ablation**: removing in-batch negatives costs about 8 points of accuracy.

[Source: Dense Passage Retrieval]

**Takeaway:** a learned retriever beats sparse retrieval for open-domain QA."""

ONE_SENTENCE = "Attention lets each token weigh every other token when building its representation."

SHORT_OK = """The paper trains a learned retriever and a reader for open-domain QA.

- **Retriever**: two BERT encoders trained with in-batch negatives.
- **Corpus**: 21M Wikipedia passages of 100 words.
- **Reader**: extracts answer spans from the top 100 passages.
- **Result**: 78.4 top-20 accuracy versus 59.1 for BM25.

[Source: Dense Passage Retrieval]

Want the evaluation details too?"""

# The real "explain the research methodology in detail" answer: 4 sections,
# 13 bullets of 2-3 sentences, a Takeaway.
DETAILED_REAL = """The paper replaces sparse retrieval with a learned dense retriever and pairs it with an extractive reader.

### Data and preprocessing
- **Corpus**: The authors split English Wikipedia into 21M passages of 100 words each. Fixed-length passages keep the index uniform and make every passage a comparable retrieval unit.
- **Benchmarks**: Training and evaluation use Natural Questions, TriviaQA, WebQuestions, CuratedTREC and SQuAD. Using five datasets shows whether the retriever generalises beyond one question style.
- **Positive passages**: For each question the gold passage, or the best BM25 passage that contains the answer, is the positive. This gives a supervised signal without any extra labelling.
- **Hard negatives**: BM25 passages that do not contain the answer are added as hard negatives. They teach the model to separate lexically similar but wrong passages.

### Retriever model
- **Dual encoder**: Two independent BERT-base encoders map questions and passages to 768-dimensional vectors. Keeping them separate lets every passage be encoded once, offline.
- **Similarity**: Relevance is the dot product of the two vectors. The dot product works with maximum inner product search, so retrieval stays fast over millions of passages.
- **In-batch negatives**: Every other passage in a batch of 128 serves as a negative for each question. This reuses computation and gives many negatives per step at no extra cost.

### Reader and inference
- **Index**: All passage vectors are stored in a FAISS index. A query is encoded once and the top 100 passages come back in milliseconds.
- **Span extraction**: A BERT reader scores start and end tokens in each retrieved passage. It also scores passage relevance, so the final answer comes from the best passage and span together.
- **End-to-end flow**: The question goes to the retriever, then the reader, with no hand-written rules in between. Each stage can be swapped or retrained on its own.

### Evaluation
- **Retrieval accuracy**: Top-20 accuracy on Natural Questions is 78.4 against 59.1 for BM25. The gap is largest for questions phrased differently from the passage.
- **End-to-end QA**: Exact match on Natural Questions reaches 41.5, a new state of the art at the time. Better retrieval accounts for most of the gain.
- **Ablations**: Removing in-batch negatives or hard negatives costs several points of accuracy. Both sources of negatives matter for the final result.

[Source: Dense Passage Retrieval]

**Takeaway:** a dual-encoder retriever trained with in-batch and hard negatives beats BM25 and lifts end-to-end QA accuracy."""


# ── check_length_limits ──────────────────────────────────────────────────────

def test_suggest_papers_answer_fails_short_and_passes_default():
    short = check_length_limits(SUGGEST_PAPERS, "short")
    assert short["ok"] is False
    assert (short["sections"], short["bullets_per_section"], short["total_bullets"]) == (3, [3, 3, 3], 9)
    assert short["has_takeaway"] is True
    assert short["reasons"] == [
        "3 sections (SHORT allows none)", "9 bullets (SHORT needs 3-5)", "Takeaway line not allowed",
    ]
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
    assert (short["sections"], short["bullets_per_section"], short["has_takeaway"]) == (3, [3, 3, 3], True)
    assert check_length_limits(METHODOLOGY, "detailed")["ok"] is False  # too short for DETAILED


def test_detailed_answer_passes_detailed_and_fails_short():
    detailed = check_length_limits(DETAILED_REAL, "detailed")
    assert detailed["ok"] is True, detailed["reasons"]
    assert (detailed["sections"], detailed["total_bullets"]) == (4, 13)
    assert detailed["word_count"] >= 300
    short = check_length_limits(DETAILED_REAL, "short")
    assert short["ok"] is False
    assert "4 sections (SHORT allows none)" in short["reasons"]
    assert any(r.endswith("words (max 150)") for r in short["reasons"])


def test_short_answer_is_a_flat_list():
    result = check_length_limits(SHORT_OK, "short")
    assert result["ok"] is True, result["reasons"]
    assert (result["sections"], result["total_bullets"]) == (0, 4)
    assert result["word_count"] <= 120
    # Too thin for DETAILED; fine as DEFAULT, which sets no minimum.
    assert check_length_limits(SHORT_OK, "detailed")["ok"] is False
    assert check_length_limits(SHORT_OK, "default")["ok"] is True


@pytest.mark.parametrize("bullets, ok", [(2, False), (3, True), (5, True), (6, False)])
def test_short_needs_three_to_five_bullets(bullets, ok):
    answer = "One line.\n\n" + "\n".join(f"- **p{i}**: q" for i in range(bullets))
    assert check_length_limits(answer, "short")["ok"] is ok


def test_short_word_limit():
    long_bullets = "One line.\n\n" + "\n".join(f"- **p{i}**: " + "word " * 40 for i in range(4))
    result = check_length_limits(long_bullets, "short")
    assert result["word_count"] > 150 and result["reasons"] == [f"{result['word_count']} words (max 150)"]


def test_plain_reply_is_fine_except_for_detailed():
    one = "Attention lets each token weigh every other token when building its representation."
    assert check_length_limits(one, "short")["ok"] is True
    assert check_length_limits(one, "default")["ok"] is True
    assert check_length_limits(one, "detailed")["reasons"] == [
        "0 sections (DETAILED needs at least 4)", "12 words (DETAILED needs at least 300)",
    ]
    # A long plain paragraph is not a SHORT answer.
    paragraph = "The method trains a retriever. " * 20
    assert check_length_limits(paragraph, "short")["reasons"] == ["0 bullets (SHORT needs 3-5)"]


def test_detailed_has_minimums_not_maximums():
    seven = "\n\n".join(f"### S{i}\n- **a**: " + "word " * 50 for i in range(7))
    assert check_length_limits(seven, "detailed")["ok"] is True
    three = "\n\n".join(f"### S{i}\n- **a**: " + "word " * 150 for i in range(3))
    assert check_length_limits(three, "detailed")["reasons"] == ["3 sections (DETAILED needs at least 4)"]


def test_citations_code_and_sub_bullets_are_not_counted():
    answer = (
        "One line.\n\n- **a**: b\n  - nested detail\n  - more\n- **c**: d\n- **e**: f\n"
        "[Source: A Very Long Paper Title With Many Words In It]\n\n"
        "```\n- not a bullet\n### not a heading\n```"
    )
    result = check_length_limits(answer, "short")
    assert (result["sections"], result["total_bullets"], result["ok"]) == (0, 3, True)
    assert result["word_count"] == 11  # nested lines count as words; the citation and code do not


def test_bold_labels_count_as_sections():
    answer = "Intro.\n\n- a\n- b\n- c\n\n**Method**\n- e"
    result = check_length_limits(answer, "short")
    assert (result["sections"], result["loose_bullets"], result["bullets_per_section"]) == (1, 3, [1])
    assert result["reasons"] == ["1 sections (SHORT allows none)"]


def test_default_limits_unchanged():
    five = "\n\n".join(f"### S{i}\n- **a**: b" for i in range(5))
    assert check_length_limits(five, "default")["reasons"] == ["5 sections (max 4)"]
    many = "### S\n" + "\n".join(f"- **p{i}**: q" for i in range(5))
    assert check_length_limits(many, "default")["reasons"] == ["5 bullets in one section (max 4)"]


def test_report_fields():
    assert set(check_length_limits(SUGGEST_PAPERS, "short")) >= {
        "sections", "bullets_per_section", "total_bullets", "word_count", "has_takeaway",
        "duplicate_items", "ok", "reasons",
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


SHORT_PHRASES = ["in short", "in brief", "briefly", "short answer", "tl;dr", "tldr",
                 "in a nutshell", "quick summary", "just the gist", "concise", "one line",
                 "keep it short"]
DETAILED_PHRASES = ["in detail", "in depth", "detailed", "elaborate", "thoroughly", "deep dive",
                    "comprehensive", "step by step", "explain fully"]


@pytest.mark.parametrize("phrase", SHORT_PHRASES + DETAILED_PHRASES)
def test_every_phrase_is_detected_with_its_match(phrase):
    mode = "short" if phrase in SHORT_PHRASES else "detailed"
    other = "detailed" if mode == "short" else "short"
    for message in (f"Explain the method, {phrase}.", f"{phrase.upper()}: what does the paper do?"):
        assert decide_length_mode(message, other) == (mode, "message", phrase), message


@pytest.mark.parametrize("message", [
    "GPUs are in short supply, so how does the paper reduce compute?",
    "Give me a brief history of attention mechanisms.",
    "How does short-term memory work in LSTMs?",
    "What does this one line of code do?",
])
def test_false_positive_guards(message):
    assert decide_length_mode(message, "detailed") == ("detailed", "stored", None)
    assert decide_length_mode(message, None) == ("default", "default", None)


@pytest.mark.parametrize("message, mode, match", [
    ("in short, but explain step by step", "detailed", "step by step"),
    ("explain in depth... actually, in a nutshell", "short", "in a nutshell"),
    ("a detailed paper, tl;dr please", "short", "tl;dr"),
])
def test_mixed_phrases_last_wins(message, mode, match):
    assert decide_length_mode(message, None) == (mode, "message", match)


@pytest.mark.parametrize("stored", ["short", "detailed"])
def test_real_in_short_message_beats_any_stored_preference(monkeypatch, stored):
    """Real failure: "in short" was not detected, so the stored preference decided."""
    _, result = run_answer(monkeypatch, "retrieve", message="explain the research methodology in short",
                           stored=stored, reply=SHORT_OK)
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == ("short", "message", "in short")
    assert debug["format_ok"] is True


def test_real_short_request_answered_in_default_shape_is_flagged(monkeypatch):
    _, result = run_answer(monkeypatch, "retrieve", message="explain the research methodology in short",
                           stored="short", reply=METHODOLOGY)
    debug = result["memory_debug"]
    assert debug["format_ok"] is False
    assert debug["format_reasons"][:3] == [
        "3 sections (SHORT allows none)", "9 bullets (SHORT needs 3-5)", "Takeaway line not allowed",
    ]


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
    assert rag_graph.DEFAULT_SHAPE in system


@pytest.mark.parametrize("route", ["retrieve", "direct_answer"])
@pytest.mark.parametrize("stored", [None, "short", "detailed"])
def test_three_shapes_are_spelled_out_on_both_routes(monkeypatch, route, stored):
    llm, _ = run_answer(monkeypatch, route, stored=stored)
    system = llm.messages[0]["content"]
    for phrase in ("ONE flat list of 3-5 bullets", "NO headings, NO sections", "Under 120 words",
                   "2-4 sections", "About 150-300 words",
                   "4-6 headed sections of 3-5 bullets", "Each bullet is 2-3 sentences",
                   "End with a Takeaway line", "About 400-700 words",
                   "Never list the same item, paper or point twice in one answer."):
        assert phrase in system, phrase
    priority = system.index(rag_graph.LENGTH_PRIORITY)
    assert priority < system.index(rag_graph.SHORT_LIMITS) < system.index("Formatting (every shape)")
    if stored:
        assert system.endswith(rag_graph.ANSWER_PREFERENCE_RULE)
    else:
        assert rag_graph.ANSWER_PREFERENCE_RULE not in system


def test_short_citation_goes_once_at_the_end_of_the_list():
    assert "(in SHORT: once, at the end of the list)" in rag_graph.CITATION_STYLE
    assert "[Source: Title]" in rag_graph.CITATION_STYLE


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
    assert {"length_mode", "length_source", "length_match", "format_ok", "format_reasons", "sections",
            "bullets_per_section", "total_bullets", "word_count", "has_takeaway",
            "duplicate_items"} <= set(debug)
    assert (debug["length_mode"], debug["length_source"], debug["length_match"]) == ("default", "default", None)
    # Counted on the final answer: on retrieve that includes the checker's
    # uncited note, on verify_claim the templated verdict.
    assert isinstance(debug["word_count"], int) and debug["word_count"] >= 1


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
                           stored="short", reply=DETAILED_REAL)
    debug = result["memory_debug"]
    assert (debug["length_mode"], debug["length_source"], debug["format_ok"]) == ("detailed", "message", True)
    assert debug["length_match"] == "in detail" and debug["word_count"] >= 300


def test_mode_comes_from_the_users_words_not_the_rewritten_query(monkeypatch):
    _, result = run_answer(monkeypatch, "retrieve", message="tl;dr of the method",
                           query="dense passage retrieval training method details")
    assert (result["memory_debug"]["length_mode"], result["memory_debug"]["length_source"]) == ("short", "message")
