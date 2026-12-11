"""The default answer shape: what the prompts ask for, the skills that must
not contradict it, and format_lint on canned good and bad answers."""

import pytest

from backend import rag_graph
from backend.guardrails.output import check_citations
from backend.memory.skills import SKILLS
from tests.format_lint import format_lint

# ── Prompt content ───────────────────────────────────────────────────────────


def test_answer_format_asks_for_a_point_wise_shape():
    fmt = rag_graph.ANSWER_FORMAT
    assert "answer the question directly in one sentence" in fmt
    assert "2-4 sections" in fmt and "`###` heading or **bold** label" in fmt
    assert "2-4 bullets" in fmt and "Bold the key term" in fmt
    assert "no bullet longer than two lines" in fmt
    assert "**Takeaway:**" in fmt
    assert "*Title* - one line on why it matters" in fmt
    assert "Put titles in italics, never in backticks or inline code" in fmt
    assert "numbered list when order matters" in fmt
    assert "small Markdown table" in fmt
    assert "plain 1-3 sentences, with no headings or bullets" in fmt
    # The length rules and the stored preference, not the defaults, decide counts.
    assert "The length rules below and a stored answer preference" in fmt


def test_citation_style_is_one_per_section_in_the_checked_format():
    assert "[Source:" not in rag_graph.ANSWER_FORMAT  # direct_answer has no documents
    style = rag_graph.ANSWER_STYLE
    assert style == f"{rag_graph.ANSWER_FORMAT}\n\n{rag_graph.CITATION_STYLE}"
    assert "[Source: Title]" in style
    assert "once, at the end of each section or bullet group" in style
    assert "Never put a citation after every bullet or after every title" in style


def test_short_preference_means_fewer_sections_not_prose():
    rule = rag_graph.ANSWER_PREFERENCE_RULE
    assert "never whether there is structure" in rule
    assert "AT MOST 2 sections with ### headings, AT MOST 3 bullets per section" in rule
    assert "up to 5 sections and up to 5 bullets per section" in rule
    assert "no headings" not in rule


@pytest.mark.parametrize("route", ["retrieve", "direct_answer"])
@pytest.mark.parametrize("has_preference", [True, False], ids=["preference", "no_preference"])
def test_preference_rule_is_last_on_both_routes(monkeypatch, route, has_preference):
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage

    class RecordingLLM:
        def invoke(self, messages):
            self.messages = messages
            return type("R", (), {"content": "answer"})()

    llm = RecordingLLM()
    monkeypatch.setattr(rag_graph, "llm", llm)
    rag_graph.generate_answer_node({
        "messages": [HumanMessage(content="q")], "query": "q", "route": route,
        "retrieved_docs": [Document(page_content="chunk")], "corpus": [],
        "memory_context": "<user_memory>\n- Prefers short answers.\n</user_memory>",
        "memory_debug": {"has_answer_preference": has_preference},
    })
    system = llm.messages[0]
    assert system["role"] == "system"
    assert system["content"].startswith(rag_graph.ANSWER_FORMAT)
    if has_preference:
        assert system["content"].endswith(rag_graph.ANSWER_PREFERENCE_RULE)
    else:
        assert rag_graph.ANSWER_PREFERENCE_RULE not in system["content"]


def test_no_skill_asks_for_prose():
    for skill in SKILLS:
        body = skill.body.lower()
        assert "paragraph" not in body, skill.name
        assert "words" not in body, skill.name  # no word-count essays
        assert "bullet" in body or "table" in body, skill.name


# ── format_lint on canned answers ────────────────────────────────────────────

GOOD = {
    "methodology": """The paper trains a retrieval-augmented model end to end.

### Data
- **Corpus**: 21M Wikipedia passages, split into 100-word chunks.
- **Questions**: Natural Questions and TriviaQA.

[Source: Dense Passage Retrieval]

### Training
- **Retriever**: a BERT bi-encoder trained with in-batch negatives.
- **Reader**: extracts the answer span from the top 100 passages.

[Source: Dense Passage Retrieval]

**Takeaway:** a learned retriever beats BM25 on open-domain QA.""",

    "reading_list": """Start with the transformer itself, then its two main descendants.

**Reading order**
1. *Attention Is All You Need* - introduces the transformer.
2. *BERT: Pre-training of Deep Bidirectional Transformers* - encoder-only pre-training.
3. *Language Models are Few-Shot Learners* - scaling decoder-only models.

[Source: Attention Is All You Need] [Source: BERT: Pre-training of Deep Bidirectional Transformers]""",

    "greeting": "Hi! Ask me anything about the papers in this thread.",
}

BAD = {
    "dense_paragraphs": (
        "The methodology of the paper combines several components. First the authors "
        "collect a corpus and split it into passages, which are then embedded.\n\n"
        "Next a retriever is trained with in-batch negatives, and the reader extracts "
        "spans from the retrieved passages using a BERT model.\n\n"
        "Finally the system is evaluated on several open-domain QA benchmarks.",
        "no bullets or headings",
    ),
    "run_on_reading_list": (
        "You should read `Attention Is All You Need` [Source: Survey of Transformers] which "
        "introduced the architecture, then `BERT Pre-training of Deep Bidirectional "
        "Transformers` [Source: Survey of Transformers] and finally `Language Models are "
        "Few-Shot Learners` [Source: Survey of Transformers].",
        "title in backticks",
    ),
    "citation_after_every_bullet": (
        "The method has two parts.\n\n### Method\n"
        "- **Retriever**: a bi-encoder. [Source: DPR]\n"
        "- **Reader**: a span extractor. [Source: DPR]",
        "repeated within a section",
    ),
}


@pytest.mark.parametrize("name", list(GOOD))
def test_good_answers_pass(name):
    assert format_lint(GOOD[name], trivial=name == "greeting") == []


@pytest.mark.parametrize("name", list(BAD))
def test_bad_answers_fail(name):
    answer, expected = BAD[name]
    problems = format_lint(answer)
    assert any(expected in p for p in problems), problems


def test_run_on_reading_list_has_every_problem():
    problems = format_lint(BAD["run_on_reading_list"][0])
    assert "no bullets or headings" in problems
    assert sum("title in backticks" in p for p in problems) == 3
    assert "[Source: Survey of Transformers] repeated within a section" in problems


def test_known_titles_in_backticks_fail_even_when_short():
    assert format_lint("- **Paper**: see `DPR`.", titles=("DPR",)) == ["title in backticks: `DPR`"]
    assert format_lint("- **Metric**: `exact_match` is 41.5.") == []


def test_fenced_code_is_ignored():
    answer = "Use this:\n\n```\nprint(`Attention Is All You Need`)\n```\n\n- **Note**: done."
    assert format_lint(answer) == []


def test_good_citations_survive_the_output_checker():
    titles = ["Dense Passage Retrieval"]
    assert check_citations(GOOD["methodology"], titles) == GOOD["methodology"]
