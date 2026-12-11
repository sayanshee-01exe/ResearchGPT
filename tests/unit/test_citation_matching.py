"""The citation check tolerates how real titles are written (site
decoration, dash style, case, a trailing "...") but never lets a made-up or
ambiguous title through."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend import rag_graph
from backend.guardrails.output import UNVERIFIED_NOTE, check_citations

# Real retrieved titles from a web-search answer.
JOURNAL_RAW = (
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model Empirical "
    "Study of Security–Usability Trade-offs | Journal of Information Technology, "
    "Cybersecurity, and Artificial Intelligence"
)
JOURNAL_CITED = (
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model Empirical "
    "Study of Security–Usability Trade-offs"
)
CMC_RAW = "CMC | Free Full-Text | Prompt Injection Attacks on Large Language Models: ..."


def verified(cited: str, titles: list[str]) -> bool:
    out = check_citations(f"Claim. [Source: {cited}]", titles)
    return "(unverified)" not in out


def test_the_real_journal_suffix_case_now_verifies():
    """The answer that was falsely marked unverified."""
    assert verified(JOURNAL_CITED, [JOURNAL_RAW])


@pytest.mark.parametrize("cited", [
    "Prompt Injection Attacks on Large Language Models",
    "Prompt Injection Attacks on Large Language Models: ...",
    "prompt injection attacks on large language models",
])
def test_the_real_cmc_prefix_case_verifies(cited):
    assert verified(cited, [CMC_RAW])


@pytest.mark.parametrize("cited", [
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model Empirical Study of Security-Usability Trade-offs",
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model Empirical Study of Security—Usability Trade–offs",
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi‑Model Empirical Study of Security‐Usability Trade‑offs",
    "evaluating prompt injection defenses in large language models - a multi-model empirical study of security-usability trade-offs",
])
def test_dash_styles_and_case_do_not_matter(cited):
    assert verified(cited, [JOURNAL_RAW])


def test_a_long_unambiguous_prefix_verifies_and_a_trailing_ellipsis_is_ignored():
    assert verified("Evaluating Prompt Injection Defenses in Large Language Models", [JOURNAL_RAW])
    assert verified("Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model...", [JOURNAL_RAW])
    # Many chunks of one paper are still one title.
    assert verified("Evaluating Prompt Injection Defenses in Large Language Models", [JOURNAL_RAW] * 3)


@pytest.mark.parametrize("cited", [
    "Prompt Injection Defenses: A Survey of Everything",                     # made up
    "Evaluating Prompt Injection Defenses in Small Language Models",          # one word changed
    "Evaluating Prompt Injection Defenses in Large Language Models: A Multi-Model Empirical "
    "Study of Security–Usability Trade-offs and Beyond",                     # retrieved title plus more
    "Journal of Information Technology, Cybersecurity, and Artificial Intelligence",  # the site, not a paper
])
def test_fabricated_or_altered_titles_stay_unverified(cited):
    out = check_citations(f"Claim. [Source: {cited}]", [JOURNAL_RAW, CMC_RAW])
    assert f"[Source: {cited} (unverified)]" in out
    assert out.endswith(UNVERIFIED_NOTE.format(n=1))


def test_a_prefix_of_two_retrieved_titles_stays_unverified():
    titles = [
        "Prompt Injection Attacks on Large Language Models: A Survey",
        "Prompt Injection Attacks on Large Language Models: Benchmarks and Defenses",
    ]
    assert not verified("Prompt Injection Attacks on Large Language Models", titles)
    # With only one of them retrieved, the same prefix is unambiguous.
    assert verified("Prompt Injection Attacks on Large Language Models", titles[:1])


def test_short_or_mid_word_prefixes_stay_unverified():
    titles = ["Prompt Injection Attacks on Large Language Models: A Survey"]
    assert not verified("Prompt Injection Attacks", titles)               # under 25 characters
    assert not verified("Prompt Injection Attacks on Large Lang", titles)  # cuts a word


def test_unchanged_behaviour_for_exact_titles_and_mixed_brackets():
    titles = ["Attention Is All You Need"]
    assert verified("attention is  all you need", titles)
    out = check_citations("X [Source: Attention Is All You Need; Made Up Paper].", titles)
    assert "[Source: Attention Is All You Need; Made Up Paper (unverified)]" in out


def test_web_answer_end_to_end(monkeypatch):
    """Through the answer node, with documents from the web_search tool."""
    docs = rag_graph.web_documents([
        {"url": "https://j.example", "title": JOURNAL_RAW, "content": "Defenses were evaluated."},
        {"url": "https://cmc.example", "title": CMC_RAW, "content": "Attacks were surveyed."},
    ])
    reply = (
        f"Defenses trade security for usability. [Source: {JOURNAL_CITED}]\n\n"
        "Attacks are common. [Source: Prompt Injection Attacks on Large Language Models]\n\n"
        "And something else. [Source: A Paper Nobody Retrieved]"
    )

    class StubLLM:
        def invoke(self, messages):
            return AIMessage(content=reply)

    monkeypatch.setattr(rag_graph, "llm", StubLLM())
    answer = rag_graph.generate_answer_node({
        "messages": [HumanMessage(content="q")], "query": "q", "route": "retrieve",
        "retrieved_docs": docs, "corpus": [], "memory_context": "",
    })["answer"]
    assert f"[Source: {JOURNAL_CITED}]" in answer
    assert "[Source: Prompt Injection Attacks on Large Language Models]" in answer
    assert "[Source: A Paper Nobody Retrieved (unverified)]" in answer
    assert answer.endswith(UNVERIFIED_NOTE.format(n=1))
