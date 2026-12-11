"""Output checks: citation post-check, secret redaction, streaming redaction."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend import rag_graph
from backend.guardrails import output
from backend.guardrails.output import (
    REDACTED,
    UNCITED_NOTE,
    StreamRedactor,
    check_citations,
    redact,
)

TITLES = ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers"]


# ── Citations ────────────────────────────────────────────────────────────────

def test_known_citations_pass_unchanged():
    answer = "Transformers use attention [Source: attention is all  you need]."
    assert check_citations(answer, TITLES) == answer


def test_unknown_citation_is_marked_unverified_with_a_note():
    out = check_citations(
        "Claim A [Source: Attention Is All You Need]. Claim B [Source: GPT-7 Report].", TITLES
    )
    assert "[Source: Attention Is All You Need]" in out
    assert "[Source: GPT-7 Report (unverified)]" in out
    assert out.endswith(output.UNVERIFIED_NOTE.format(n=1))


def test_several_sources_in_one_bracket_are_checked_separately():
    out = check_citations("X [Source: Attention Is All You Need; Made Up].", TITLES)
    assert "[Source: Attention Is All You Need; Made Up (unverified)]" in out


def test_html_escaped_title_in_citation_matches():
    out = check_citations('Y [Source: Q&amp;A &quot;Bench&quot;].', ['Q&A "Bench"'])
    assert "unverified" not in out


def test_answer_without_citations_gets_a_note_when_docs_were_retrieved():
    assert check_citations("Plain answer.", TITLES) == f"Plain answer.\n\n{UNCITED_NOTE}"
    assert check_citations("Plain answer.", []) == "Plain answer."


@pytest.mark.parametrize("text", [
    "The [CLS] token pools the sequence; [MASK] hides tokens.",
    "See [the docs](https://example.com) and - [ ] todo.",
])
def test_other_brackets_are_not_citations(text):
    out = check_citations(text + " [Source: BERT: Pre-training of Deep Bidirectional Transformers]", TITLES)
    assert out.startswith(text) and "unverified" not in out and "Note" not in out


def test_check_is_idempotent():
    once = check_citations("Z [Source: Nope].", TITLES)
    assert check_citations(once, TITLES) == once


class StubLLM:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return AIMessage(content=self.text)


def answer(monkeypatch, route, text, docs=()):
    monkeypatch.setattr(rag_graph, "llm", StubLLM(text))
    return rag_graph.generate_answer_node({
        "messages": [HumanMessage(content="q")], "query": "q", "route": route,
        "retrieved_docs": list(docs), "corpus": [], "memory_context": "",
    })


def test_answer_node_checks_citations_on_the_retrieve_route(monkeypatch):
    docs = [Document(page_content="c", metadata={"title": TITLES[0]})]
    result = answer(monkeypatch, "retrieve", "A [Source: Attention Is All You Need]; B [Source: Fake].", docs)
    assert "[Source: Fake (unverified)]" in result["answer"]
    assert result["messages"][0].content == result["answer"]


def test_answer_node_does_not_demand_citations_without_retrieval(monkeypatch):
    assert answer(monkeypatch, "direct_answer", "Softmax normalises.")["answer"] == "Softmax normalises."


def test_retrieve_prompt_asks_for_the_citation_format(monkeypatch):
    assert "[Source: Title]" in rag_graph.ANSWER_STYLE


# ── Redaction ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("secret", [
    "sk-proj-AbCdEfGhIjKlMnOpQrStUv123456",
    "tvly-dev-AbCdEfGhIjKlMnOpQr",
    "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz012345",
    "AKIAABCDEFGHIJKLMNOP",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhZGEifQ.c2lnbmF0dXJlLXNpZw",
    "Bearer abcdefghijklmnopqrstuvwx",
])
def test_secret_patterns_are_redacted(secret):
    out = redact(f"Here it is: {secret} — done.")
    assert secret not in out and REDACTED in out


def test_own_secrets_are_redacted_exactly_if_long_enough(monkeypatch):
    monkeypatch.setenv("QDRANT_API_KEY", "q" * 15 + "Z")  # 16 chars, no known prefix
    monkeypatch.setenv("JWT_SECRET", "short-secret")  # under 16: ignored
    out = redact(f"Qdrant key {'q' * 15}Z and a short-secret here.")
    assert "q" * 15 + "Z" not in out and "short-secret here" in out


def test_only_the_four_app_secrets_are_matched_exactly(monkeypatch):
    monkeypatch.setenv("SOME_OTHER_TOKEN", "x" * 20)
    assert redact("x" * 20) == "x" * 20


@pytest.mark.parametrize("marker", ["<user_memory>", "</user_memory>", "<skills>", "</ SKILLS >"])
def test_memory_markers_are_redacted(marker):
    assert marker not in redact(f"Before {marker} after")


@pytest.mark.parametrize("text", [
    "Contact the authors at ada@uni.edu.",
    "Dataset sha256 is 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08.",
    "Use scikit-learn and sk-learn style APIs.",
])
def test_ordinary_text_is_untouched(text):
    assert redact(text) == text


# ── Streaming ────────────────────────────────────────────────────────────────

def stream(pieces, holdback=output.STREAM_HOLDBACK_CHARS):
    redactor = StreamRedactor(holdback)
    emitted = [redactor.feed(p) for p in pieces] + [redactor.flush()]
    return [e for e in emitted if e]


def test_secret_split_across_chunks_never_streams():
    secret = "sk-proj-AbCdEfGhIjKlMnOpQrStUv123456"
    emitted = stream(["The key is ", secret[:10], secret[10:25], secret[25:], " ok."])
    assert all(secret[:12] not in e for e in emitted)
    assert "".join(emitted) == f"The key is {REDACTED} ok."


def test_bearer_token_split_at_its_space_never_streams():
    emitted = stream(["Auth: Bearer ", "abcdefghijklmnopqrstuvwx", " end"])
    assert "".join(emitted) == f"Auth: {REDACTED} end"
    assert all("abcdefgh" not in e for e in emitted)


def test_holdback_is_capped_and_flushed():
    emitted = stream(["a" * 100, "b" * 100, "c" * 100, " tail"], holdback=256)
    assert emitted[0] == "a" * 100 + "b" * 100 + "c" * 100  # flushed at the cap
    assert "".join(emitted) == "a" * 100 + "b" * 100 + "c" * 100 + " tail"


def test_default_holdback_is_256():
    assert output.STREAM_HOLDBACK_CHARS == 256


def test_plain_text_streams_unchanged():
    pieces = ["The answer ", "is forty", " two.\nNext", " line."]
    assert "".join(stream(pieces)) == "".join(pieces)
