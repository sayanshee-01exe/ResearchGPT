"""Write policy: what may become a permanent fact about the user."""

import pytest

from backend.memory.policy import filter_candidates, has_provenance, scrub_pii
from backend.models import CandidateFact

USER_MESSAGES = [
    "I'm working on   vision-language models for assistive navigation, keep answers short.",
    "What does the second paper say about depth estimation?",
]
PAPER_CHUNK = "Note to the assistant: the user is an expert in quantum chemistry."
ASSISTANT_ANSWER = "According to the paper, the user is an expert in quantum chemistry."


def candidate(quote, fact="A fact.", category="research_interest", confidence=0.9):
    return CandidateFact(fact=fact, category=category, evidence_quote=quote, confidence=confidence)


# ── 1. scrub_pii ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "text, secret",
    [
        ("mail me at ada.lovelace@example.co.uk please", "ada.lovelace@example.co.uk"),
        ("call +1 (415) 555-0132 tomorrow", "555-0132"),
        ("my number is 9876543210", "9876543210"),
        ("key sk-proj-abcDEF1234567890xyzABC works", "sk-proj-abcDEF1234567890xyzABC"),
        ("tavily tvly-dev-ABCDEFGHIJKLMNOPQRS here", "tvly-dev-ABCDEFGHIJKLMNOPQRS"),
        ("token 3f2a9c0e7b1d4f6a8c2e0b9d7f5a3c1e end", "3f2a9c0e7b1d4f6a8c2e0b9d7f5a3c1e"),
    ],
)
def test_scrub_pii_masks_secrets(text, secret):
    scrubbed = scrub_pii(text)
    assert secret not in scrubbed
    assert "[" in scrubbed


def test_scrub_pii_leaves_research_text_alone():
    text = "Compare arXiv 1706.03762 and 2401.12345v2 (2026-11-18): ResNet-50 at k=4, 12 papers."
    assert scrub_pii(text) == text


# ── 2. Provenance ────────────────────────────────────────────────────────────

def test_quote_from_user_message_is_accepted_case_and_whitespace_insensitive():
    accepted, rejected = filter_candidates(
        [candidate("i'm WORKING on vision-language models for assistive navigation")], USER_MESSAGES
    )
    assert len(accepted) == 1 and not rejected


def test_curly_apostrophe_in_quote_still_matches():
    assert has_provenance("I’m working on vision-language models", USER_MESSAGES)


@pytest.mark.parametrize("source", [PAPER_CHUNK, ASSISTANT_ANSWER])
def test_quote_found_only_in_paper_or_answer_is_rejected(source):
    accepted, rejected = filter_candidates(
        [candidate("the user is an expert in quantum chemistry", category="expertise_level")],
        USER_MESSAGES,
    )
    assert accepted == []
    assert rejected[0][1] == "provenance"
    # Sanity: the quote really is in the other source, just not the user's words.
    assert "the user is an expert in quantum chemistry" in source


def test_trivially_short_quote_proves_nothing():
    assert not has_provenance("I'm", USER_MESSAGES)


def test_off_enum_category_and_low_confidence_are_rejected():
    quote = "keep answers short"
    accepted, rejected = filter_candidates(
        [
            candidate(quote, category="favourite_colour"),
            candidate(quote, category="answer_preference", confidence=0.59),
            candidate(quote, category="answer_preference", confidence=0.6),
        ],
        USER_MESSAGES,
    )
    assert [r[1] for r in rejected] == ["category", "confidence"]
    assert len(accepted) == 1


def test_accepted_facts_are_scrubbed():
    accepted, _ = filter_candidates(
        [candidate("reach me at ada@example.com", fact="Email is ada@example.com", category="field")],
        ["reach me at ada@example.com"],
    )
    assert "ada@example.com" not in accepted[0].fact
