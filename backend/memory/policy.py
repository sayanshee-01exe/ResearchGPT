"""Write policy: what is allowed to become long-term memory.

Pure functions, no I/O. The central rule is provenance: a fact about the user
must be quoted from something the user typed. Paper chunks, web results and
assistant answers never qualify, which is what stops a PDF saying "the user
is an expert in X" from turning into a permanent belief about them.
"""

import re

from backend.memory import FACT_CATEGORIES
from backend.models import CandidateFact

MIN_CONFIDENCE = 0.6
MAX_ACTIVE_FACTS = 200
# Shorter quotes ("I", "yes") match almost any message, so prove nothing.
MIN_QUOTE_CHARS = 8

# ── PII scrubbing ────────────────────────────────────────────────────────────

_SECRET_RES = [
    re.compile(r"\b(?:sk|pk|rk|tvly)-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b[0-9a-fA-F]{32,}\b"),
]
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Broad candidate, then a digit-count check: 10-15 digits is a phone number,
# while arXiv ids (9 digits) and ISO dates (8) are left alone.
_PHONE_RE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{8,}\d(?![\w.])")


def _mask_phone(match: re.Match) -> str:
    digits = sum(ch.isdigit() for ch in match.group(0))
    return "[phone]" if 10 <= digits <= 15 else match.group(0)


def scrub_pii(text: str) -> str:
    """Mask emails, phone numbers and API-key-like strings."""
    if not text:
        return text
    for pattern in _SECRET_RES:
        text = pattern.sub("[secret]", text)
    text = _EMAIL_RE.sub("[email]", text)
    return _PHONE_RE.sub(_mask_phone, text)


# ── Provenance ───────────────────────────────────────────────────────────────

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Case-fold and collapse whitespace. Curly quotes are straightened because
    models routinely rewrite "I'm" as "I’m" when quoting."""
    return " ".join((text or "").translate(_QUOTE_CHARS).lower().split())


def has_provenance(evidence_quote: str, user_messages: list[str]) -> bool:
    quote = normalize(evidence_quote)
    if len(quote) < MIN_QUOTE_CHARS:
        return False
    return any(quote in normalize(message) for message in user_messages)


# ── Candidate filter ─────────────────────────────────────────────────────────

def filter_candidates(
    candidates: list[CandidateFact], user_messages: list[str]
) -> tuple[list[CandidateFact], list[tuple[CandidateFact, str]]]:
    """Split candidates into (accepted, [(rejected, reason)]).

    `user_messages` must be only what the user typed in the turns being
    consolidated — never assistant answers or retrieved text.
    """
    accepted: list[CandidateFact] = []
    rejected: list[tuple[CandidateFact, str]] = []
    # Quotes are compared after scrubbing, so the messages must be too
    # (idempotent for turns that were scrubbed when logged).
    user_messages = [scrub_pii(m) for m in user_messages]
    for candidate in candidates:
        cleaned = candidate.model_copy(update={
            "fact": scrub_pii(candidate.fact).strip(),
            "evidence_quote": scrub_pii(candidate.evidence_quote).strip(),
        })
        if cleaned.category not in FACT_CATEGORIES:
            rejected.append((candidate, "category"))
        elif cleaned.confidence < MIN_CONFIDENCE:
            rejected.append((candidate, "confidence"))
        elif not cleaned.fact:
            rejected.append((candidate, "empty"))
        elif not has_provenance(cleaned.evidence_quote, user_messages):
            rejected.append((candidate, "provenance"))
        else:
            accepted.append(cleaned)
    return accepted, rejected


def has_capacity(active_count: int) -> bool:
    """New facts are refused once a user holds MAX_ACTIVE_FACTS active ones."""
    return active_count < MAX_ACTIVE_FACTS
