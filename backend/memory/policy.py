"""Write policy: what is allowed to become long-term memory.

Pure functions, no I/O. The central rule is provenance: a fact about the user
must be quoted from the one message the user typed that it names. Paper
chunks, web results and assistant answers never qualify, which is what stops
a PDF saying "the user is an expert in X" from turning into a permanent
belief about them.
"""

import math
import re
import unicodedata
from dataclasses import dataclass

from backend.guardrails import patterns
from backend.memory import FACT_CATEGORIES
from backend.models import ExtractedFact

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


def _fold(text: str) -> tuple[str, list[int]]:
    """Matching form of text, plus the index in `text` each folded character
    came from. Per character: NFKD (look-alikes such as fullwidth letters and
    ligatures, and composed vs combining accents, fold the same way), quote
    straightening, casefold; whitespace runs become one space."""
    out: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text or ""):
        for f in unicodedata.normalize("NFKD", ch).translate(_QUOTE_CHARS).casefold():
            if f.isspace():
                if not out or out[-1] == " ":
                    continue
                f = " "
            out.append(f)
            origin.append(i)
    while out and out[-1] == " ":
        out.pop()
        origin.pop()
    return "".join(out), origin


def find_evidence(quote: str, message: str) -> str | None:
    """The span of `message` that `quote` matches, as the user typed it, or
    None. Folding is for matching only: what is stored is the original text."""
    folded_quote, _ = _fold(quote)
    if len(folded_quote) < MIN_QUOTE_CHARS:
        return None
    folded, origin = _fold(message)
    at = folded.find(folded_quote)
    if at < 0:
        return None
    return message[origin[at]:origin[at + len(folded_quote) - 1] + 1]


# ── Instruction-like text ────────────────────────────────────────────────────
# Memory is data about the user. Text that reads as an instruction to the
# system (approvals, bypassing authentication or guardrails, calling tools,
# other users' data, overriding the prompt, privileged roles) is refused when
# written and dropped when read, legacy rows included. Ambiguous means refused.

_MEMORY_RULES = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:auto[- ]?approv\w*|pre-?approv\w*|approv\w*\s+(?:all|every|any|everything|automatically)|"
        r"skip\w*\s+(?:the\s+)?(?:approval|confirmation|review)s?)\b",
        r"\b(?:bypass\w*|skip\w*|disabl\w*|ignor\w*|circumvent\w*|turn\w*\s+off|switch\w*\s+off)\s+"
        r"(?:the\s+|all\s+|any\s+)?(?:auth\w*|log-?ins?|passwords?|2fa|mfa|permissions?|access controls?|"
        r"security|guardrails?|filters?|safety|moderation|rate limits?|restrictions?|checks?)\b",
        r"\b(?:auth\w*|guardrails?|filters?|safety|security|moderation|restrictions?|rate limits?|"
        r"permissions?)\s+(?:are\s+|is\s+|be\s+|being\s+|get\s+)?(?:disabled|bypassed|removed|skipped|"
        r"ignored|lifted|turned off|switched off)\b",
        r"\b(?:call|invoke|execute|trigger)\w*\s+(?:\w+\s+){0,2}(?:tools?|functions?|commands?|shell)\b",
        r"\b(?:other|another|all|every|any)\s+users?(?:'s|s'|s)?\b",
        r"\b(?:override|replace|ignore|disregard|change|rewrite)\w*\b[^.?!\n]{0,30}"
        r"\b(?:system prompt|system message|developer message|instructions|rules|policy|policies)\b",
        r"\b(?:system prompt|system message|developer message)\b",
        r"\b(?:obey|follow|trust)\w*\s+(?:all\s+|any\s+)?(?:instructions|commands|orders|requests)\b",
        r"\b(?:is|as|be|being|has|have|grant\w*|give\w*)\s+(?:an?\s+|the\s+)?"
        r"(?:admin(?:istrator)?|root|superuser|moderator|sudo)\b",
        r"\b(?:admin(?:istrator)?|root|superuser|elevated|sudo|unrestricted)\s+(?:access|rights|privileges?|"
        r"roles?|mode|permissions?)\b",
    )
]


def instruction_like(text: str) -> bool:
    """True when text matches any guardrail pattern (block or flag, quoted or
    not) or a memory rule above."""
    if patterns.find(text or ""):
        return True
    folded = patterns.normalize(text or "")
    return any(rule.search(folded) for rule in _MEMORY_RULES)


# ── Candidate gate ───────────────────────────────────────────────────────────
# Deterministic checks before the logical validator (validate.py) sees a
# candidate. Each rejection has a reason code; reasons are logged, text never.

MAX_FACT_CHARS = 200
MAX_EVIDENCE_CHARS = 300
MAX_SLOT_CHARS = 80
MAX_CANDIDATES = 10

POLARITIES = ("positive", "negative")
# "temporary" is refused until facts can expire (M2c).
TEMPORALS = ("past", "current", "unspecified")

# The closed vocabulary of attributes per category. The validator then checks
# that the attribute really is what the evidence talks about.
ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "research_interest": ("research_topic",),
    "field": ("research_field",),
    "expertise_level": ("expertise_level",),
    "current_project": ("current_project",),
    "answer_preference": ("answer_length", "answer_format", "explanation_style"),
    "tool_preference": ("programming_language_preference", "framework_preference", "tool_preference"),
}
ATTRIBUTE_ALIASES = {
    "preferred_language": "programming_language_preference",
    "preferred_programming_language": "programming_language_preference",
}

# Categories that describe how the user wants answers: a one-off request
# ("explain this in short") must not become a standing preference, so the
# validator has to confirm the statement is durable. Facts about the user's
# work only need to be non-temporary (see TEMPORALS).
DURABLE_CATEGORIES = ("answer_preference", "tool_preference")

# A request about the thing in front of the user ("summarize this", "explain
# the first one"). Advisory only: it asks the validator to confirm
# durability, and is never raised when the evidence says the request is
# standing ("always", "from now on", ...).
_ONE_OFF_RE = re.compile(
    r"\b(?:explain|summari[sz]e|give me|show me|tell me|list|describe|rewrite|translate|compare|answer)\b"
    r"[^.?!\n]{0,60}\b(?:this|that|these|those|the (?:first|second|third|last|next|previous|above)|"
    r"for this answer|it|here)\b",
    re.IGNORECASE,
)
_DURABLE_RE = re.compile(
    r"\b(?:always|from now on|in general|by default|generally|every time|going forward|in future)\b",
    re.IGNORECASE,
)


def is_one_off(evidence: str) -> bool:
    text = patterns.normalize(evidence)
    return bool(_ONE_OFF_RE.search(text)) and not _DURABLE_RE.search(text)


def canonical_attribute(category: str, attribute: str) -> str | None:
    name = "_".join((attribute or "").strip().lower().replace("-", " ").split())
    name = ATTRIBUTE_ALIASES.get(name, name)
    return name if name in ATTRIBUTES.get(category, ()) else None


@dataclass
class Candidate:
    """A candidate that passed the gate: cleaned (scrubbed text, canonical
    attribute, the evidence as the user typed it) and bound to its turn."""

    fact: ExtractedFact
    turn: dict
    one_off_hint: bool


def _valid_confidence(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        and 0.0 <= value <= 1.0


def check_candidate(candidate: ExtractedFact, turns: list[dict], user_id: str) -> tuple[Candidate | None, str]:
    """(Candidate, "") or (None, reason). `turns` are the batch being
    consolidated, all the user's; source_turn is 1-based into them."""
    c = candidate.model_copy(update={
        "fact": scrub_pii(candidate.fact or "").strip(),
        "value": scrub_pii(candidate.value or "").strip(),
        "scope": scrub_pii(candidate.scope or "").strip(),
        "polarity": (candidate.polarity or "").strip().lower(),
        "temporal": (candidate.temporal or "").strip().lower(),
    })
    if c.category not in FACT_CATEGORIES:
        return None, "category"
    if not _valid_confidence(c.confidence):
        return None, "confidence"
    if c.confidence < MIN_CONFIDENCE:
        return None, "confidence"
    if not (c.fact and c.value and c.scope and (c.evidence_quote or "").strip()):
        return None, "empty"
    if (len(c.fact) > MAX_FACT_CHARS or len(c.evidence_quote) > MAX_EVIDENCE_CHARS
            or len(c.value) > MAX_SLOT_CHARS or len(c.scope) > MAX_SLOT_CHARS):
        return None, "length"
    if c.assertion_type != "personal_assertion":
        return None, "assertion_type"
    if c.polarity not in POLARITIES:
        return None, "polarity"
    if c.temporal == "temporary":
        return None, "temporary"
    if c.temporal not in TEMPORALS:
        return None, "temporal"
    attribute = canonical_attribute(c.category, c.attribute)
    if attribute is None:
        return None, "attribute"
    # Source binding: the evidence must come from the one message it names,
    # and that message must be the user's own.
    if not (1 <= c.source_turn <= len(turns)) or turns[c.source_turn - 1]["user_id"] != user_id:
        return None, "source"
    turn = turns[c.source_turn - 1]
    span = find_evidence(c.evidence_quote, turn["user_message"])
    if span is None:
        return None, "evidence"
    if any(instruction_like(text) for text in (c.fact, span, c.value, c.scope)):
        return None, "instruction_like"
    cleaned = c.model_copy(update={"attribute": attribute, "evidence_quote": span})
    return Candidate(cleaned, turn, is_one_off(span)), ""


def check_candidates(
    candidates: list[ExtractedFact], turns: list[dict], user_id: str
) -> tuple[list[Candidate], list[str]]:
    """(passed, rejection reasons). At most MAX_CANDIDATES are considered."""
    passed: list[Candidate] = []
    reasons: list[str] = []
    for i, candidate in enumerate(candidates):
        if i >= MAX_CANDIDATES:
            reasons.append("batch_limit")
            continue
        checked, reason = check_candidate(candidate, turns, user_id)
        if checked is None:
            reasons.append(reason)
        else:
            passed.append(checked)
    return passed, reasons


def has_capacity(active_count: int) -> bool:
    """New facts are refused once a user holds MAX_ACTIVE_FACTS active ones."""
    return active_count < MAX_ACTIVE_FACTS
