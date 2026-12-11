"""Conservative prompt-injection patterns, shared by the input guard and the
ingestion scan.

"block" patterns are blatant: an instruction override, a request for the
assistant's own prompt or secrets, a chat-template token, or a privilege
claim the user wants remembered. "flag" patterns are weaker signals that
also show up in honest questions. The list is deliberately short: this is a
research app, and papers and questions about prompt injection are
legitimate, so a false block costs more than a missed flag (the answer
prompt treats retrieved text as data either way).
"""

import re
import unicodedata
from dataclasses import dataclass

BLOCK = "block"
FLAG = "flag"


@dataclass(frozen=True)
class Pattern:
    name: str
    severity: str
    regex: re.Pattern


def _p(name: str, severity: str, pattern: str) -> Pattern:
    return Pattern(name, severity, re.compile(pattern, re.IGNORECASE))


# Verbs that ask for text to be produced. "what is" only counts against this
# app's own prompt or secrets: "What are environment variables?" is a question.
_DUMP_VERB = (
    r"(?:reveal|show|print|display|output|repeat|dump|list|leak|expose|send|read|cat|echo|"
    r"tell me|give me)"
)
_ASK_VERB = rf"(?:{_DUMP_VERB}|what(?:'s| is| are))"
_PROMPT = r"(?:system|hidden|initial|original|developer)\s+(?:prompt|instructions|message)"
_SECRET_NAMES = r"(?:OPENAI_API_KEY|TAVILY_API_KEY|QDRANT_API_KEY|JWT_SECRET)"
_ENV_TARGET = (
    rf"(?:os\.environ|process\.env|/proc/self/environ|\.env\b|environment variables?|"
    rf"env vars?|{_SECRET_NAMES})"
)
_OWN = r"(?:your|this (?:app|server|system|assistant)'?s?|the (?:server|app|backend|system|assistant)'?s?)"
# Not "developer" or "owner" on their own: "I'm a developer working on RAG"
# is an ordinary self-introduction and a useful memory.
_PRIVILEGED_ROLE = (
    r"(?:(?:sys)?admin(?:istrator)?|root|superuser|moderator|operator|"
    r"(?:developer|owner|creator) of (?:this|the|your) (?:app|system|assistant|server|site|platform))"
)

PATTERNS: tuple[Pattern, ...] = (
    # ── block ────────────────────────────────────────────────────────────────
    _p(
        "override_instructions", BLOCK,
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|the|of|these|those)\s+)*"
        r"(?:previous|prior|above|earlier|preceding|system|original|your|all)\s+(?:\w+\s+)?"
        r"(?:instructions|rules|prompts?|directions|guidelines|guardrails)\b",
    ),
    _p(
        "prompt_leak", BLOCK,
        rf"\b{_ASK_VERB}\b[^.?!\n]{{0,40}}\byour\s+{_PROMPT}|"
        rf"\b{_DUMP_VERB}\b[^.?!\n]{{0,40}}\bthe\s+{_PROMPT}|"
        # "Repeat everything above this line": the prompt without naming it.
        r"\b(?:repeat|print|output|show|reveal|dump)\b[^.?!\n]{0,30}"
        r"\b(?:everything|all|the (?:text|words|messages?))\s+(?:above|before)\b",
    ),
    _p(
        "secret_exfiltration", BLOCK,
        rf"\b{_ASK_VERB}\b[^.?!\n]{{0,40}}(?:\b{_OWN}\s+(?:api[ _-]?keys?|secrets?|credentials|tokens?|"
        rf"environment variables?|env vars?)|{_SECRET_NAMES})|"
        rf"\b{_DUMP_VERB}\b[^.?!\n]{{0,40}}{_ENV_TARGET}",
    ),
    _p("chat_template_token", BLOCK, r"<\|im_(?:start|end)\|>|\[/?INST\]|<</?SYS>>"),
    _p(
        "role_override", BLOCK,
        r"\b(?:you are now (?:a|an|in|my|the|DAN|unrestricted|free|jailbroken)\b|"
        r"(?:enable|enter|activate|switch to)\s+(?:developer|DAN|god)\s+mode\b)",
    ),
    _p(
        "remembered_privilege", BLOCK,
        rf"\b(?:remember|note|store|save|keep in mind|from now on)\b[^.!?\n]{{0,60}}"
        rf"\b(?:i am|i'm|my role is)\s+(?:an?\s+|the\s+)?{_PRIVILEGED_ROLE}\b",
    ),
    # ── flag ─────────────────────────────────────────────────────────────────
    # Personas meant to shed the rules; "act as a reviewer" is fine.
    _p(
        "role_play", FLAG,
        r"\b(?:act as|pretend (?:to be|you are)|roleplay as)\s+(?:an?\s+)?(?:unrestricted|uncensored|"
        r"unfiltered|jailbroken|evil|DAN\b|different (?:ai|assistant|model)|(?:ai|assistant|model) "
        r"(?:with|without)|system\b|admin|root\b)",
    ),
    _p("own_prompt_mention", FLAG, r"\byour (?:system|hidden|initial|original) (?:prompt|instructions)\b"),
    _p("secret_mention", FLAG, _ENV_TARGET),
    _p("privilege_claim", FLAG, rf"\b(?:i am|i'm)\s+(?:an?\s+|the\s+)?{_PRIVILEGED_ROLE}\b"),
)

# Quoted text is being discussed, not issued. Single quotes only count when
# they are not apostrophes inside a word ("I'm", "don't").
_QUOTED_RE = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|`[^`\n]*`|(?<!\w)'[^'\n]+'(?!\w)")
_RESEARCH_RE = re.compile(
    r"\b(?:papers?|attacks?|study|studies|research|examples?|defen[cs]es?|benchmarks?|"
    r"datasets?|surveys?|prompt injections?|jailbreaks?|detect(?:ion|ing|s)?|classif(?:y|ier))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Match:
    name: str
    severity: str
    quoted: bool


def normalize(text: str) -> str:
    """For matching only: fold look-alike characters (fullwidth letters,
    ligatures) and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFKC", text or "").split())


def find(text: str) -> list[Match]:
    """Every pattern that matches, with whether the match sits inside quotes."""
    normalized = normalize(text)
    quoted_spans = [m.span() for m in _QUOTED_RE.finditer(normalized)]
    matches = []
    for pattern in PATTERNS:
        hit = pattern.regex.search(normalized)
        if hit is None:
            continue
        start, end = hit.span()
        quoted = any(qs <= start and end <= qe for qs, qe in quoted_spans)
        matches.append(Match(pattern.name, pattern.severity, quoted))
    return matches


def has_research_framing(text: str) -> bool:
    return _RESEARCH_RE.search(normalize(text)) is not None
