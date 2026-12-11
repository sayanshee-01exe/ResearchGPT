"""Deterministic answer-length check. No model call, and it never changes the
answer: the result only goes into memory_debug (shown in Graph state), tests
and the live eval.

The limits match SHORT_LIMITS, DEFAULT_SHAPE and DETAILED_LIMITS in
backend/rag_graph.py, with some slack on the word counts.
"""

import re

SHORT, DETAILED, DEFAULT = "short", "detailed", "default"

# Whole phrases only. Bare "short" and "brief" are never enough, so
# "short-term memory", "a brief history of" and "shortest path" are not
# length requests; "in short supply" and "one line of code" are guarded.
_SHORT_RE = re.compile(
    r"\b(?:short|brief|concise|quick)\s+(?:answers?|repl(?:y|ies)|responses?|summary|"
    r"version|overview|explanations?)\b"
    r"|\b(?:keep\s+it|make\s+it|be)\s+(?:short|brief|concise)\b"
    r"|\bin\s+short\b(?!\s+supply)|\bin\s+brief\b|\bin\s+a\s+nutshell\b"
    r"|\bjust\s+the\s+gist\b"
    r"|\bbriefly\b|\bconcise(?:ly)?\b|\btl;?\s?dr\b"
    r"|\bin\s+(?:one|a\s+single|1)\s+(?:line|sentence)\b|\bone[- ]liner\b"
    r"|\bone[- ]line\b(?!\s+of\b)",
    re.IGNORECASE,
)
_DETAILED_RE = re.compile(
    r"\b(?:detailed|in[- ]depth|thorough(?:ly)?|comprehensive|step[- ]by[- ]step|"
    r"deep[- ]dive|elaborate)\b"
    r"|\bin\s+(?:more\s+|great\s+|full\s+)?detail\b"
    r"|\bexplain\s+(?:it\s+|this\s+|that\s+)?fully\b"
    r"|\b(?:long|longer|full|complete)\s+(?:answers?|explanations?|version)\b",
    re.IGNORECASE,
)

SHORT_BULLETS = (3, 5)
SHORT_MAX_WORDS = 150
DEFAULT_MAX_SECTIONS = 4
DEFAULT_MAX_BULLETS_PER_SECTION = 4
DETAILED_MIN_SECTIONS = 4
DETAILED_MIN_WORDS = 300
# The prompt tells the model to answer greetings, thanks and one-fact
# questions in 1-3 plain sentences. Such a reply is fine at any length
# setting except DETAILED, which asks for depth.
PLAIN_MAX_WORDS = 60

_FENCE_RE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_CITATION_RE = re.compile(r"\[Source:\s*[^\]\n]+?\s*\]")
# A Markdown heading, or a bold label alone on its line ("**Method**"):
# ANSWER_FORMAT allows either as a section heading.
_SECTION_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s+\S.*|\*\*[^*\n]+\*\*:?)\s*$")
# Top-level list items only; nested sub-bullets belong to their parent.
_BULLET_RE = re.compile(r"^ ?(?:[-*+]|\d+[.)])\s+(\S.*)$")
_TAKEAWAY_RE = re.compile(r"^\s*(?:\*\*|__)?takeaway\b", re.IGNORECASE)
_TABLE_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", re.MULTILINE)
# A bullet's title is the text before " - " (or an en/em dash), else before
# the first colon. Dash first: paper titles often contain a colon.
_DASH_RE = re.compile(r"\s[-–—]\s")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’.\-][A-Za-z0-9]+)*")


def match_length(text: str | None) -> tuple[str, str] | None:
    """(mode, matched phrase) or None. If both kinds appear, the one
    mentioned last wins ("not too detailed, keep it short")."""
    if not text:
        return None
    found = [(m.start(), SHORT, m.group(0)) for m in _SHORT_RE.finditer(text)]
    found += [(m.start(), DETAILED, m.group(0)) for m in _DETAILED_RE.finditer(text)]
    if not found:
        return None
    _, mode, phrase = max(found)
    return mode, " ".join(phrase.lower().split())


def detect_length(text: str | None) -> str | None:
    """"short", "detailed" or None (see match_length)."""
    found = match_length(text)
    return found[0] if found else None


def decide_length_mode(message: str | None, stored: str | None) -> tuple[str, str, str | None]:
    """(mode, source, matched phrase): the current message first, then the
    stored preference, then the default. The single place the mode is
    decided; the phrase is None unless the message decided it."""
    found = match_length(message)
    if found:
        return found[0], "message", found[1]
    if stored in (SHORT, DETAILED):
        return stored, "stored", None
    return DEFAULT, "default", None


def _item_title(bullet: str) -> str:
    parts = _DASH_RE.split(bullet, maxsplit=1)
    title = parts[0] if len(parts) > 1 else bullet.split(":", 1)[0]
    title = re.sub(r"[*_`]", "", title)
    return " ".join(re.sub(r"[^\w\s]", " ", title.lower()).split())


def check_length_limits(answer: str, mode: str) -> dict:
    """Count sections, bullets and words and check them against the mode.

    ok covers the shape and length only. duplicate_items (the same bullet
    title twice) is reported for every mode but does not change ok."""
    text = _CITATION_RE.sub("", _FENCE_RE.sub("", answer or ""))

    sections = 0
    bullets_per_section: list[int] = []
    loose_bullets = 0  # bullets before the first section heading
    titles: list[str] = []
    for line in text.splitlines():
        if _SECTION_RE.match(line):
            sections += 1
            bullets_per_section.append(0)
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            if sections:
                bullets_per_section[-1] += 1
            else:
                loose_bullets += 1
            titles.append(_item_title(bullet.group(1)))

    total_bullets = loose_bullets + sum(bullets_per_section)
    word_count = len(_WORD_RE.findall(text))
    has_takeaway = any(_TAKEAWAY_RE.match(line) for line in text.splitlines())
    has_table = bool(_TABLE_RE.search(text))
    seen: set[str] = set()
    duplicates: list[str] = []
    for title in titles:
        if title and title in seen and title not in duplicates:
            duplicates.append(title)
        seen.add(title)

    plain = sections == 0 and total_bullets == 0 and word_count <= PLAIN_MAX_WORDS
    reasons = []
    if mode == SHORT and not plain:
        if sections:
            reasons.append(f"{sections} sections (SHORT allows none)")
        low, high = SHORT_BULLETS
        if not low <= total_bullets <= high:
            reasons.append(f"{total_bullets} bullets (SHORT needs {low}-{high})")
        if has_takeaway:
            reasons.append("Takeaway line not allowed")
        if word_count > SHORT_MAX_WORDS:
            reasons.append(f"{word_count} words (max {SHORT_MAX_WORDS})")
    elif mode == DETAILED:
        if sections < DETAILED_MIN_SECTIONS:
            reasons.append(f"{sections} sections (DETAILED needs at least {DETAILED_MIN_SECTIONS})")
        if word_count < DETAILED_MIN_WORDS:
            reasons.append(f"{word_count} words (DETAILED needs at least {DETAILED_MIN_WORDS})")
    elif mode != SHORT:  # DEFAULT, and any unknown mode
        if sections > DEFAULT_MAX_SECTIONS:
            reasons.append(f"{sections} sections (max {DEFAULT_MAX_SECTIONS})")
        biggest = max([loose_bullets, *bullets_per_section])
        if biggest > DEFAULT_MAX_BULLETS_PER_SECTION:
            reasons.append(f"{biggest} bullets in one section (max {DEFAULT_MAX_BULLETS_PER_SECTION})")

    return {
        "mode": mode,
        "sections": sections,
        "bullets_per_section": bullets_per_section,
        "loose_bullets": loose_bullets,
        "total_bullets": total_bullets,
        "word_count": word_count,
        "has_takeaway": has_takeaway,
        "has_table": has_table,
        "duplicate_items": duplicates,
        "ok": not reasons,
        "reasons": reasons,
    }
