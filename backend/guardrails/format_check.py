"""Deterministic answer-length check. No model call, and it never changes the
answer: the result only goes into memory_debug (shown in Graph state), tests
and the live eval.

The limits match SHORT_LIMITS, DETAILED_LIMITS and the default shape in
backend/rag_graph.py.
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

# mode -> (max sections, max bullets per section, max total bullets,
#          Takeaway allowed, table allowed)
LIMITS = {
    SHORT: (2, 3, 6, False, False),
    DEFAULT: (4, 4, None, True, True),
    DETAILED: (5, 5, None, True, True),
}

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
    """Count sections and bullets and check them against mode's limits.

    ok covers the length limits only. duplicate_items (the same bullet title
    twice) is reported for every mode but does not change ok."""
    max_sections, max_per_section, max_total, takeaway_ok, table_ok = LIMITS.get(mode, LIMITS[DEFAULT])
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
    has_takeaway = any(_TAKEAWAY_RE.match(line) for line in text.splitlines())
    has_table = bool(_TABLE_RE.search(text))
    seen: set[str] = set()
    duplicates: list[str] = []
    for title in titles:
        if title and title in seen and title not in duplicates:
            duplicates.append(title)
        seen.add(title)

    reasons = []
    if sections > max_sections:
        reasons.append(f"{sections} sections (max {max_sections})")
    biggest = max([loose_bullets, *bullets_per_section])
    if biggest > max_per_section:
        reasons.append(f"{biggest} bullets in one section (max {max_per_section})")
    if max_total is not None and total_bullets > max_total:
        reasons.append(f"{total_bullets} bullets in total (max {max_total})")
    if has_takeaway and not takeaway_ok:
        reasons.append("Takeaway line not allowed")
    if has_table and not table_ok:
        reasons.append("table not allowed")

    return {
        "mode": mode,
        "sections": sections,
        "bullets_per_section": bullets_per_section,
        "loose_bullets": loose_bullets,
        "total_bullets": total_bullets,
        "has_takeaway": has_takeaway,
        "has_table": has_table,
        "duplicate_items": duplicates,
        "ok": not reasons,
        "reasons": reasons,
    }
