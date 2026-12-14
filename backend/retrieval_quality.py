"""Retrieval-time filtering of one paper search (P2a-2a).

Each search asks Qdrant for POOL_FACTOR × k candidates and keeps at most k:
1. score check: a paper chunk needs a finite cosine in [-1, 1] (a bool, NaN,
   inf, text or a missing score is dropped, never waved through);
2. structural fragments dropped (bare headings, TOC lines, report metadata),
   so a heading can never set the cutoff;
3. cutoff on raw scores, per search: score >= top - REL_MARGIN and
   >= ABS_FLOOR, top taken after step 2;
4. limitation-type questions rank limitations/discussion/conclusion... chunks
   up by SECTION_BOOST: ranking only, after the cutoff;
5. a candidate whose text is contained in an already kept chunk of the same
   document is dropped (kept chunks, earlier searches' included, never are);
6. at most k kept, never padded.
REL_MARGIN and ABS_FLOOR are uncalibrated starting values. Step 5 is lexical:
it cannot tell whether two passages mean the same thing, so it only removes
text another kept chunk already holds.

Not done here (P2a-2b): a global chunk or token budget, cross-search
selection, a top-chunk guarantee, comparison balancing, a web cap.
"""

import math
import re
from numbers import Real

from langchain_core.documents import Document

from backend.checkpointer import env_number
from backend.chunking import (
    _CONTENTS_RE,
    _DOT_ENTRY_RE,
    _NUMBERED_RE,
    _WIDE_ENTRY_RE,
    SECTION_NAMES,
    is_heading,
    section_kind,
)

REL_MARGIN = env_number("RETRIEVAL_REL_MARGIN", "0.15", minimum=0, maximum=1)
ABS_FLOOR = env_number("RETRIEVAL_ABS_FLOOR", "0.20", minimum=-1, maximum=1)
POOL_FACTOR = 3
SECTION_BOOST = 0.05
# Qdrant may return a cosine a hair outside [-1, 1].
SCORE_TOLERANCE = 1e-6
# A contained candidate must hold at least this share of the kept chunk's words.
CONTAINED_MIN_RATIO = 0.9


def valid_score(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    score = float(value)
    if not math.isfinite(score) or abs(score) > 1 + SCORE_TOLERANCE:
        return None
    return score


# ── Structural fragments ─────────────────────────────────────────────────────

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_DATE_RE = re.compile(
    rf"^(?:{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH},?\s+\d{{4}}|{_MONTH},?\s+\d{{4}}"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4})$",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+){0,3}(?:[-_]?[a-z0-9]+)?$", re.IGNORECASE)
_ID_RE = re.compile(r"^(?=.*\d)[A-Za-z0-9][A-Za-z0-9._/-]{1,40}$")
_NAME_RE = re.compile(r"^[A-Z][\w.'’-]*(?:\s+[A-Z][\w.'’-]*){0,3}$")
_STATUS_WORDS = {
    "draft", "final", "approved", "released", "published", "in review", "under review",
    "confidential", "internal", "public", "restricted", "unclassified", "official",
}
_LABEL_RE = re.compile(
    r"^(?P<label>report date|date|last updated|version|authors?|prepared by|document id"
    r"|classification|status)\s*:\s*(?P<value>.+)$",
    re.IGNORECASE,
)


def _metadata_line(line: str) -> bool:
    """"Label: value" only when the value has the label's own shape: a date,
    a version, an id, a status word, or names. "Status: Training converged."
    is a finding, not metadata."""
    m = _LABEL_RE.match(line)
    if not m:
        return False
    label, value = m["label"].casefold(), m["value"].strip()
    if label in ("report date", "date", "last updated"):
        return bool(_DATE_RE.match(value))
    if label == "version":
        return bool(_VERSION_RE.match(value))
    if label == "document id":
        return bool(_ID_RE.match(value))
    if label in ("status", "classification"):
        return value.casefold() in _STATUS_WORDS
    names = [p.strip() for p in re.split(r",|;|&|\band\b", value) if p.strip()]
    return 0 < len(names) <= 10 and all(_NAME_RE.match(n) for n in names)


def _known_name(text: str) -> bool:
    m = _NUMBERED_RE.match(text)
    return text.casefold() in SECTION_NAMES or bool(m and m["text"].casefold() in SECTION_NAMES)


def _line_kind(raw: str) -> str | None:
    """"anchor": certainly structure (a known section name, report metadata,
    a dot-leader TOC entry, "Contents"). "weak": a numbered title, which a
    short finding or an algorithm step can also look like. None: content."""
    line = raw.strip()
    if _metadata_line(line) or _CONTENTS_RE.match(line) or _DOT_ENTRY_RE.match(line) or _known_name(line):
        return "anchor"
    wide = _WIDE_ENTRY_RE.match(line)
    if wide:
        # Only a heading followed by a page number: "Accuracy    85" is a table row.
        text = wide["text"]
        if _known_name(text):
            return "anchor"
        return "weak" if is_heading(text) and _NUMBERED_RE.match(text) else None
    return "weak" if is_heading(line) and _NUMBERED_RE.match(line) else None


def is_fragment(text: str) -> bool:
    """Every line is structure and at least one is certainly structure. An
    all-caps line, a numbered list of steps or a single numbered title is
    kept: when in doubt the chunk stays."""
    kinds = [_line_kind(line) for line in text.splitlines() if line.strip()]
    return bool(kinds) and None not in kinds and "anchor" in kinds


# ── Section ranking ──────────────────────────────────────────────────────────

_LIMITATION_QUESTION_RE = re.compile(
    r"\b(?:limitations?|weakness(?:es)?|drawbacks?|shortcomings?|failure cases?|caveats?"
    r"|future work|open problems?)\b",
    re.IGNORECASE,
)
_BOOSTED_KINDS = {"limitations", "discussion", "conclusion", "future_work", "error_analysis", "ablation"}


def _in_boosted_section(doc: Document) -> bool:
    kind = doc.metadata.get("section_kind")
    if kind:
        return kind in _BOOSTED_KINDS
    # Chunks indexed before sectioning: a heading line inside the text.
    return any(is_heading(line) and section_kind([line]) in _BOOSTED_KINDS
               for line in doc.page_content.splitlines())


# ── Document identity and duplicates ─────────────────────────────────────────


def _source(doc: Document):
    md = doc.metadata
    return md.get("source") or md.get("file_path") or md.get("url")


def same_document(a: Document, b: Document) -> bool | None:
    """True, False, or None when the metadata cannot tell. A shared title is
    never enough: doc_id is a fingerprint of the text, so two uploads of the
    same text from different sources stay different documents."""
    ma, mb = a.metadata, b.metadata
    if ma.get("title") != mb.get("title"):
        return False
    ida, idb, sa, sb = ma.get("doc_id"), mb.get("doc_id"), _source(a), _source(b)
    if (ida and idb and ida != idb) or (sa and sb and sa != sb):
        return False
    if (ida and idb) or (sa and sb):
        return True
    return None


def same_chunk(a: Document, b: Document) -> bool:
    return (
        a.page_content == b.page_content
        and a.metadata.get("start_index") == b.metadata.get("start_index")
        and same_document(a, b) is True
    )


_TOKEN_RE = re.compile(r"\w+(?:[.,]\d+)*%?")


def _tokens(text: str) -> str:
    return " " + " ".join(t.casefold() for t in _TOKEN_RE.findall(text)) + " "


def contained_duplicate(candidate: Document, kept: Document) -> bool:
    """The candidate's words appear, in order, inside a kept chunk of the same
    document, and make up at least CONTAINED_MIN_RATIO of it. Reordered or
    reworded text ("A beats B" / "B beats A") and different numbers never
    match. The very same chunk is not a duplicate here: merge_docs joins it."""
    if same_chunk(candidate, kept) or same_document(candidate, kept) is not True:
        return False
    short, long = _tokens(candidate.page_content), _tokens(kept.page_content)
    n_short, n_long = len(short.split()), len(long.split())
    return 0 < n_short and CONTAINED_MIN_RATIO * n_long <= n_short <= n_long and short in long


# ── One search ───────────────────────────────────────────────────────────────


def filter_search(docs: list[Document], k: int, question: str = "",
                  kept: list[Document] = ()) -> tuple[list[Document], dict]:
    """At most k of `docs` (one search's candidates, best first), and the
    counts. `kept`: chunks already chosen this turn, never removed."""
    stats = {"candidates": len(docs), "invalid_score": 0, "fragments_removed": 0,
             "below_cutoff": 0, "duplicates_removed": 0}
    scored = []
    for doc in docs:
        score = valid_score(doc.metadata.get("retrieval_score"))
        if score is None:
            stats["invalid_score"] += 1
        elif is_fragment(doc.page_content):
            stats["fragments_removed"] += 1
        else:
            scored.append((doc, score))
    top = max((s for _, s in scored), default=None)
    eligible = [(d, s) for d, s in scored if s >= top - REL_MARGIN and s >= ABS_FLOOR] if scored else []
    stats["below_cutoff"] = len(scored) - len(eligible)
    boost = SECTION_BOOST if _LIMITATION_QUESTION_RE.search(question or "") else 0.0
    eligible.sort(key=lambda p: -(p[1] + (boost if boost and _in_boosted_section(p[0]) else 0.0)))
    result: list[Document] = []
    for doc, _ in eligible:
        if len(result) == k:
            break
        if any(contained_duplicate(doc, other) for other in (*kept, *result)):
            stats["duplicates_removed"] += 1
            continue
        result.append(doc)
    stats["retained"] = len(result)
    return result, stats
