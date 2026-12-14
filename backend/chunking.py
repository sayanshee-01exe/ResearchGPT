"""Ingest-time cleanup and sectioning of PDF pages (new uploads only).

The pages PyMuPDFLoader returns go through three conservative steps before
the usual 1000/200 split:
- running headers and footers are removed: a line among the first or last two
  of a page that repeats on at least half of the pages (3 pages minimum);
- table-of-contents blocks are removed: 3 or more consecutive entry lines;
- the text is split per section, so a chunk never spans two sections and a
  heading stays with its content.
Nothing else is deleted. Body text, numbers, tables, equations, dates,
bibliography and report metadata lines ("Report Date: ...") pass through
unchanged; short front matter is attached to the first section.

Chunk metadata (0-based pages, as PyMuPDF numbers them):
- page / page_end: where the chunk starts and ends;
- section: the heading path ("3 Method › 3.1 Architecture"), section_kind;
- doc_id: sha256 of the extracted text, first 16 hex characters;
- start_index: offset in the section text (in the page text when the document
  has no headings and falls back to the per-page split).
Keys of the same name from the PDF's own metadata are replaced, and the keys
retrieval stamps (retrieval_score, retrieval_origin) are removed, so a PDF
cannot preset them.
"""

import bisect
import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

logger = logging.getLogger(__name__)

EDGE_LINES = 2
MIN_RUNNING_PAGES = 3
MIN_TOC_BLOCK = 3
FRONT_MATTER_ATTACH_CHARS = 400
SECTION_MAX_CHARS = 120
SECTION_SEP = " › "
RESERVED_KEYS = ("retrieval_score", "retrieval_origin", "section", "section_kind", "doc_id", "page_end")

# ── Running headers and footers ──────────────────────────────────────────────


def _running_key(line: str) -> str:
    """Page numbers and dates differ from page to page; the rest repeats."""
    return re.sub(r"\d+", "#", " ".join(line.casefold().split()))


def _edges(lines: list[str]) -> list[int]:
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return sorted(set(filled[:EDGE_LINES] + filled[-EDGE_LINES:]))


def _remove_running_lines(pages: list[list[str | None]]) -> int:
    if len(pages) < MIN_RUNNING_PAGES:
        return 0
    edges = [_edges(lines) for lines in pages]
    counts: Counter[str] = Counter()
    for lines, positions in zip(pages, edges):
        counts.update({_running_key(lines[i]) for i in positions})
    need = max(MIN_RUNNING_PAGES, math.ceil(len(pages) / 2))
    removed = 0
    for lines, positions in zip(pages, edges):
        for i in positions:
            if counts[_running_key(lines[i])] >= need:
                lines[i] = None
                removed += 1
    return removed


# ── Table of contents ────────────────────────────────────────────────────────

_DOT_ENTRY_RE = re.compile(r"^\s*\S.*?\s*(?:(?:\.\s?){4,}|…{2,}|·{4,})\s*\d{1,4}\s*$")
_WIDE_ENTRY_RE = re.compile(r"^\s*(?P<text>\S(?:.*?\S)?)\s{3,}(?P<page>\d{1,4})\s*$")
_ENTRY_START_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?\s+)?[A-Za-z]")
_SECTION_NUMBER_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?")
_CONTENTS_RE = re.compile(r"^\s*(?:table\s+of\s+)?contents\s*$", re.IGNORECASE)


def _toc_entry(line: str, n_pages: int) -> tuple[str, int | None] | None:
    """("dots", None) or ("wide", page) for a TOC-looking line, else None.
    Wide spacing alone is weak evidence: the line must start with a section
    number or a word, hold no other number, and point at a page that exists,
    so a numeric results table never matches."""
    if _DOT_ENTRY_RE.match(line):
        return "dots", None
    m = _WIDE_ENTRY_RE.match(line)
    if not m or not _ENTRY_START_RE.match(m["text"]):
        return None
    if _NUMBER_RE.search(_SECTION_NUMBER_RE.sub("", m["text"])):
        return None
    page = int(m["page"])
    return ("wide", page) if 1 <= page <= n_pages else None


def _remove_toc(lines: list[str | None], n_pages: int) -> int:
    """Blank lines may separate entries; any other line ends a block."""
    removed = 0
    block: list[tuple[int, str, int | None]] = []

    def close() -> None:
        nonlocal removed
        pages = [p for _, kind, p in block if kind == "wide"]
        if len(block) >= MIN_TOC_BLOCK and pages == sorted(pages):
            first = block[0][0]
            heading = next((i for i in range(first - 1, -1, -1) if lines[i] and lines[i].strip()), None)
            if heading is not None and _CONTENTS_RE.match(lines[heading]):
                lines[heading] = None
                removed += 1
            for i, _, _ in block:
                lines[i] = None
            removed += len(block)
        block.clear()

    for i, line in enumerate(lines):
        if line is None or not line.strip():
            continue
        entry = _toc_entry(line, n_pages)
        if entry:
            block.append((i, *entry))
        else:
            close()
    close()
    return removed


# ── Headings ─────────────────────────────────────────────────────────────────

SECTION_NAMES = {
    "abstract", "executive summary", "summary", "introduction", "background", "related work",
    "method", "methods", "methodology", "approach", "experiments", "experimental setup",
    "results", "experimental results", "evaluation", "discussion", "limitations", "limitation",
    "error analysis", "ablation", "ablations", "ablation study", "ablation studies",
    "conclusion", "conclusions", "future work", "conclusion and future work",
    "conclusions and future work", "limitations and future work", "discussion and limitations",
    "references", "bibliography", "appendix", "acknowledgements", "acknowledgments",
}

# 3 / 3.1 / 3.1.2 (optionally with a final dot), IV., A.1, A.
_NUMBERED_RE = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-Z](?:\.\d{1,2}){1,3}\.?|[A-Z]\.)\s+(?P<text>\S.*)$")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
_MATH_RE = re.compile(r"[=<>+∑∫∈≤≥^_{}\\$|]")
MAX_HEADING_WORDS = 12
MAX_HEADING_CHARS = 100


def _alpha_words(text: str) -> list[str]:
    return [w for w in text.split() if _ALPHA_WORD_RE.fullmatch(w)]


def is_heading(line: str) -> bool:
    """Conservative: an exact known section name (numbered or not, any case),
    a numbered title, or an all-caps title. Never a numeric table row, an
    equation, a list item, an algorithm step or a bibliography entry."""
    s = line.strip()
    if not s or len(s) > MAX_HEADING_CHARS or len(s.split()) > MAX_HEADING_WORDS:
        return False
    if s.casefold() in SECTION_NAMES:
        return True
    if s[-1] in ".,;:" or s.count(",") >= 2 or _MATH_RE.search(s):
        return False
    m = _NUMBERED_RE.match(s)
    if m:
        num, text = m["num"], m["text"]
        if text.casefold() in SECTION_NAMES:
            return True
        # A title starts with a capitalised word and holds at least two words
        # and no number: "1 Baseline 0.81 0.79" is a table row, "4 end for" an
        # algorithm step.
        if not text[0].isupper() or len(_alpha_words(text)) < 2 or _NUMBER_RE.search(text):
            return False
        if num.endswith(".") and "." not in num[:-1]:
            # "1." / "A." / "IV." also start list items: Title Case only.
            return all(w[0].isupper() for w in _alpha_words(text) if len(w) >= 4)
        return True
    words = _alpha_words(s)
    return s.isupper() and len(words) >= 2 and len(words) == len(s.split())


_KINDS = (
    ("limitations", r"limitation|weakness"),
    ("error_analysis", r"error analysis|failure"),
    ("ablation", r"ablation"),
    ("conclusion", r"conclusion"),
    ("future_work", r"future (?:work|direction)"),
    ("discussion", r"discussion"),
    ("results", r"result|experiment|evaluation|benchmark"),
    ("method", r"method|approach|architecture|framework"),
    ("introduction", r"introduction"),
    ("abstract", r"abstract|executive summary"),
    ("references", r"reference|bibliograph"),
    ("appendix", r"appendix"),
)


def section_kind(headings: list[str]) -> str:
    """The canonical kind of the most specific heading that has one."""
    for heading in reversed(headings):
        text = _NUMBERED_RE.sub(r"\g<text>", heading.strip()).casefold()
        for kind, pattern in _KINDS:
            if re.search(pattern, text):
                return kind
    return "other"


# ── Sections and chunks ──────────────────────────────────────────────────────


@dataclass
class _Section:
    headings: list[str]
    lines: list[tuple[int, str]] = field(default_factory=list)  # (page, text)
    has_body: bool = False


@dataclass
class ChunkStats:
    chunks: int = 0
    headings: int = 0
    running_lines_removed: int = 0
    toc_lines_removed: int = 0


def _sections(lines: list[tuple[int, str]]) -> tuple[list[_Section], int]:
    front = _Section([])
    sections = [front]
    headings = 0
    for page, text in lines:
        current = sections[-1]
        if is_heading(text):
            headings += 1
            if current.headings and not current.has_body:
                # "3 Method" straight before "3.1 Architecture": one section.
                current.headings.append(text.strip())
                current.lines.append((page, text))
                continue
            sections.append(_Section([text.strip()], [(page, text)]))
        else:
            current.lines.append((page, text))
            current.has_body = current.has_body or bool(text.strip())
    if headings and len(sections) > 1:
        # Short front matter (title, authors, "Report Date: ...") opens the
        # first section instead of becoming a chunk of its own.
        size = len("\n".join(t for _, t in front.lines).strip())
        if size <= FRONT_MATTER_ATTACH_CHARS:
            sections[1].lines[:0] = front.lines
            sections.pop(0)
        # A heading with nothing after it ends the previous section.
        if len(sections) > 1 and not sections[-1].has_body:
            sections[-2].lines += sections.pop().lines
    return [s for s in sections if any(t.strip() for _, t in s.lines)], headings


def _base_metadata(page_doc: Document) -> dict:
    return {k: v for k, v in (page_doc.metadata or {}).items() if k not in RESERVED_KEYS}


def split_pdf_pages(pages: list[Document], splitter: TextSplitter) -> tuple[list[Document], ChunkStats]:
    """Clean, section and split PyMuPDF page documents. The splitter must
    have add_start_index=True."""
    stats = ChunkStats()
    if not pages:
        return [], stats
    doc_id = hashlib.sha256("\n".join(p.page_content for p in pages).encode()).hexdigest()[:16]
    page_lines: list[list[str | None]] = [p.page_content.splitlines() for p in pages]
    stats.running_lines_removed = _remove_running_lines(page_lines)
    stats.toc_lines_removed = sum(_remove_toc(lines, len(pages)) for lines in page_lines)

    lines = [(i, text) for i, page in enumerate(page_lines) for text in page if text is not None]
    sections, stats.headings = _sections(lines)

    def page_no(i: int) -> int:
        return pages[i].metadata.get("page", i)

    chunks: list[Document] = []
    if not stats.headings:
        # No structure found: the per-page split, as before, on cleaned pages.
        cleaned = []
        for page_doc, kept in zip(pages, page_lines):
            text = page_doc.page_content if None not in kept else "\n".join(t for t in kept if t is not None)
            cleaned.append(Document(page_content=text, metadata=_base_metadata(page_doc)))
        chunks = splitter.split_documents(cleaned)
        for chunk in chunks:
            chunk.metadata.update(doc_id=doc_id, page_end=chunk.metadata.get("page"))
    else:
        for section in sections:
            text = "\n".join(t for _, t in section.lines)
            starts, offset = [], 0
            for _, t in section.lines:
                starts.append(offset)
                offset += len(t) + 1

            def page_at(pos: int, section=section, starts=starts) -> int:
                return section.lines[max(0, bisect.bisect_right(starts, pos) - 1)][0]

            name = SECTION_SEP.join(section.headings)[:SECTION_MAX_CHARS]
            for piece in splitter.create_documents([text]):
                start = piece.metadata["start_index"]
                first = page_at(start)
                piece.metadata = {
                    **_base_metadata(pages[first]),
                    "page": page_no(first),
                    "page_end": page_no(page_at(start + max(len(piece.page_content) - 1, 0))),
                    "start_index": start,
                    "doc_id": doc_id,
                    **({"section": name, "section_kind": section_kind(section.headings)} if name else {}),
                }
                chunks.append(piece)
    stats.chunks = len(chunks)
    logger.info(
        "chunking: %d chunks, %d headings, %d header/footer lines removed, %d TOC lines removed",
        stats.chunks, stats.headings, stats.running_lines_removed, stats.toc_lines_removed,
    )
    return chunks, stats
