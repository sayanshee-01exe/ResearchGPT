"""A rough check that an answer has the point-wise shape ANSWER_FORMAT asks
for. Test-only: used on canned answers and, under the live marker, on real
model output. Returns a list of problems; empty means it passes."""

import re

CITATION_RE = re.compile(r"\[Source:\s*([^\]\n]+?)\s*\]")
_FENCE_RE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S", re.MULTILINE)
# A Markdown heading, or a bold label alone on its line ("**Method**").
_SECTION_RE = re.compile(r"^(?:#{1,6}\s+\S.*|\*\*[^*\n]+\*\*:?\s*)$", re.MULTILINE)
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_CODE_CHARS_RE = re.compile(r"[(){}\[\]=<>;_/\\]")


def _looks_like_title(span: str) -> bool:
    """Three or more words, capitalised, and nothing that looks like code."""
    return len(span.split()) >= 3 and span[0].isupper() and not _CODE_CHARS_RE.search(span)


def format_lint(answer: str, *, trivial: bool = False, titles: tuple[str, ...] = ()) -> list[str]:
    """trivial: the question was a greeting, thanks or one-fact question, so
    plain sentences are fine. titles: known document titles, which must
    never appear in backticks."""
    text = _FENCE_RE.sub("", answer)
    problems = []

    if not trivial and not (_BULLET_RE.search(text) or _SECTION_RE.search(text)):
        problems.append("no bullets or headings")

    for span in _CODE_SPAN_RE.findall(text):
        if span in titles or _looks_like_title(span):
            problems.append(f"title in backticks: `{span}`")

    # "In a row" means within one section: the same source may close several
    # sections, but never twice inside one.
    for section in _SECTION_RE.split(text):
        tags = [t.strip() for t in CITATION_RE.findall(section)]
        for tag in sorted({t for t in tags if tags.count(t) > 1}):
            problems.append(f"[Source: {tag}] repeated within a section")

    return problems
