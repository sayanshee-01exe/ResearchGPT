"""Web page titles with the site decoration taken off, so the model sees and
cites the paper's own title ("X | Journal of Y" -> "X").

clean_web_title only ever selects a part of the title it is given: the
result is always a substring of the input, never text from elsewhere.
"""

import re

# Parts that are never the title itself.
_JUNK = {
    "free full text", "full text", "pdf", "html", "abstract", "cmc", "arxiv",
    "researchgate", "sciencedirect", "semantic scholar", "google scholar", "openreview",
}
# Words that mark a part as a site, publisher or venue name.
_SITE_WORDS = re.compile(
    r"\b(?:journal|proceedings|press|publishing|publications?|magazine|blog|news|"
    r"arxiv|ieee|xplore|acm|springer(?:link)?|elsevier|sciencedirect|wiley|mdpi|"
    r"frontiers|plos|nature|researchgate|wikipedia|medium|substack|github|youtube|"
    r"reddit|openreview|hugging\s?face|scholar|library|digital library)\b",
    re.IGNORECASE,
)
_DOMAIN = re.compile(r"\b[\w-]+\.(?:com|org|net|io|ai|edu|gov|co|dev|info)\b", re.IGNORECASE)
_PIPE = re.compile(r"\s+[|｜]\s+")
# A spaced dash: " - ", " – " or " — ".
_DASH = re.compile(r"\s+[-–—]\s+")
MAX_SITE_WORDS = 6


def _key(part: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", part.casefold()).split())


def _is_junk(part: str) -> bool:
    return _key(part) in _JUNK


def _looks_like_site(part: str) -> bool:
    if len(part.split()) > MAX_SITE_WORDS:
        # Long venue names still count when they say what they are.
        return bool(re.match(r"\s*(?:the\s+)?(?:journal|proceedings)\b", part, re.IGNORECASE))
    return bool(_DOMAIN.search(part) or _SITE_WORDS.search(part))


def _split_site_dash(part: str) -> str:
    """Drop a trailing " - Site Name"; any other dash is part of the title."""
    pieces = _DASH.split(part)
    if len(pieces) > 1 and _looks_like_site(pieces[-1]):
        return part[: part.rfind(pieces[-1])].rstrip(" -–—")
    return part


def clean_web_title(title: str | None) -> str:
    """The longest part of title that is not site decoration, or the title
    itself (whitespace collapsed) when nothing better is left."""
    original = " ".join((title or "").split())
    parts = [_split_site_dash(p.strip()) for p in _PIPE.split(original) if p.strip()]
    parts = [p for p in parts if p and not _is_junk(p)]
    candidates = [p for p in parts if not _looks_like_site(p)] or parts
    return max(candidates, key=len) if candidates else original
