"""Cheap, deterministic checks on what the model says. No LLM calls.

- check_citations: every [Source: Title] must name a retrieved document;
  others are marked "(unverified)", and a note is appended. A retrieve-route
  answer with no citation at all gets a note too.
- redact: API keys, tokens and the app's own secrets, plus the memory block
  markers, never leave the server, whatever the model was talked into.
- StreamRedactor: the same for tokens as they stream, holding back at most
  STREAM_HOLDBACK_CHARS so a secret split across chunks is still caught.
"""

import html
import os
import re

# ── Citations ────────────────────────────────────────────────────────────────

CITATION_RE = re.compile(r"\[Source:\s*([^\]\n]+?)\s*\]")
UNVERIFIED = " (unverified)"
UNVERIFIED_NOTE = (
    "_Note: {n} citation(s) marked (unverified) do not match any document retrieved for "
    "this answer._"
)
UNCITED_NOTE = "_Note: this answer is not backed by a cited source from the retrieved documents._"


def _norm_title(title: str) -> str:
    # Titles reach the model escaped inside an attribute, and it may echo
    # either form; case and spacing differences are not a different paper.
    return " ".join(html.unescape(title).casefold().split())


def check_citations(answer: str, titles: list[str]) -> str:
    known = {_norm_title(t) for t in titles if t}
    unverified = 0
    cited = False

    def check(match: re.Match) -> str:
        nonlocal unverified, cited
        cited = True
        if _norm_title(match.group(1)) in known:
            return match.group(0)
        # Unescape before splitting: "&amp;" must not split a title.
        parts = [p.strip() for p in html.unescape(match.group(1)).split(";") if p.strip()]
        out = []
        for part in parts:
            if part.endswith(UNVERIFIED) or _norm_title(part) in known:
                out.append(part)
            else:
                unverified += 1
                out.append(part + UNVERIFIED)
        return f"[Source: {'; '.join(out)}]"

    checked = CITATION_RE.sub(check, answer)
    notes = []
    if unverified:
        notes.append(UNVERIFIED_NOTE.format(n=unverified))
    if titles and not cited:
        notes.append(UNCITED_NOTE)
    return "\n\n".join([checked, *notes]) if notes else checked


# ── Redaction ────────────────────────────────────────────────────────────────

REDACTED = "[redacted]"
# The app's own secrets, matched exactly. Short values are skipped: they
# would match ordinary words and are not real keys anyway.
SECRET_ENV_VARS = ("OPENAI_API_KEY", "TAVILY_API_KEY", "QDRANT_API_KEY", "JWT_SECRET")
MIN_SECRET_CHARS = 16

_SECRET_RES = [
    re.compile(r"\b(?:sk|pk|rk|tvly)-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # JWT: header.payload.signature, both JSON parts base64url of "{".
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}"),
]
_MARKER_RE = re.compile(r"</?\s*(?:user_memory|skills)\s*>", re.IGNORECASE)


def _own_secrets() -> list[str]:
    values = (os.environ.get(name, "") for name in SECRET_ENV_VARS)
    # Longest first, so a secret containing another is replaced whole.
    return sorted({v for v in values if len(v) >= MIN_SECRET_CHARS}, key=len, reverse=True)


def redact(text: str) -> str:
    if not text:
        return text
    for secret in _own_secrets():
        text = text.replace(secret, REDACTED)
    for pattern in _SECRET_RES:
        text = pattern.sub(REDACTED, text)
    return _MARKER_RE.sub(REDACTED, text)


# ── Streaming ────────────────────────────────────────────────────────────────

STREAM_HOLDBACK_CHARS = 256
_BEARER_TAIL_RE = re.compile(r"\bBearer\s*$", re.IGNORECASE)


class StreamRedactor:
    """Redact streamed text. Secrets and markers contain no whitespace, so
    text is released up to the last whitespace; the rest waits for the next
    chunk, but never more than STREAM_HOLDBACK_CHARS."""

    def __init__(self, holdback: int = STREAM_HOLDBACK_CHARS):
        self.holdback = holdback
        self.buffer = ""

    def feed(self, text: str) -> str:
        self.buffer += text
        if len(self.buffer) >= self.holdback:
            return self.flush()
        cut = max(self.buffer.rfind(" "), self.buffer.rfind("\n"), self.buffer.rfind("\t"))
        if cut < 0:
            return ""
        head = self.buffer[:cut]
        # "Bearer <token>" is the one secret with a space in it.
        bearer = _BEARER_TAIL_RE.search(head)
        if bearer:
            cut = bearer.start()
        out, self.buffer = self.buffer[:cut], self.buffer[cut:]
        return redact(out)

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return redact(out)
