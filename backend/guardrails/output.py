"""Cheap, deterministic checks on what the model says. No LLM calls.

- check_citations: every [Source: Title] must name a retrieved document;
  others are marked "(unverified)", and a note is appended. A retrieve-route
  answer with no citation at all gets a note too.
- redact: the app's own secrets, the key and token formats in _RULES and the
  memory block markers are replaced before text leaves the server. It knows
  only those: it is not a general data-loss filter.
- StreamRedactor: the same for text that arrives in pieces, cut anywhere.
"""

import html
import os
import re
import traceback
from pathlib import Path
from string import ascii_letters, ascii_uppercase, digits
from typing import NamedTuple

from backend.guardrails.titles import clean_web_title

# ── Citations ────────────────────────────────────────────────────────────────

# A title may hold a "[redacted]" of its own.
CITATION_RE = re.compile(r"\[Source:\s*((?:\[redacted\]|[^\]\n])+?)\s*\]")
UNVERIFIED = " (unverified)"
UNVERIFIED_NOTE = (
    "_Note: {n} citation(s) marked (unverified) do not match any document retrieved for "
    "this answer._"
)
UNCITED_NOTE = "_Note: this answer is not backed by a cited source from the retrieved documents._"


# A cited title may be a prefix of a retrieved one only when it is at least
# this long and fits exactly one retrieved title.
MIN_PREFIX_CHARS = 25
_DASHES = re.compile(r"[\u2010-\u2015\u2212-]")


def _norm_title(title: str) -> str:
    """Case, spacing, dash style and punctuation (including a trailing "...")
    do not make a different paper. Titles reach the model escaped inside an
    attribute, and it may echo either form."""
    text = _DASHES.sub(" ", html.unescape(title).casefold())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


class _KnownTitles:
    """The retrieved titles, each in its raw and site-stripped form."""

    def __init__(self, titles: list[str]):
        forms: dict[str, set[str]] = {}
        for title in titles:
            if title:
                forms.setdefault(_norm_title(title), set()).add(_norm_title(clean_web_title(title)))
        # One entry per distinct paper: many chunks of one paper are one title.
        self.forms = [({raw} | cleaned) - {""} for raw, cleaned in forms.items()]
        self.exact = set().union(*self.forms) if self.forms else set()

    def verify(self, cited: str) -> bool:
        name = _norm_title(cited)
        if not name:
            return False
        if name in self.exact:
            return True
        if len(name) < MIN_PREFIX_CHARS:
            return False
        # Whole words only, and never ambiguous.
        hits = sum(1 for forms in self.forms if any(f.startswith(name + " ") for f in forms))
        return hits == 1


def check_citations(answer: str, titles: list[str]) -> str:
    known = _KnownTitles(titles)
    unverified = 0
    cited = False

    def check(match: re.Match) -> str:
        nonlocal unverified, cited
        cited = True
        if known.verify(match.group(1)):
            return match.group(0)
        # Unescape before splitting: "&amp;" must not split a title.
        parts = [p.strip() for p in html.unescape(match.group(1)).split(";") if p.strip()]
        out = []
        for part in parts:
            if part.endswith(UNVERIFIED) or known.verify(part):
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
# Text that ends inside one of them (an answer cut off there) is redacted from
# this many characters on; a shorter piece stays visible.
MIN_PARTIAL_CHARS = 8
# "eyJ" and this many more characters without a dot counts as a token: a real
# JWT header is shorter, and waiting longer would hold text without limit.
JWT_HEADER_MAX = 1024


class _Rule(NamedTuple):
    start: re.Pattern  # the shortest text that certainly is this secret
    tail: re.Pattern  # what then still belongs to it, however long
    pending: re.Pattern  # the end of a text that may still become `start`
    # Not after one of these characters ("task-oriented-dialogue-systems", a
    # protein sequence with AKIA in it), unless it belongs to another secret.
    not_after: str = ""


_B = r"[A-Za-z0-9_\-]"


def _begin(literal: str, rest: str) -> str:
    """Regex: any beginning of literal, or all of it and then `rest`."""
    out = f"(?:{rest})?"
    for ch in reversed(literal[1:]):
        out = f"(?:{re.escape(ch)}{out})?"
    return re.escape(literal[0]) + out


def _rule(start: str, tail: str, pending: list[str], not_after: str = "") -> _Rule:
    return _Rule(re.compile(start), re.compile(tail), re.compile(rf"(?:{'|'.join(pending)})\Z"), not_after)


_RULES = {
    "github": _rule(r"gh[pousr]_[A-Za-z0-9]{20}", r"[A-Za-z0-9]*",
                    [r"g(?:h(?:[pousr](?:_[A-Za-z0-9]{0,19})?)?)?"]),
    "aws": _rule(r"AKIA[0-9A-Z]{16}", r"[0-9A-Z]*", [_begin("AKIA", r"[0-9A-Z]{1,15}")],
                 not_after=ascii_uppercase + digits),
    "tavily": _rule(rf"tvly-{_B}{{16}}", rf"{_B}*", [_begin("tvly-", rf"{_B}{{1,15}}")]),
    # header.payload[.signature], both JSON parts base64url of "{".
    "jwt": _rule(rf"eyJ(?:{_B}{{8,{JWT_HEADER_MAX}}}\.eyJ{_B}{{8}}|{_B}{{{JWT_HEADER_MAX + 1}}})", r"[A-Za-z0-9._\-]*",
                 [_begin("eyJ", rf"{_B}{{1,{JWT_HEADER_MAX}}}(?:\.(?:e(?:y(?:J{_B}{{0,7}})?)?)?)?")]),
    "marker": _rule(r"(?i:</?\s*(?:user_memory|skills)\s*>)", r"",
                    [rf"(?i:</?\s*(?:{_begin('user_memory', chr(92) + 's+')}|{_begin('skills', chr(92) + 's+')})?)"]),
    # Last: whether these may follow a letter depends on the secrets above.
    "key": _rule(rf"(?:sk|pk|rk)-{_B}{{16}}", rf"{_B}*",
                 [_begin(f"{p}-", rf"{_B}{{1,15}}") for p in ("sk", "pk", "rk")], not_after=ascii_letters),
    "bearer": _rule(r"Bearer\s+[A-Za-z0-9._\-]{16}", r"[A-Za-z0-9._\-]*",
                    [_begin("Bearer", r"\s+[A-Za-z0-9._\-]{0,15}")], not_after=ascii_letters),
}
# One secret can begin in the last characters of another of its kind ("ghp_",
# "Bearer" and a space): the search resumes this far before its end.
_OVERLAP = len("Bearer")


def _own_secrets() -> list[str]:
    values = {v for name in SECRET_ENV_VARS for raw in [os.environ.get(name, "")] for v in (raw, raw.strip())}
    # Only spaces is no secret, and would match inside any long run of them.
    return sorted(v for v in values if v.strip() and len(v) >= MIN_SECRET_CHARS)


class StreamRedactor:
    """Redacts one answer that arrives in pieces: feed() each piece, then
    finish() once, or abort() if the answer failed or was cancelled. One per
    response, never shared.

    Matches are found on the original text and joined before anything is
    replaced, so overlapping secrets become one marker and no replacement
    leaves a piece of another secret behind. Text that may still turn out to
    be a secret is held back. Once a secret is certain its marker is sent, and
    the rest of it is dropped as it arrives.

    Kept between calls, however long the answer: one context character and at
    most max(1038, 2 * (L + S) + 11) characters, where L is the longest own
    secret and S = max(64, L); how many secrets there are does not matter. The
    held text begins where an own secret (L - 1) or a format still may, and
    the longest unfinished format is a JWT ("eyJ", 1024, ".eyJ", 7) or, with
    long own secrets, a marker: "</", spaces, "user_memory", spaces. Of each
    run of spaces at most L - 1 can belong to an own secret already replaced;
    the rest is cut to S."""

    def __init__(self):
        self._secrets = _own_secrets()
        # A long run of spaces after "Bearer" or in a marker is held shortened;
        # it stays at least as long as any own secret, so it cannot hide one.
        self._spaces = re.compile(rf"(\s{{{max([64, *map(len, self._secrets)])}}})\s+")
        self._clear()
        self._closed = False

    def _clear(self) -> None:
        self._held = " "  # [0] is the last character already dealt with: context only
        self._covered = 0  # how many of the held ones belong to a secret already replaced
        self._tails: set[str] = set()  # rules whose secret ran to the end of the text so far

    def feed(self, text: str) -> str:
        """The text that is safe to send now."""
        return self._advance(text) if text and not self._closed else ""

    def finish(self) -> str:
        """The answer is complete: the rest of it. Later calls return ""."""
        out = "" if self._closed else self._advance("", final=True)
        self.abort()
        return out

    def abort(self) -> None:
        """Drop what is held, unsent: nobody will ever know what it was."""
        self._closed = True
        self._clear()

    def _own(self, buf: str) -> list[tuple[int, int, str]]:
        """Every place one of the app's own secrets stands, overlaps included."""
        spans = []
        for secret in self._secrets:
            at = buf.find(secret, 1)
            while at != -1:
                spans.append((at, at + len(secret), ""))
                at = buf.find(secret, at + 1)
        return spans

    def _own_begun(self, buf: str) -> int:
        """Where the end of buf may be the beginning of an own secret."""
        first = len(buf)
        for secret in self._secrets:
            at = buf.find(secret[0], max(1, len(buf) - len(secret) + 1))
            while at != -1 and not secret.startswith(buf[at:]):
                at = buf.find(secret[0], at + 1)
            if at != -1:
                first = min(first, at)
        return first

    def _advance(self, text: str, final: bool = False) -> str:
        seen, buf = len(self._held), self._held + text
        end = len(buf)
        spans, hold = self._own(buf), self._own_begun(buf)
        if final:
            if end - hold >= MIN_PARTIAL_CHARS:
                spans.append((hold, end, ""))
            hold = end
        # The secret that was open when the last piece ended goes on.
        done, resume, tails = 1 + self._covered, {}, set()
        for name in self._tails:
            stop = _RULES[name].tail.match(buf, seen).end()
            done, resume[name] = max(done, stop), max(1, stop - _OVERLAP)
            if stop == end:
                tails.add(name)
        secret_before = bytearray(end + 1)  # [i]: the character before i is part of a secret
        for start, stop, _ in [(0, done, ""), *spans] if done > 1 else spans:
            secret_before[start + 1:stop + 1] = b"\1" * (stop - start)

        def allowed(rule: _Rule, at: int) -> bool:
            return buf[at - 1] not in rule.not_after or bool(secret_before[at])

        for name, rule in _RULES.items():
            at = resume.get(name, 1)
            while found := rule.start.search(buf, at):
                start = found.start()
                at = start + 1
                if allowed(rule, start):
                    stop = rule.tail.match(buf, found.end()).end()
                    spans.append((start, stop, name))
                    secret_before[start + 1:stop + 1] = b"\1" * (stop - start)
                    at = max(at, stop - _OVERLAP)
            while not final and (found := rule.pending.search(buf, at)):
                at = found.start() + 1
                if allowed(rule, found.start()):
                    hold = min(hold, found.start())
                    break

        out = []
        for start, stop, name in sorted(spans):
            if start >= done:
                if start >= hold:
                    break  # found again, whole, once the text before it is settled
                out += [buf[done:start], REDACTED]
            done = max(done, stop)
            if name and stop == end:
                tails.add(name)
        if done < hold:
            out.append(buf[done:hold])
        if hold > 1:
            context = buf[hold - 1] if done < hold else "]"
        else:
            context = buf[0]
        self._covered = max(0, done - hold)
        rest = hold + self._covered
        self._held = context + buf[hold:rest] + self._spaces.sub(r"\1", buf[rest:])
        self._tails = tails
        return "".join(out)


def redact(text: str) -> str:
    return StreamRedactor()._advance(text, final=True) if text else text


def describe_error(error: BaseException, limit: int = 600) -> str:
    """An exception for a log line: its type and text, redacted and bounded.
    Exception text only, never conversation text; 600 characters fit an
    OpenAI error body whole (message, param, code). Not for a chat turn or a
    model call, whose errors can quote the conversation: describe_failure."""
    return redact(f"{type(error).__name__}: {error}")[:limit]


# The API error codes worth telling apart, e.g. a retired model from an outage.
# Any other is the provider's own text and is not logged.
_KNOWN_CODES = frozenset((
    "model_not_found", "invalid_api_key", "insufficient_quota", "rate_limit_exceeded",
    "context_length_exceeded", "unsupported_parameter", "content_filter", "server_error",
))


def describe_failure(error: BaseException) -> str:
    """What failed, by category. Never the exception's text: it can hold keys,
    paths, connection strings or a user's data, and redact() knows only some."""
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    code = getattr(error, "code", None)
    frames = traceback.extract_tb(error.__traceback__)
    where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
    details = [f"status {status}"] if isinstance(status, int) and 100 <= status <= 599 else []
    if isinstance(code, str) and code in _KNOWN_CODES:
        details.append(f"code {code}")
    return f"{type(error).__name__} at {where}" + (f" ({', '.join(details)})" if details else "")
