"""Streamed redaction. Every expected text below is written by hand; the merged
patterns are kept as a frozen copy, so nothing they caught may survive. All
secrets are made up."""

import random
import re
import string
import time

import pytest

from backend.guardrails import output
from backend.guardrails.output import StreamRedactor, describe_failure, redact

R = "[redacted]"
B = "aB3_-xY9"  # 8 token characters
JWT = f"eyJ{B * 3}.eyJ{B * 5}.{B * 4}"

# Configured secrets: spaces and punctuation, Unicode, token separators, one
# that begins like another, two that overlap, one that is also a known format.
PHRASE = "correct horse; battery-staple 42!"
UNICODE = "clé secrète – ñandú 密钥 №7"
PIPED = "qd|Zz9.Zz9/Zz9+Zz9=Zz9"
LONGER = PIPED + ":extended"
LEFT, RIGHT = "AAAA1111-overlap-zone", "overlap-zone-BBBB2222"
KEYLIKE = f"sk-{B * 2}~{B}"
ENDS_IN_LETTER = "0123456789 abcdefgh"

SETS = {
    "phrase": (PHRASE, UNICODE),
    "prefix": (PIPED, LONGER),
    "overlap": (LEFT, RIGHT),
    "keylike": (KEYLIKE, PHRASE),
    "glued": (ENDS_IN_LETTER,),
}
CASES = [  # (configured secrets, text, expected)
    # Known formats: exact, glued to text, adjacent.
    ("phrase", "key sk-FAKEfake0123FAKE_x-9 end", f"key {R} end"),
    ("phrase", f"pk-{B * 4}, rk-{B * 3}.", f"{R}, {R}."),
    ("phrase", f"tvly-dev-{B * 2}!", f"{R}!"),
    ("phrase", f"KEY_sk-{B * 3} z", f"KEY_{R} z"),
    ("phrase", f"xtvly-{B * 3} z", f"x{R} z"),
    ("phrase", f"ghp_{'Ab1' * 8}_x", f"{R}_x"),
    ("phrase", f"idAKIA{'AB12' * 4}xyz", f"id{R}xyz"),
    ("phrase", f"a{JWT} ok", f"a{R} ok"),
    ("phrase", f"Bearer \n\t {B * 3} x", f"{R} x"),
    ("phrase", f"Bearer {JWT} x", f"{R} x"),
    ("phrase", f"ghp_{'Ab1' * 8}ghs_{'Cd2' * 8} z", f"{R} z"),
    ("phrase", f"Bearer {B * 2}Bearer {B * 2} z", f"{R} z"),
    ("phrase", f"{JWT}{JWT} z", f"{R} z"),
    ("phrase", f"AKIA{'AB12' * 4}sk-{B * 2} z", f"{R}{R} z"),
    ("phrase", "a < user_memory > b </\n SKILLS\t> c", f"a {R} b {R} c"),
    ("phrase", f"<skills>sk-{B * 2}</skills>", R * 3),
    ("overlap", f"{RIGHT}AKIA{'AB12' * 4} z", f"{R}{R} z"),  # after another secret's digit it does count
    # Configured secrets.
    ("phrase", f"it is {PHRASE} ok", f"it is {R} ok"),
    ("phrase", f"x{PHRASE}y{UNICODE}z", f"x{R}y{R}z"),
    ("phrase", PHRASE + PHRASE + UNICODE, R * 3),
    ("prefix", f"{LONGER} z", f"{R} z"),
    ("prefix", f"{PIPED}:ext z", f"{R}:ext z"),
    ("prefix", PIPED + LONGER, R * 2),
    ("overlap", "a AAAA1111-overlap-zone-BBBB2222 b", f"a {R} b"),  # both at once: nothing of either is left
    ("overlap", f"a {LEFT}-CC b", f"a {R}-CC b"),
    ("overlap", f"a {RIGHT} b", f"a {R} b"),
    # A configured secret and a known format in one stretch of text.
    ("keylike", f"k {KEYLIKE} z", f"k {R} z"),
    ("keylike", f"k {KEYLIKE[:-9]}{B * 3} z", f"k {R} z"),
    ("keylike", f"Bearer {KEYLIKE}. z", f"{R}. z"),
    ("glued", f"{ENDS_IN_LETTER}sk-{B * 2} z", f"{R}{R} z"),
    # Not secrets: unchanged.
    *[("phrase", text, text) for text in (
        "task-oriented-dialogue-systems, risk-adjusted-return-models, disk-based-nearest-neighbour",
        "Use scikit-learn or sk-learn; a < b, x </ y> <skill> <user_memories>",
        "MKTAYIAKQRAKIAGGLSWVERTYPLKDEFGH is a protein", "Bearer of news; ghost, AKI, eyJ, tvly; ada@uni.edu",
        "sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "ghp_" + "Ab1" * 6, "correct horse; battery is not it", "[redacted] and [redacted]", "é ü 密 – №",
    )],
    # The end of the text inside a configured secret: 8 characters or more.
    ("phrase", f"it is {PHRASE[:20]}", f"it is {R}"),
    ("phrase", f"it is {PHRASE[:8]}", f"it is {R}"),
    ("phrase", f"it is {PHRASE[:7]}", f"it is {PHRASE[:7]}"),
    ("overlap", LEFT + "-BBB", R),  # the first secret whole, the second cut off
]


@pytest.fixture
def configured(monkeypatch):
    def use(*secrets):
        for name in output.SECRET_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        for name, value in zip(output.SECRET_ENV_VARS, secrets):
            monkeypatch.setenv(name, value)
    return use


def stream(pieces) -> str:
    redactor = StreamRedactor()
    return "".join([redactor.feed(p) for p in pieces]) + redactor.finish()


def held(redactor) -> int:
    return len(redactor._held) - 1


@pytest.mark.parametrize("secrets, text, expected", CASES, ids=range(len(CASES)))
def test_every_split_gives_the_text_written_by_hand(configured, secrets, text, expected):
    configured(*SETS[secrets])
    assert redact(text) == expected
    assert redact(expected) == expected  # again changes nothing
    assert stream(text) == expected  # one character at a time
    for i in range(len(text) + 1):
        assert stream([text[:i], "", text[i:]]) == expected, i


# The merged version of redact() (S1b-1), frozen. Do not update it.
MERGED = [re.compile(p) for p in (
    r"\b(?:sk|pk|rk|tvly)-[A-Za-z0-9_\-]{16,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", r"\bAKIA[0-9A-Z]{16}\b",
    r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}", r"\bBearer\s+[A-Za-z0-9._\-]{16,}",
    r"(?i)</?\s*(?:user_memory|skills)\s*>")]


def merged(text: str, secrets) -> str:
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, R)
    for pattern in MERGED:
        text = pattern.sub(R, text)
    return text


@pytest.mark.parametrize("name", SETS)
def test_random_text_and_boundaries_never_leave_what_the_merged_version_caught(configured, name):
    configured(*SETS[name])
    rnd = random.Random(name)
    parts = ["sk-", "tvly-", "ghp_", "AKIA", "eyJ", ".eyJ", ".", "Bearer", "Bearer ", " ", "\n", "<", "</", ">",
             "user_memory", "SKILLS", "_", "-", B, B * 2, B * 3, "Ab12" * 5, "AB12" * 4, "word ", "a, b. ", R, "g", "s"]
    for secret in SETS[name]:
        cut = rnd.randint(1, len(secret) - 1)
        parts += [secret, secret[:cut], secret[cut:]]
    for _ in range(4000):
        text = "".join(rnd.choice(parts) for _ in range(rnd.randint(1, 14)))
        pieces, i = [], 0
        while i < len(text):
            size = rnd.choice((1, 1, 2, 3, 7, 20, 60))
            pieces.append(text[i:i + size])
            i += size
        out = stream(pieces)
        assert merged(out, SETS[name]) == out, (text, out)
        assert out == redact(text), (text, pieces)  # what is shown while streaming is what is stored


@pytest.mark.parametrize("name, text, expected", [
    ("unbroken harmless text", "a" * 200_000, "a" * 200_000),
    ("a very long key", "x sk-" + "a" * 200_000 + " y", f"x {R} y"),
    ("a very long token payload", f"x eyJ{B * 4}.eyJ" + "a" * 200_000 + f".{B} y", f"x {R} y"),
    ("a very long token header", "x eyJ" + "a" * 200_000 + f".eyJ{B * 2}.{B * 2} y", f"x {R} y"),
    ("spaces after Bearer", "x Bearer" + " " * 200_000 + B * 3 + " y", f"x {R} y"),
    ("spaces in a marker", "x <" + " \n" * 50_000 + "user_memory" + " " * 100_000 + "> y", f"x {R} y"),
    ("beginnings of an own secret, over and over", PHRASE[:-1] * 5000,
     PHRASE[:-1] * 4999 + R),
    ("beginnings of tokens, over and over", ("eyJ" * 300 + " ") * 200, ("eyJ" * 300 + " ") * 200),
    ("letters glued to key prefixes", "task-" * 40_000, "task-" * 40_000),
], ids=lambda value: value if len(value) < 60 else "")
def test_what_is_held_stays_bounded_and_the_work_linear(configured, name, text, expected):
    configured(PHRASE, UNICODE)
    limit = output.JWT_HEADER_MAX + 16
    for size in (7, 4096):
        redactor, out, begun = StreamRedactor(), [], time.process_time()
        for i in range(0, len(text), size):
            out.append(redactor.feed(text[i:i + size]))
            assert held(redactor) <= limit, name
        out.append(redactor.finish())
        assert time.process_time() - begun < 20  # seconds, for 200,000 characters: quadratic would take hours
        assert "".join(out) == expected


def test_a_long_configured_secret_is_held_no_longer_than_itself(configured):
    secret = "".join(chr(0x4E00 + i) for i in range(3000))
    configured(secret)
    redactor, most = StreamRedactor(), 0
    for ch in ("ab" + secret[:-1]) * 2:
        redactor.feed(ch)
        most = max(most, held(redactor))
    assert most == len(secret) - 1
    assert stream(f"a{secret}b") == f"a{R}b"


@pytest.mark.parametrize("secrets", [
    (PHRASE,), ("x" * 256,), ("y" * 700, PHRASE), (PHRASE, UNICODE, PIPED, LONGER),
    ("abcdefghijklmnop< ", " " * 17),  # a value of spaces only is no secret; it once let the held text grow for ever
    ("abcdefghijklmnop<" + " " * 90, " " * 90 + "user_memory" + " " * 90),
], ids=range(6))
def test_what_is_held_never_passes_the_derived_bound_however_long_the_answer(configured, secrets):
    configured(*secrets)
    longest = max(map(len, secrets))
    bound = max(1038, 2 * (longest + max(64, longest)) + 11)
    rnd = random.Random(str(secrets))
    units = ["eyJ", "eyJ" + "a" * 1024 + ".eyJaaaaaaa", "<", "</", " " * 40, "\n", "user_memory", "Bearer", "sk-", "a" * 30, "."]
    units += [s[:rnd.randint(1, len(s))] for s in secrets for _ in range(4)] + list(secrets)
    most = {}
    for repeats in (20, 200):  # ten times the text, the same bound
        for _ in range(30):
            few = rnd.sample(units, 3)
            for text in ("".join(rnd.choices(units, k=repeats)), "".join(few) * repeats, few[0] + few[1] * repeats,
                         secrets[0] + " " * 25 * repeats):
                redactor, i = StreamRedactor(), 0
                while i < len(text):
                    size = rnd.choice((1, 30, 500, 4000))
                    redactor.feed(text[i:i + size])
                    i += size
                    most[repeats] = max(most.get(repeats, 0), held(redactor))
    assert most[20] <= bound and most[200] <= bound, (most, bound)


def test_everything_the_merged_version_caught_is_caught_next_to_any_character(configured):
    """Boundaries were changed on purpose (AWS keys no longer match inside a
    run of capitals): no text it did redact may get through."""
    configured(PHRASE)
    around = string.printable + "é密–"
    caught = 0
    for secret in (f"sk-{B * 2}", f"rk-{B * 9}", f"tvly-{B * 2}", "ghp_" + "Ab1" * 7, "AKIA" + "AB12" * 4, JWT,
                   f"Bearer \t\n  {B * 2}", "< user_memory\n>", "</ SKILLS >", PHRASE):
        for left in ["", *around]:
            for right in ["", *around]:
                text = f"{left}{secret}{right}"
                if merged(text, (PHRASE,)) != text:
                    caught += 1
                    assert secret not in redact(text) and secret[4:16] not in redact(text), text
    assert caught > 50_000


def test_own_secrets_count_from_sixteen_characters_as_before(configured):
    configured("pass phrase #15", "pass phrase # 16")
    assert redact("pass phrase #15, pass phrase # 16.") == f"pass phrase #15, {R}."


def test_a_secret_made_of_spaces_and_words_survives_the_shortening_of_spaces(configured):
    secret = "Bearer" + " " * 300 + "x"
    configured(secret)
    for text in (f"a {secret} b", f"a <{' ' * 500}{secret} b"):
        assert secret not in stream(text) and stream(text).endswith(f"{R} b")


def test_a_piece_of_a_secret_inside_the_answer_is_not_recognised(configured):
    """The documented limit: only a whole own secret, or one cut off by the end."""
    configured(PHRASE)
    assert stream(f"it is {PHRASE[:-1]}? no") == f"it is {PHRASE[:-1]}? no"


def test_nothing_held_is_sent_after_a_failure(configured):
    configured(PHRASE, KEYLIKE)
    for text in (f"it is {PHRASE[:7]}", f"it is {PHRASE[:-1]}", "it is sk-abc", "it is Bearer abc", "it is eyJabc"):
        redactor = StreamRedactor()
        assert redactor.feed(text) == "it is "
        redactor.abort()
        redactor.abort()
        assert (redactor.feed(" more"), redactor.finish(), held(redactor)) == ("", "", 0)


def test_finishing_twice_sends_the_end_once(configured):
    configured(PHRASE)
    redactor = StreamRedactor()
    assert redactor.feed("ends with corr") == "ends with "
    assert (redactor.finish(), redactor.finish(), redactor.feed("x")) == ("corr", "", "")


def test_two_answers_do_not_share_what_is_held(configured):
    configured(PHRASE)
    one, two = StreamRedactor(), StreamRedactor()
    assert one.feed(f"1 {PHRASE[:15]}") == "1 "
    assert two.feed(f"{PHRASE[15:]} 2") == f"{PHRASE[15:]} 2"  # the other answer's first half is not here
    assert one.feed(PHRASE[15:]) == R
    assert (one.finish(), two.finish()) == ("", "")


def test_a_failure_is_described_without_its_text():
    class Rejected(Exception):
        status_code, code = 404, "model_not_found"

    try:
        raise Rejected(f"body {{'secret': '{PHRASE}'}} at /srv/app postgres://u:p@h/db")
    except Rejected as e:
        assert re.fullmatch(r"Rejected at test_stream_redaction\.py:\d+ \(status 404, code model_not_found\)",
                            describe_failure(e))
    # Whatever else a provider puts there is its own text: left out.
    Rejected.code, Rejected.status_code = "ada_said_her_password_is_hunter2", 987654321
    assert describe_failure(Rejected("x")) == "Rejected at unknown"
