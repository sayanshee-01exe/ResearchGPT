"""Guardrails: input checks, untrusted-content handling, output checks,
upload limits and rate limits.

Config lives here so every guardrail module reads the same values and tests
can monkeypatch one place.
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


# ── Input guard ──────────────────────────────────────────────────────────────

GUARD_MAX_MESSAGE_CHARS = int(os.environ.get("GUARD_MAX_MESSAGE_CHARS", "4000"))
# Optional second opinion from a small model. Off by default; fails open.
GUARD_LLM_CHECK = _env_bool("GUARD_LLM_CHECK", False)
DEFAULT_GUARD_LLM_MODEL = "gpt-5.4-mini"
GUARD_LLM_MODEL = os.environ.get("GUARD_LLM_MODEL", DEFAULT_GUARD_LLM_MODEL)
GUARD_LLM_TIMEOUT_S = float(os.environ.get("GUARD_LLM_TIMEOUT_S", "3"))


# ── Uploads ──────────────────────────────────────────────────────────────────

UPLOAD_MAX_MB = float(os.environ.get("UPLOAD_MAX_MB", "25"))  # per file
UPLOAD_MAX_FILES = int(os.environ.get("UPLOAD_MAX_FILES", "5"))  # per request
# Indexed chunks per session, across files, URLs and arXiv papers.
UPLOAD_MAX_CHUNKS_PER_SESSION = int(os.environ.get("UPLOAD_MAX_CHUNKS_PER_SESSION", "5000"))


# ── Rate limits (per process; see ratelimit.py) ─────────────────────────────

RATE_CHAT_PER_MIN = int(os.environ.get("RATE_CHAT_PER_MIN", "20"))  # chat + /btw
RATE_INGEST_PER_HOUR = int(os.environ.get("RATE_INGEST_PER_HOUR", "10"))  # files, URLs, arXiv
RATE_CHAT_CONCURRENT = int(os.environ.get("RATE_CHAT_CONCURRENT", "2"))  # streams at once
if os.environ.get("RATE_CHAT_LEASE_S"):
    logging.getLogger(__name__).warning(
        "RATE_CHAT_LEASE_S is set but no longer used: a chat slot is kept until its answer has stopped. Remove it."
    )
