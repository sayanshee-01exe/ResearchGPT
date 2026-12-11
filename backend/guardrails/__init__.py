"""Guardrails: input checks, untrusted-content handling, output checks,
upload limits and rate limits.

Config lives here so every guardrail module reads the same values and tests
can monkeypatch one place.
"""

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
GUARD_LLM_MODEL = os.environ.get("GUARD_LLM_MODEL", "gpt-5-mini")
GUARD_LLM_TIMEOUT_S = float(os.environ.get("GUARD_LLM_TIMEOUT_S", "3"))
