"""Per-user long-term memory: skills (procedural), facts (semantic) and
session summaries (episodic).

Config lives here so every memory module reads the same values and tests can
monkeypatch one place.
"""

import os
from typing import get_args

from dotenv import load_dotenv

from backend.models import FactCategory

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


# ── Config ───────────────────────────────────────────────────────────────────

MEMORY_ENABLED = _env_bool("MEMORY_ENABLED", True)
DEFAULT_MEMORY_MODEL = "gpt-5.4-mini"
MEMORY_MODEL = os.environ.get("MEMORY_MODEL", DEFAULT_MEMORY_MODEL)
MEMORY_CONSOLIDATE_EVERY = int(os.environ.get("MEMORY_CONSOLIDATE_EVERY", "6"))
MEMORY_CONSOLIDATE_AFTER_HOURS = float(os.environ.get("MEMORY_CONSOLIDATE_AFTER_HOURS", "24"))
MEMORY_TIMEOUT_S = float(os.environ.get("MEMORY_TIMEOUT_S", "3"))
MEMORY_MAX_CHARS = int(os.environ.get("MEMORY_MAX_CHARS", "3200"))
# Consolidated turn_log rows older than this are deleted...
MEMORY_TURN_LOG_DAYS = float(os.environ.get("MEMORY_TURN_LOG_DAYS", "7"))
# ...and every row older than this, consolidated or not.
MEMORY_TURN_LOG_MAX_DAYS = float(os.environ.get("MEMORY_TURN_LOG_MAX_DAYS", "30"))

# Per-request Qdrant timeout for memory calls. Keep it below MEMORY_TIMEOUT_S so
# a timed-out recall frees its worker quickly instead of after the client's
# 120s. Whole seconds: qdrant-client takes an int.
MEMORY_QDRANT_TIMEOUT_S = int(os.environ.get("MEMORY_QDRANT_TIMEOUT_S", "2"))
# Same idea for the recall embedder: one attempt, no retries.
MEMORY_EMBED_TIMEOUT_S = float(os.environ.get("MEMORY_EMBED_TIMEOUT_S", "2"))
# Consolidation runs in the background with no deadline, so it can afford to
# wait and retry rather than leave turns unconsolidated.
MEMORY_CONSOLIDATE_EMBED_TIMEOUT_S = 30
MEMORY_CONSOLIDATE_EMBED_RETRIES = 2

FACT_CATEGORIES: tuple[str, ...] = get_args(FactCategory)
