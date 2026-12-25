"""Read path: gather skills, facts and past sessions for one turn.

Memory is a nice-to-have on every turn, so it runs under a hard deadline and
any failure degrades to "no memory" rather than failing the answer.
"""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor

import httpx

from backend.deadlines import submit
from backend.guardrails.format_check import detect_length
from backend.memory import MEMORY_MAX_CHARS, MEMORY_TIMEOUT_S, policy, store, vectors
from backend.memory.skills import Skill, select_skills

logger = logging.getLogger(__name__)

FACTS_K = 6
EPISODES_RELEVANT_K = 3
EPISODES_RECENT_K = 2
# The retrieval agent's hint: background useful for phrasing search queries.
# No preferences, expertise, episodes or skills.
HINT_CATEGORIES = ("research_interest", "field", "current_project")
HINT_MAX_CHARS = 300

# Module-level, not a `with` block: exiting `with` waits for running tasks,
# which would turn the timeout below into "however long Qdrant takes".
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="memory")


# ── Fetchers ─────────────────────────────────────────────────────────────────

def fetch_facts(user_id: str, vector: list[float], *, client=None) -> list[dict]:
    """Top facts by similarity, hydrated from SQLite so only active ones survive."""
    hits = vectors.search_facts(user_id, vector, limit=FACTS_K, client=client)
    live = store.active_facts_by_id(user_id, [fact_id for fact_id, _, _ in hits])
    return [live[fact_id] for fact_id, _, _ in hits if fact_id in live]


def merge_episodes(relevant: list[dict], recent: list[dict], current_session_id: str | None) -> list[dict]:
    """Relevant first, then recent; never the current session (its history is
    already in the checkpointer), never the same episode twice."""
    merged, seen = [], set()
    for episode in relevant + recent:
        if episode["session_id"] == current_session_id or episode["id"] in seen:
            continue
        seen.add(episode["id"])
        merged.append(episode)
    return merged


def fetch_episodes(
    user_id: str, session_id: str | None, vector: list[float], *, client=None
) -> list[dict]:
    hits = vectors.search_episodes(
        user_id, vector, limit=EPISODES_RELEVANT_K, exclude_session_id=session_id, client=client
    )
    by_id = store.episodes_by_id(user_id, [episode_id for episode_id, _, _ in hits])
    # A point that is not the episode's current vector_id is a leftover from
    # an older summary version; skip it.
    relevant = [
        by_id[episode_id] for episode_id, point_id, _ in hits
        if episode_id in by_id and by_id[episode_id].get("vector_id") == point_id
    ]
    recent = store.recent_episodes(user_id, EPISODES_RECENT_K, exclude_session_id=session_id)
    return merge_episodes(relevant, recent, session_id)


# ── Formatting ───────────────────────────────────────────────────────────────

def _escape(text: str) -> str:
    # Stored text must not be able to close or forge the delimiters below,
    # nor spell them with entities ("&lt;/facts&gt;" stays literal text).
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _usable(facts: list[dict]) -> list[dict]:
    """Facts that may reach a prompt: anything that reads as an instruction to
    the system is dropped, legacy rows (never validated) included."""
    kept = [f for f in facts if not policy.instruction_like(f["fact"])]
    if len(kept) < len(facts):
        dropped = [f["id"] for f in facts if f not in kept]
        logger.warning("memory: kept %d instruction-like fact(s) out of the prompt: %s", len(dropped), dropped)
    return kept


def _fact_text(fact: dict) -> str:
    """Escaped fact text; a fact that was not validated says so."""
    text = _escape(fact["fact"])
    return text if fact.get("verification_status") == "verified" else f"{text} (unverified)"


def _render(facts: list[dict], episodes: list[dict], skills: list[Skill]) -> str:
    parts = []
    inner = []
    if facts:
        lines = "\n".join(f"- [{f['category']}] {_fact_text(f)}" for f in facts)
        inner.append(f"<facts>\n{lines}\n</facts>")
    if episodes:
        lines = "\n".join(f"- {e['updated_at'][:10]}: {_escape(e['summary'])}" for e in episodes)
        inner.append(f"<past_sessions>\n{lines}\n</past_sessions>")
    if inner:
        parts.append("<user_memory>\n" + "\n".join(inner) + "\n</user_memory>")
    if skills:
        blocks = "\n\n".join(f"### {s.name}\n{s.body}" for s in skills)
        parts.append(f"<skills>\n{blocks}\n</skills>")
    return "\n\n".join(parts)


def format_memory(
    facts: list[dict], episodes: list[dict], skills: list[Skill], max_chars: int = MEMORY_MAX_CHARS
) -> tuple[str, dict]:
    """Fit whole items under max_chars, filling facts, then skills, then
    episodes — a truncated skill or summary is worse than none."""
    facts = _usable(facts)
    chosen: dict[str, list] = {"facts": [], "skills": [], "episodes": []}
    for kind, items in (("facts", facts), ("skills", skills), ("episodes", episodes)):
        for item in items:
            chosen[kind].append(item)
            if len(_render(chosen["facts"], chosen["episodes"], chosen["skills"])) > max_chars:
                chosen[kind].pop()
    text = _render(chosen["facts"], chosen["episodes"], chosen["skills"])
    debug = {
        "fact_ids": [f["id"] for f in chosen["facts"]],
        "episode_ids": [e["id"] for e in chosen["episodes"]],
        "skills": [s.name for s in chosen["skills"]],
    }
    # Tells the answer prompt to let the preference override <skills>. Only
    # facts that made it into the block count.
    preferences = [f for f in chosen["facts"] if f["category"] == "answer_preference"]
    if preferences:
        debug["has_answer_preference"] = True
        # "short" or "detailed", read with the same phrases as a one-off
        # request in a message (guardrails.format_check.decide_length_mode).
        length = next((m for m in (detect_length(f["fact"]) for f in preferences) if m), None)
        if length:
            debug["answer_preference"] = length
    return text, debug


def format_hint(facts: list[dict], max_chars: int = HINT_MAX_CHARS) -> str:
    """One line of whole HINT_CATEGORIES facts joined by "; ", at most
    max_chars. Escaped; the caller fences it in <user_background>."""
    parts: list[str] = []
    for fact in _usable(facts):
        if fact["category"] not in HINT_CATEGORIES:
            continue
        text = " ".join(_fact_text(fact).split())
        if text and len("; ".join(parts + [text])) <= max_chars:
            parts.append(text)
    return "; ".join(parts)


# ── Entry point ──────────────────────────────────────────────────────────────

def _stored_memory(user_id: str, session_id: str | None) -> tuple[list[dict], bool]:
    """(active facts, most recently updated first; whether any other session
    has an episode). Both come from SQLite, so this costs no embedding."""
    facts = store.active_facts(user_id)
    has_episodes = bool(store.recent_episodes(user_id, 1, exclude_session_id=session_id))
    return facts, has_episodes


def preference_memory(user_id: str) -> tuple[str, dict]:
    """(memory_context, memory_debug) holding only the stored answer
    preference, read from SQLite: no embedding and no Qdrant call. For
    answers that must not draw on anything else the user's memory holds."""
    facts = [f for f in store.active_facts(user_id) if f["category"] == "answer_preference"]
    return format_memory(facts, [], [])


def _result(future: Future, deadline: float):
    """future.result() under the shared deadline; TimeoutError when it passes."""
    return future.result(timeout=max(0.0, deadline - time.monotonic()))


def _reason(error: Exception) -> str:
    # qdrant-client wraps transport errors, timeouts included, in `.source`.
    source = getattr(error, "source", error)
    if isinstance(source, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    return type(error).__name__


def recall(
    user_id: str,
    session_id: str | None,
    query: str,
    route: str | None,
    *,
    client=None,
    embeddings=None,
    timeout: float | None = None,
    max_chars: int | None = None,
) -> tuple[str, dict, str]:
    """(memory_context, memory_debug, memory_hint).

    A user with no stored facts or other-session episodes gets skills only:
    no embedding and no Qdrant call. Otherwise the query is embedded once and
    the vector shared by the fact and episode searches. If that vector stage
    fails or times out, the user's most recent active facts, already read from
    SQLite, are used instead and memory_debug records "fallback": "sqlite".
    If SQLite itself fails, context and hint are empty.
    """
    timeout = MEMORY_TIMEOUT_S if timeout is None else timeout
    deadline = time.monotonic() + timeout
    futures = [
        submit(_executor, select_skills, route, query),
        submit(_executor, _stored_memory, user_id, session_id),
    ]
    skills_future, stored_future = futures

    def give_up(error: Exception) -> tuple[str, dict, str]:
        for future in futures:
            future.cancel()
        logger.warning("memory recall failed (%s): %s", _reason(error), error)
        return "", {"error": _reason(error)}, ""

    try:
        hint_facts, has_episodes = _result(stored_future, deadline)
    except Exception as e:
        return give_up(e)

    facts, episodes, fallback = [], [], {}
    if hint_facts or has_episodes:
        try:
            futures.append(submit(_executor, vectors.embed, query, embeddings))
            vector = _result(futures[-1], deadline)
            futures.append(submit(_executor, fetch_facts, user_id, vector, client=client))
            futures.append(submit(_executor, fetch_episodes, user_id, session_id, vector, client=client))
            facts = _result(futures[-2], deadline)
            episodes = _result(futures[-1], deadline)
        except Exception as e:
            for future in futures[2:]:
                future.cancel()
            logger.warning("memory vector recall failed (%s); using SQLite facts", _reason(e))
            facts, episodes = hint_facts, []
            fallback = {"fallback": "sqlite", "error": _reason(e)}

    try:
        skills = _result(skills_future, deadline)
    except Exception as e:
        return give_up(e)

    context, debug = format_memory(
        facts,
        episodes,
        skills,
        MEMORY_MAX_CHARS if max_chars is None else max_chars,
    )
    return context, {**debug, **fallback}, format_hint(hint_facts)
