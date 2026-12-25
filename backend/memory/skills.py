"""Procedural memory: markdown skills that shape how an answer is written.

Selection is a deterministic rule (route match, then keyword match) rather
than an LLM call: it costs nothing per turn, and the same question always gets
the same instructions, which keeps answers reproducible and testable.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from backend.memory import MEMORY_ENABLED

logger = logging.getLogger(__name__)

# Ships with the app (the Dockerfile copies it) and is never written by it:
# nothing a user says or uploads can become a skill.
SKILLS_DIR = Path(__file__).resolve().parent.parent.parent / "skills"
EXPECTED_SKILLS = ("answer_research_question", "compare_papers", "explain_concept", "literature_review")
MAX_SKILLS = 2


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    routes: tuple[str, ...]
    keywords: tuple[str, ...]
    body: str


# ── Loading ──────────────────────────────────────────────────────────────────

def _parse_list(value: str) -> tuple[str, ...]:
    value = value.strip().strip("[]")
    return tuple(item.strip().strip("'\"") for item in value.split(",") if item.strip())


def parse_skill(text: str) -> Skill:
    """Parse `---` front matter of flat `key: value` lines plus a body.

    Hand-rolled because the format is four known keys; it avoids adding a
    YAML dependency for it.
    """
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("skill file must start with '---' front matter")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("skill front matter is never closed")
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return Skill(
        name=meta["name"],
        description=meta.get("description", ""),
        routes=_parse_list(meta.get("routes", "")),
        keywords=tuple(k.lower() for k in _parse_list(meta.get("keywords", ""))),
        body="\n".join(lines[end + 1:]).strip(),
    )


def load_skills(directory: Path = SKILLS_DIR) -> list[Skill]:
    """Sorted by file name so selection order never depends on the filesystem."""
    skills = []
    for p in sorted(directory.glob("*.md")):
        try:
            skills.append(parse_skill(p.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError) as e:
            logger.error("skill file %s could not be loaded: %s", p.name, type(e).__name__)
    return skills


def report_missing(skills: list[Skill], enabled: bool = MEMORY_ENABLED) -> list[str]:
    """Logs and names the app's own skills that did not load: answers still
    work without them, so a bad deployment would go unseen. Skills are part of
    memory, so with MEMORY_ENABLED=false none is missed."""
    missing = [name for name in EXPECTED_SKILLS if enabled and name not in {s.name for s in skills}]
    if missing:
        logger.error("missing from this deployment, so answers ignore them: skills %s", ", ".join(missing))
    return missing


SKILLS: list[Skill] = load_skills()
report_missing(SKILLS)


# ── Selection ────────────────────────────────────────────────────────────────

def _mentions(query: str, keyword: str) -> bool:
    # Leading word boundary only, so "difference" also catches "differences".
    return re.search(r"\b" + re.escape(keyword), query) is not None


def select_skills(route: str | None, query: str, skills: list[Skill] | None = None) -> list[Skill]:
    """At most MAX_SKILLS skills: route matches first, then keyword matches."""
    skills = SKILLS if skills is None else skills
    q = (query or "").lower()
    by_route = [s for s in skills if route and route in s.routes]
    by_keyword = [s for s in skills if any(_mentions(q, k) for k in s.keywords)]
    chosen: list[Skill] = []
    for skill in by_route + by_keyword:
        if skill not in chosen:
            chosen.append(skill)
    return chosen[:MAX_SKILLS]
