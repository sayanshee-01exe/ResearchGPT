from typing import Literal

from pydantic import BaseModel


class BtwRouteDecision(BaseModel):
    needs_web_search: bool


class RouterDecision(BaseModel):
    route: Literal["retrieve", "verify_claim", "direct_answer"]


class RelevancyDecision(BaseModel):
    is_relevant: bool
    reason: str


class SupersedingPaper(BaseModel):
    title: str
    url: str
    summary: str


class ClaimVerificationResult(BaseModel):
    is_superseded: bool
    verdict_summary: str
    superseding_papers: list[SupersedingPaper]


# ── Long-term memory ─────────────────────────────────────────────────────────

# The only kinds of fact worth carrying across sessions. Anything the
# summarizer invents outside this set is dropped by the write policy.
FactCategory = Literal[
    "research_interest",
    "field",
    "expertise_level",
    "current_project",
    "answer_preference",
    "tool_preference",
]


class CandidateFact(BaseModel):
    fact: str
    # Kept as str so an off-enum category is rejected by the policy (and
    # counted) rather than failing the whole structured-output parse.
    category: str
    evidence_quote: str
    confidence: float


class CandidateFacts(BaseModel):
    facts: list[CandidateFact]


class EpisodeSummary(BaseModel):
    summary: str
    topics: list[str]
    papers_discussed: list[str]


class FactRelation(BaseModel):
    relation: Literal["same", "refines", "contradicts", "unrelated"]
