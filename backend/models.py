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


class ExtractedFact(BaseModel):
    """One candidate fact from the extractor (prompt extract-v2).

    The enum-like fields are plain str so an off-enum value is rejected by the
    write policy with a reason code (and counted) instead of failing the whole
    structured-output parse; confidence is optional for the same reason.
    """

    fact: str
    category: str
    evidence_quote: str
    # 1-based number of the message the evidence was copied from.
    source_turn: int
    # personal_assertion | hypothetical | question | quoted | paper_content
    # | third_party | one_off_request
    assertion_type: str
    attribute: str
    value: str
    polarity: str  # positive | negative
    temporal: str  # past | current | temporary | unspecified
    scope: str  # "global" or a short phrase
    confidence: float | None


class ExtractedFacts(BaseModel):
    facts: list[ExtractedFact]


class SlotChecks(BaseModel):
    """Whether each part of the candidate matches what the evidence says."""

    attribute: bool
    value: bool
    polarity: bool
    temporal: bool
    scope: bool
    assertion_type: bool


class FactVerdict(BaseModel):
    """The logical validator's ruling on one candidate (prompt validate-v1)."""

    index: int
    verdict: Literal["supported", "unsupported", "uncertain"]
    slots: SlotChecks
    durable: bool
    instruction_like: bool


class FactVerdicts(BaseModel):
    verdicts: list[FactVerdict]


class EpisodeSummary(BaseModel):
    summary: str
    topics: list[str]
    papers_discussed: list[str]


class FactRelation(BaseModel):
    relation: Literal["same", "refines", "contradicts", "unrelated"]
