"""Canned model outputs for the memory write path (used with conftest's
FakeLLM). They exercise the gating logic only: a fake validator says
nothing about how a real model would rule."""

from backend.memory import policy
from backend.models import (
    EpisodeSummary,
    ExtractedFact,
    ExtractedFacts,
    FactRelation,
    FactVerdict,
    FactVerdicts,
    SlotChecks,
)

SUMMARY = EpisodeSummary(
    summary="The user explored VLM papers for assistive navigation.",
    topics=["VLMs", "assistive navigation"],
    papers_discussed=["NaviLLM"],
)


def extracted(
    fact: str,
    category: str,
    quote: str,
    *,
    source_turn: int = 1,
    attribute: str | None = None,
    value: str = "a value",
    polarity: str = "positive",
    temporal: str = "current",
    scope: str = "global",
    assertion_type: str = "personal_assertion",
    confidence: float | None = 0.9,
) -> ExtractedFact:
    return ExtractedFact(
        fact=fact, category=category, evidence_quote=quote, source_turn=source_turn,
        assertion_type=assertion_type,
        attribute=attribute if attribute is not None else policy.ATTRIBUTES.get(category, ("unknown",))[0],
        value=value, polarity=polarity, temporal=temporal, scope=scope, confidence=confidence,
    )


def verdict(
    index: int, verdict: str = "supported", *, durable: bool = True, instruction_like: bool = False, **slots: bool
) -> FactVerdict:
    checks = {name: True for name in SlotChecks.model_fields}
    checks.update(slots)
    return FactVerdict(
        index=index, verdict=verdict, slots=SlotChecks(**checks), durable=durable, instruction_like=instruction_like
    )


def shown(messages) -> int:
    """How many candidates the validator was shown (their text is escaped,
    so a block tag can only be one the validator wrote)."""
    return messages[-1]["content"].count("<untrusted_fact ")


def approve_all(messages) -> FactVerdicts:
    """A validator that supports every candidate it is shown."""
    return FactVerdicts(verdicts=[verdict(i) for i in range(shown(messages))])


def llm_with(make_llm, facts, summary=SUMMARY, relation=None, verdicts=approve_all):
    responses = {
        EpisodeSummary: [summary],
        ExtractedFacts: [ExtractedFacts(facts=facts)],
        FactVerdicts: [verdicts],
    }
    if relation:
        responses[FactRelation] = [FactRelation(relation=relation)]
    return make_llm(responses)
