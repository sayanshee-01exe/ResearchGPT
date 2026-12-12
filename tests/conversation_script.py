"""One scripted conversation, checked turn by turn.

The same script and checks run twice: hermetically with fake models
(tests/unit/test_conversation_script.py) and against the real model, Qdrant
and graph (tests/live/test_conversation_smoke.py). The checks read
memory_debug and keywords in the answer, never exact wording.
"""

import re
from collections.abc import Callable

from backend.guardrails.output import CITATION_RE, UNCITED_NOTE

PAPER_TITLE = "foonet_smoke_paper"  # the loader titles a file by its name

PAPER = """# FooNet: Two-Stage Affordance Grounding for Compact Vision-Language Models

## Abstract
We present FooNet, a compact vision-language model that grounds affordances in images. FooNet
first aligns where the model looks and only then refines the coordinates it outputs.

## Main contribution
Our main contribution is the FooNet training recipe: Anchor Alignment supervises the model's
cross-modal attention with region masks before Coordinate Refinement tunes the coordinate
outputs. This closes the gap between where a compact model looks and where it points, and a
3B FooNet beats several 13B baselines.

## Method
FooNet is trained in two stages.
1. **Anchor Alignment**: the attention maps are supervised with region masks, so the model learns
   where to look before it predicts anything.
2. **Coordinate Refinement**: the coordinate head is fine-tuned with a reward on point accuracy,
   on top of the aligned attention.

## Loss function
Training minimises the Tri-Margin loss: a focal term on the predicted points, an IoU term on the
predicted regions, and a KL term that pulls the attention map towards the region mask.

## Baselines
We compare against three baseline groups:
- **Glimmer family**: general vision-language models, Glimmer-7B and Glimmer-13B.
- **Torchbearer agents**: embodied models trained for robot manipulation, Torchbearer-R1.
- **Atlas grounders**: affordance-specific models, AtlasGround and AtlasPoint.

## Datasets
FooNet is evaluated on four datasets: KiteBench, MarrowSet, PebbleParts and QuillAff-20K.

## Limitations and future work
1. **Lifting to 3D**: FooNet only reasons over flat 2D images. We plan to extend Anchor Alignment
   to 3D point clouds for view-consistent grounding.
2. **Latency**: running two stages doubles the training budget.
3. **Closed vocabulary**: the object categories are fixed at training time.

## References
[1] Glimmer: Open Vision-Language Models. 2025.
[2] Torchbearer: Embodied Agents for Manipulation. 2026.
[3] AtlasGround: Affordance Grounding at Scale. 2026.
"""

# (turn, thread, message). Turn 14 opens a new thread over the same papers.
SCRIPT = [
    (1, "main", "what are the limitations of this paper?"),
    (2, "main", "explain the first one in simpler words"),
    (3, "main", "which baselines does it compare against?"),
    (4, "main", "explain the second one in simpler words"),
    (5, "main", "explain the first paper"),
    (6, "main", "explain the first step in the paper"),
    (7, "main", "what datasets are used for evaluation?"),
    (8, "main", "what loss function does it use?"),
    (9, "main", "explain the main contribution in detail"),
    (10, "main", "what did you tell me about the baselines at the start?"),
    (11, "main", "what have we discussed so far?"),
    (12, "main", "what did the authors say about future work?"),
    (13, "main", "what did you tell me about quantum computing?"),
    (14, "fresh", "explain the first one in simpler words"),
]

PAPER_TURNS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12}
NOT_FOUND = "I wasn't able to find relevant information"
FIRST_LIMITATION = ("3d", "three-dimensional", "point cloud")
OTHER_LIMITATIONS = ("latency", "training budget", "vocabulary")
SECOND_BASELINE = ("torchbearer",)
BASELINE_NAMES = ("glimmer", "torchbearer", "atlas")


def _has(text: str, words) -> bool:
    lowered = (text or "").lower()
    return any(w in lowered for w in words)


def _says_not_in_chat(text: str) -> bool:
    lowered = (text or "").lower().replace("’", "'")
    return ("don't see" in lowered or "do not see" in lowered) and "earlier" in lowered


def run_conversation(invoke: Callable[[str, str], dict]) -> list[dict]:
    """invoke(message, thread) runs one turn through the graph and returns the
    final state. One record per turn, for check()."""
    records, turns_in = [], {}
    for turn, thread, message in SCRIPT:
        values = invoke(message, thread)
        turns_in[thread] = turns_in.get(thread, 0) + 1
        debug = values.get("memory_debug") or {}
        stored = [type(m).__name__ for m in values.get("messages") or []]
        records.append({
            "turn": turn,
            "message": message,
            "route": values.get("route"),
            "retrieval_attempts": values.get("retrieval_attempts", 0),
            "followup_ref": debug.get("followup_ref"),
            "length_mode": debug.get("length_mode"),
            "summary_status": debug.get("summary_status"),
            "summary_error": debug.get("summary_error"),
            "forced_retrieval": debug.get("forced_retrieval"),
            "answer": values.get("answer") or "",
            # Only the user's message and the final answer, every turn.
            "stored_clean": stored == ["HumanMessage", "AIMessage"] * turns_in[thread],
        })
    return records


def check(records: list[dict]) -> dict[int, list[str]]:
    """Failed checks by turn ({} when everything passed)."""
    by_turn = {r["turn"]: r for r in records}
    failed: dict[int, list[str]] = {}

    def expect(turn: int, ok: bool, name: str) -> None:
        if not ok:
            failed.setdefault(turn, []).append(name)

    for r in records:
        expect(r["turn"], r["stored_clean"], "stored messages not Human+answer")
        expect(r["turn"], r["summary_error"] is None, f"summary_error={r['summary_error']}")
        if r["turn"] in PAPER_TURNS:
            expect(r["turn"], r["retrieval_attempts"] >= 1, "no retrieval attempt")
            expect(r["turn"], NOT_FOUND not in r["answer"], "'not found' answer")
            if r["route"] == "retrieve":
                # Follow-ups too: an explanation must come from a cited paper.
                expect(r["turn"], bool(CITATION_RE.search(r["answer"])), "no [Source: …] citation")
                expect(r["turn"], UNCITED_NOTE not in r["answer"], "uncited-source note")

    ref = by_turn[2]["followup_ref"] or {}
    expect(2, ref.get("resolved") is True, "followup not resolved")
    expect(2, _has(by_turn[2]["answer"], FIRST_LIMITATION), "no 2D-to-3D keyword")
    expect(2, not _has(by_turn[2]["answer"], OTHER_LIMITATIONS), "mentions another limitation")
    expect(4, (by_turn[4]["followup_ref"] or {}).get("resolved") is True, "followup not resolved")
    expect(4, _has(by_turn[4]["answer"], SECOND_BASELINE), "no second-baseline keyword")
    for turn in (5, 6):
        expect(turn, by_turn[turn]["followup_ref"] is None, "followup_ref set")
    expect(9, by_turn[9]["length_mode"] == "detailed", f"length_mode={by_turn[9]['length_mode']}")
    for turn in (10, 11, 13):
        expect(turn, by_turn[turn]["route"] == "recall", f"route={by_turn[turn]['route']}")
    expect(10, _has(by_turn[10]["answer"], BASELINE_NAMES), "no baseline name")
    expect(13, _says_not_in_chat(by_turn[13]["answer"]), "does not say it isn't in the chat")
    expect(12, by_turn[12]["route"] == "retrieve", f"route={by_turn[12]['route']}")
    ref = by_turn[14]["followup_ref"] or {}
    expect(14, ref.get("resolved") is False and ref.get("reason") == "no_previous_answer",
           f"followup_ref={ref}")
    expect(0, any(r["summary_status"] == "updated" for r in records), "summary never updated")
    return failed


def table(records: list[dict], failed: dict[int, list[str]]) -> str:
    def followup(ref):
        if ref is None:
            return "-"
        return f"{ref['ordinal']} ok" if ref["resolved"] else f"{ref['ordinal']} no:{ref['reason']}"

    rows = [f"{'turn':>4}  {'route':<13} {'att':>3}  {'followup':<26} {'length':<9} {'summary':<8} result"]
    for r in records:
        result = "PASS" if r["turn"] not in failed else "FAIL: " + "; ".join(failed[r["turn"]])
        rows.append(
            f"{r['turn']:>4}  {str(r['route']):<13} {r['retrieval_attempts']:>3}  "
            f"{followup(r['followup_ref']):<26} {str(r['length_mode']):<9} {str(r['summary_status']):<8} {result}"
        )
    if 0 in failed:
        rows.append("   -  whole run: FAIL: " + "; ".join(failed[0]))
    return "\n".join(rows)


def first_line(text: str, words: int = 12) -> str:
    return " ".join(re.sub(r"\s+", " ", text or "").split()[:words])
