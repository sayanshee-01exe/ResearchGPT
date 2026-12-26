import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Papers are only found in a chat that has a record (backend/documents.py). The
# evaluation's chats have theirs in a file of their own, never the app's; this
# comes before the backend is imported. The questions have always been answered
# without long-term memory; now that a chat has an owner, that has to be said.
EVAL_DIR = Path(tempfile.mkdtemp(prefix="papeer-evaluation-"))
os.environ["PAPEER_SESSIONS_FILE"] = str(EVAL_DIR / "sessions.json")
os.environ["MEMORY_ENABLED"] = "false"

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase

from backend import sessions_store
from backend.documents import ChatDocuments, identity
from backend.indexing import index_document
from backend.paper_loader import load_document
from backend.rag_graph import build_graph
from backend.thread_lock import InProcessThreadLock, holding
from backend.vector_store import delete_session_vectors

load_dotenv()

PDF_PATH            = "documents/Openclaw_Research_Report.pdf"
GOLDENS_FILE        = Path("goldens.json")
MAX_CONTEXTS        = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD    = 0.7
SESSION_PREFIX      = "evaluation_session_"
EVAL_USER           = "evaluation"
LOCKS               = InProcessThreadLock()  # not the app's: that one can be in its database


def generate_goldens() -> list[dict]:
    synthesizer = Synthesizer()
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    return pairs


def load_goldens() -> list[dict]:
    return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))


def run_rag_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    config = {"configurable": {"thread_id": str(session_id)}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "user_id": EVAL_USER,
            "query": query,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
        },
        config=config,
    )
    answer = final_state.get("answer") or ""
    retrieval_context = [doc.page_content for doc in (final_state.get("retrieved_docs") or [])]
    return answer, retrieval_context


def new_chat(docs) -> str:
    """A chat of the evaluation's own with the report loaded, by the app's rules."""
    session_id = f"{SESSION_PREFIX}{uuid4()}"
    sessions_store.update(sessions_store.FILE, lambda sessions: sessions.__setitem__(
        session_id, {"id": session_id, "user_id": EVAL_USER}))
    with holding(LOCKS, session_id) as token:
        chat = ChatDocuments(session_id, EVAL_USER, token, locks=LOCKS)
        index_document(docs, chat, identity("file", Path(PDF_PATH).name))
    return session_id


def clean_up() -> None:
    """Only the collections of chats this run has created, then their records."""
    for session_id in sessions_store.load(EVAL_DIR / "sessions.json"):
        try:
            delete_session_vectors(session_id)
        except Exception as e:
            print(f"Could not delete the Qdrant collection of {session_id}: {type(e).__name__}")
    shutil.rmtree(EVAL_DIR, ignore_errors=True)


def main() -> None:
    try:
        run_evaluation()
    finally:
        clean_up()


def run_evaluation() -> None:
    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens()

    docs = load_document(PDF_PATH)
    graph = build_graph(db_path="eval_checkpoints.db")

    metrics = [
        ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRecallMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        FaithfulnessMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
    ]

    test_cases = []
    for pair in pairs:
        session_id = new_chat(docs)

        query = pair["input"] + " as per the report in knowledge base"
        answer, retrieval_context = run_rag_query(graph, query, session_id)
        test_cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=retrieval_context,
            )
        )

    results = evaluate(
        test_cases,
        metrics,
        async_config=AsyncConfig(max_concurrent=3, throttle_value=5),
    )

    summary = []
    for test_result in results.test_results:
        summary.append({
            "input": test_result.input,
            "actual_output": test_result.actual_output,
            "success": test_result.success,
            "metrics": [
                {
                    "name": m.name,
                    "score": m.score,
                    "passed": m.success,
                    "reason": m.reason,
                }
                for m in test_result.metrics_data
            ],
        })

    results_path = Path("eval_results.json")
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {results_path}.")


if __name__ == "__main__":
    main()
