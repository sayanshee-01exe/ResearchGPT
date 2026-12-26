"""Runs the scripted conversation against the real model, Qdrant and graph.

Started by tests/live/test_conversation_smoke.py in a subprocess, because the
test process has dummy credentials (tests/conftest.py) and the backend builds
its clients at import time. The parent passes a clean environment: history
budgets 800/400, MEMORY_ENABLED=false, a temp memory DB, and a temp working
directory (embedding cache). Keys come from the repo's .env here.

It indexes the fixture paper into a throwaway collection papeer_smoke_<uuid>,
uses a temp checkpoint DB, and deletes only that collection at the end.
Prints one line: RESULT_JSON {...}.
"""

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SMOKE_PREFIX = "papeer_smoke_"


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")  # never overrides what the parent set
    sys.path.insert(0, str(REPO))
    work = Path(tempfile.mkdtemp(prefix="papeer-smoke-"))
    # The run's own chat records, never the app's. Before the backend is imported.
    os.environ["PAPEER_SESSIONS_FILE"] = str(work / "sessions.json")

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import HumanMessage

    from backend import context, documents, indexing, paper_loader, rag_graph, sessions_store, vector_store
    from backend.guardrails.untrusted import scan_chunks
    from backend.thread_lock import InProcessThreadLock, holding
    from tests.conversation_script import PAPER, PAPER_TITLE, run_conversation

    assert os.environ.get("MEMORY_ENABLED") == "false"
    assert context.HISTORY_MAX_TOKENS == 800 and context.HISTORY_ANSWER_MAX_TOKENS == 400

    session_id, user_id = f"smoke_{uuid.uuid4().hex}", "smoke"
    collection = vector_store.get_collection_name(session_id)
    assert collection.startswith(SMOKE_PREFIX), collection

    calls = {"graph": 0, "summary": 0}

    class Count(BaseCallbackHandler):
        def on_chat_model_start(self, *args, **kwargs):
            calls["graph"] += 1

    real_summary = context.summary_llm

    class CountedSummary:  # runs in a worker thread, outside the graph's callbacks
        def invoke(self, request):
            calls["summary"] += 1
            return real_summary.invoke(request)

    context.summary_llm = CountedSummary()
    try:
        paper = work / f"{PAPER_TITLE}.md"
        paper.write_text(PAPER)
        docs = paper_loader.load_document(str(paper))
        scan_chunks(docs, paper.name)
        sessions_store.update(sessions_store.FILE, lambda sessions: sessions.__setitem__(
            session_id, {"id": session_id, "user_id": user_id}))
        locks = InProcessThreadLock()
        with holding(locks, session_id) as token:
            indexing.index_document(docs, documents.ChatDocuments(session_id, user_id, token, locks=locks),
                                    documents.identity("file", paper.name))

        graph = rag_graph.build_graph(db_path=str(work / "checkpoints.db"))
        threads = {"main": f"{session_id}-main", "fresh": f"{session_id}-fresh"}

        def invoke(message, thread):
            return graph.invoke({
                "messages": [HumanMessage(content=message)], "session_id": session_id, "query": message,
                "route": None, "retrieved_docs": [], "retrieval_attempts": 0, "claim_verdict": None,
                "claim_source": None, "superseding_papers": [], "answer": None, "is_relevant": None,
                "rewrite_count": 0, "deep": False, "corpus": [], "user_id": user_id,
                "memory_context": "", "memory_debug": {}, "memory_hint": "",
                "guard_flagged": False, "guard_debug": {},
            }, {"configurable": {"thread_id": threads[thread]}, "callbacks": [Count()]})

        records = run_conversation(invoke)
    finally:
        # Only the collection this run created, and only if it has the prefix.
        assert collection.startswith(SMOKE_PREFIX), collection
        if vector_store.qdrant_client.collection_exists(collection):
            vector_store.qdrant_client.delete_collection(collection)
        deleted = not vector_store.qdrant_client.collection_exists(collection)

    print("RESULT_JSON " + json.dumps(
        {"records": records, "calls": calls, "collection": collection, "deleted": deleted}))


if __name__ == "__main__":
    main()
